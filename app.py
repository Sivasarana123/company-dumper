"""
CompanyDumper - one ticker in, one timestamped research dump out.
Research only. Not paper trading, not real trading, not financial advice.
Free data only: yfinance, SEC EDGAR, Stooq. No API keys.
Run: streamlit run app.py
"""
import io
import json
import math
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import streamlit as st

try:
    import requests
except Exception:  # pragma: no cover
    requests = None
try:
    import yfinance as yf
except Exception:  # pragma: no cover
    yf = None

MISSING = "Missing"
SEC_HEADERS = {"User-Agent": "CompanyDumper research tool contact@example.com",
               "Accept-Encoding": "gzip, deflate", "Host": "www.sec.gov"}
SECTOR_ETF = {
    "Technology": "XLK", "Financial Services": "XLF", "Healthcare": "XLV",
    "Health Care": "XLV", "Consumer Cyclical": "XLY", "Consumer Defensive": "XLP",
    "Energy": "XLE", "Industrials": "XLI", "Basic Materials": "XLB",
    "Real Estate": "XLRE", "Utilities": "XLU", "Communication Services": "XLC",
}

GLOSSARY = {
    "Market cap": "Total value of all shares. Big number = big company.",
    "Beta": "How much it swings vs the market. 1.0 = same, 1.5 = 50% jumpier.",
    "Dividend yield": "Yearly cash dividend as % of price.",
    "Volatility": "How jumpy the price is, per year. 20% calm, 50%+ rollercoaster.",
    "ATR": "Average True Range: typical daily price move in dollars. ATR % is that as % of price.",
    "RSI": "Heat meter 0-100. Over 70 = hot/extended, under 30 = beaten down.",
    "Moving average (MA)": "Average price over 20/50/200 days. Above 200MA = long-term uptrend.",
    "Idiosyncratic alpha": "Stock 3M return minus its sector ETF 3M return, divided by volatility. Positive = true leader, not a passenger.",
    "Gross / operating / net margin": "Profit left from each $1 of sales, at three levels. Higher = more efficient.",
    "Free cash flow": "Cash left after running and investing in the business. Negative = burning cash.",
    "Debt/equity": "Borrowed money vs owner money. Over 2x is high for most companies (banks are different).",
    "Current ratio": "Short-term assets vs short-term bills. Over 1 = can pay near-term bills.",
    "ROE / ROA": "Profit vs owner money (ROE) or vs everything it owns (ROA). Higher = better use of money.",
    "P/E": "Price vs yearly profit per share. High = investors expect big growth, or it is expensive.",
    "Forward P/E": "P/E using expected next-year profit instead of past profit.",
    "PEG": "P/E divided by growth. Around 1 = price matches growth, rough rule only.",
    "Price/sales, price/book": "Price vs sales, or vs book value (assets minus debts).",
    "EV/EBITDA": "Whole-company price vs operating profit. Lower = cheaper, compare within sector only.",
    "EPS": "Earnings per share: profit split per share.",
    "PEAD": "Post-earnings drift: stocks that surprise big often keep drifting that way for weeks.",
    "Surprise %": "Actual EPS vs analyst guess. Positive = beat the guess.",
    "Analyst target": "Average analyst guess of fair price. A guess, not a promise.",
    "Z-score": "How unusual vs all other stocks. 0 = average, +2 = very strong, capped at +/-3.",
    "Liquidity": "How easy to buy/sell without moving price. Pass = $50M+/day and 200k+ shares/day.",
    "CIK": "SEC company ID number used to find filings on EDGAR.",
    "10-K / 10-Q / 8-K": "Yearly report / quarterly report / big-event report filed with the SEC.",
    "Form 4": "Insider trading report: company bosses buying or selling their own stock.",
}


def now_str():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def is_missing(v):
    return v is None or v == MISSING or (isinstance(v, float) and math.isnan(v))


def clean(v):
    """Make a value JSON-safe; NaN/None become Missing."""
    if v is None:
        return MISSING
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return MISSING if (math.isnan(float(v)) or math.isinf(float(v))) else float(v)
    if isinstance(v, (pd.Timestamp, datetime, date)):
        return str(v)[:10]
    return v


def pct_from_decimal(v):
    return MISSING if is_missing(v) else float(v) * 100


def fmt(label, v):
    if is_missing(v):
        return MISSING
    if isinstance(v, str):
        return v
    if isinstance(v, (int, np.integer)) and abs(v) >= 10000:
        return f"{v:,}"
    if isinstance(v, float):
        if "($)" in label and abs(v) >= 1e9:
            return f"${v / 1e9:,.2f}B"
        if "($)" in label and abs(v) >= 1e6:
            return f"${v / 1e6:,.1f}M"
        if "$" in label:
            return f"${v:,.2f}"
        if "%" in label:
            return f"{v:+.2f}%"
        if abs(v) >= 10000:
            return f"{v:,.0f}"
        return f"{v:,.2f}"
    return str(v)


def missing_count(section):
    n = sum(1 for v in section.get("fields", {}).values() if is_missing(v))
    for rows in section.get("tables", {}).values():
        for row in rows:
            n += sum(1 for v in row.values() if is_missing(v))
    return n


def section(source, fields, tables=None):
    return {"source": source, "timestamp": now_str(),
            "fields": {k: clean(v) for k, v in fields.items()},
            "tables": tables or {}}


# ---------- price math (pure functions, unit-testable) ----------
def pct_return(series, sessions):
    s = series.dropna()
    if len(s) <= sessions:
        return MISSING
    return float((s.iloc[-1] / s.iloc[-1 - sessions] - 1) * 100)


def realized_vol(adj_close, days):
    r = np.log(adj_close.dropna()).diff().dropna().tail(days)
    if len(r) < 5:
        return MISSING
    return float(r.std() * math.sqrt(252) * 100)


def atr(hist, days=14):
    if len(hist) < days + 1:
        return MISSING
    prev = hist["Close"].shift(1)
    tr = pd.concat([hist["High"] - hist["Low"],
                    (hist["High"] - prev).abs(),
                    (hist["Low"] - prev).abs()], axis=1).max(axis=1)
    return float(tr.tail(days).mean())


def rsi(close, days=14):
    delta = close.dropna().diff().dropna()
    if len(delta) < days:
        return MISSING
    gain = delta.clip(lower=0).tail(days).mean()
    loss = (-delta.clip(upper=0)).tail(days).mean()
    if loss == 0:
        return 100.0
    return float(100 - 100 / (1 + gain / loss))


def setup_tag(rsi_v, vs20, vs200, from_high):
    if not is_missing(rsi_v) and rsi_v > 70:
        return "Extended", f"RSI {rsi_v:.0f} over 70, hot, risky to chase"
    if not is_missing(vs20) and vs20 > 8:
        return "Extended", f"{vs20:.1f}% above 20-day average, stretched"
    if not is_missing(from_high) and from_high >= -3 and not is_missing(vs200) and vs200 > 0:
        return "Breakout", f"within {abs(from_high):.1f}% of 52-week high and above 200-day average"
    if (not is_missing(vs200) and vs200 > 0 and not is_missing(vs20)
            and -3 <= vs20 <= 3 and not is_missing(rsi_v) and 40 <= rsi_v <= 65):
        return "Pullback", "above 200-day average, near 20-day average, RSI calm"
    return "Neutral", "no clean pullback, breakout, or extended signal"


def compute_price_metrics(hist, sector_hist=None):
    """hist: yfinance history with Close, Adj Close, High, Low, Volume."""
    if hist is None or hist.empty or "Close" not in hist:
        return {}
    close = hist["Close"].dropna()
    adj = hist["Adj Close"].dropna() if "Adj Close" in hist else close
    price = float(close.iloc[-1])
    last_date = close.index[-1]
    vol60 = realized_vol(adj, 60)
    r1, r3, r6, r12 = (pct_return(adj, n) for n in (21, 63, 126, 252))
    ma = {n: float(close.tail(n).mean()) if len(close) >= n else MISSING for n in (20, 50, 200)}
    vs = {n: (price / ma[n] - 1) * 100 if not is_missing(ma[n]) else MISSING for n in ma}
    high52 = float(hist["High"].tail(252).max()) if "High" in hist else MISSING
    low52 = float(hist["Low"].tail(252).min()) if "Low" in hist else MISSING
    atr_v = atr(hist)
    avg_vol = float(hist["Volume"].tail(20).mean()) if "Volume" in hist else MISSING
    avg_dollar = float((close.tail(20) * hist["Volume"].tail(20)).mean()) if "Volume" in hist else MISSING
    sector_r3 = MISSING
    if sector_hist is not None and not sector_hist.empty:
        s_adj = sector_hist["Adj Close"] if "Adj Close" in sector_hist else sector_hist["Close"]
        sector_r3 = pct_return(s_adj, 63)
    idio = MISSING
    if not is_missing(r3) and not is_missing(sector_r3) and not is_missing(vol60) and vol60:
        idio = float((r3 - sector_r3) / vol60)
    momentum = MISSING
    rets = [r for r in (r1, r3, r6) if not is_missing(r)]
    if rets and not is_missing(vol60) and vol60:
        momentum = float(np.mean(rets) / vol60)
    return {
        "price": price, "last_price_date": str(last_date)[:10],
        "return_1m": r1, "return_3m": r3, "return_6m": r6, "return_1y": r12,
        "vol20": realized_vol(adj, 20), "vol60": vol60,
        "atr": atr_v, "atr_pct": atr_v / price * 100 if not is_missing(atr_v) else MISSING,
        "rsi": rsi(close), "vs20": vs[20], "vs50": vs[50], "vs200": vs[200],
        "high52": high52, "low52": low52,
        "from_high": (price / high52 - 1) * 100 if not is_missing(high52) else MISSING,
        "avg_volume": avg_vol, "avg_dollar_volume": avg_dollar,
        "sector_return_3m": sector_r3, "idiosyncratic": idio, "momentum": momentum,
        "trend": vs[200],
    }


def build_red_flags(m, earn_days, earn_unknown, eps_growth, debt_equity, fcf,
                    mismatch_pct, last_price_date):
    flags = []

    def add(name, warn, why):
        flags.append({"Check": name, "Status": "WARN" if warn else "PASS",
                      "Simple English": why})

    add("Earnings within 7 days", not is_missing(earn_days) and 0 <= earn_days <= 7,
        f"Earnings in {earn_days} day(s), price can gap hard." if not is_missing(earn_days)
        and 0 <= earn_days <= 7 else "No earnings report in the next 7 days (or date unknown, see next check).")
    add("Unknown earnings date", bool(earn_unknown),
        "Next earnings date is unknown, gap risk you cannot see." if earn_unknown
        else "Next earnings date is known.")
    add("RSI over 70 (extended)", not is_missing(m.get("rsi")) and m["rsi"] > 70,
        f"RSI {m['rsi']:.0f}, hot and extended." if not is_missing(m.get("rsi")) and m["rsi"] > 70
        else "RSI is not over 70.")
    add("Below 200-day average", not is_missing(m.get("vs200")) and m["vs200"] < 0,
        "Price is below its 200-day average, long-term trend is down."
        if not is_missing(m.get("vs200")) and m["vs200"] < 0 else "Price is above its 200-day average.")
    add("High debt/equity", not is_missing(debt_equity) and debt_equity > 2,
        f"Debt/equity {debt_equity:.2f}x is high (normal for many banks, check sector)."
        if not is_missing(debt_equity) and debt_equity > 2 else "Debt/equity is not over 2x, or data missing.")
    add("Negative free cash flow", not is_missing(fcf) and fcf < 0,
        "Free cash flow is negative, business burned cash." if not is_missing(fcf) and fcf < 0
        else "Free cash flow is not negative, or data missing.")
    liq_fail = (is_missing(m.get("avg_dollar_volume")) or m["avg_dollar_volume"] < 50e6
                or is_missing(m.get("avg_volume")) or m["avg_volume"] < 200_000)
    add("Low liquidity", liq_fail,
        "Under $50M/day or under 200k shares/day, harder to trade." if liq_fail
        else "Passes $50M/day and 200k shares/day.")
    add("Volatility over 50%", not is_missing(m.get("vol60")) and m["vol60"] > 50,
        f"Volatility {m['vol60']:.0f}%/yr, rollercoaster." if not is_missing(m.get("vol60")) and m["vol60"] > 50
        else "Volatility is not over 50%.")
    stale = False
    try:
        stale = (date.today() - date.fromisoformat(str(last_price_date)[:10])).days > 4
    except Exception:
        stale = True
    mismatch = not is_missing(mismatch_pct) and abs(mismatch_pct) > 1
    add("Price stale / cross-check mismatch over 1%", stale or mismatch,
        (f"yfinance vs Stooq mismatch {mismatch_pct:+.2f}%. " if mismatch else "")
        + ("Last price date looks stale." if stale else "Price date looks fresh.")
        if (stale or mismatch) else "yfinance and Stooq agree within 1% and price is fresh.")
    return flags


# ---------- external data ----------
def stooq_price(ticker):
    if requests is None:
        return MISSING
    try:
        url = f"https://stooq.com/q/l/?s={ticker.lower()}.us&f=sd2t2ohlcv&h&e=csv"
        r = requests.get(url, timeout=15)
        df = pd.read_csv(io.StringIO(r.text))
        val = float(df.iloc[0]["Close"])
        return val if val > 0 else MISSING
    except Exception:
        return MISSING


@st.cache_data(ttl=3600, show_spinner=False)
def sec_filings(ticker):
    out = {"cik": MISSING, "rows": [], "insider": []}
    if requests is None:
        return out
    try:
        r = requests.get("https://www.sec.gov/files/company_tickers.json",
                         headers={"User-Agent": SEC_HEADERS["User-Agent"]}, timeout=20)
        match = [v for v in r.json().values() if v.get("ticker", "").upper() == ticker]
        if not match:
            return out
        cik = int(match[0]["cik_str"])
        out["cik"] = str(cik).zfill(10)
        r = requests.get(f"https://data.sec.gov/submissions/CIK{out['cik']}.json",
                         headers={"User-Agent": SEC_HEADERS["User-Agent"]}, timeout=20)
        recent = r.json()["filings"]["recent"]
        seen = set()
        for form, fdate, acc, doc in zip(recent["form"], recent["filingDate"],
                                         recent["accessionNumber"], recent["primaryDocument"]):
            link = (f"https://www.sec.gov/Archives/edgar/data/{cik}/"
                    f"{acc.replace('-', '')}/{doc}")
            row = {"Form": form, "Filed": fdate, "Accession": acc, "EDGAR link": link}
            if form in ("10-K", "10-Q", "8-K") and form not in seen:
                seen.add(form)
                out["rows"].append(row)
            elif form == "4" and len(out["insider"]) < 5:
                out["insider"].append(row)
            if len(seen) == 3 and len(out["insider"]) >= 5:
                break
    except Exception:
        pass
    return out


def statement_row(df, names, limit=5):
    if df is None or getattr(df, "empty", True):
        return []
    for name in names:
        if name in df.index:
            out = []
            for col, val in df.loc[name].items():
                if pd.notna(val):
                    out.append((str(col)[:10], float(val)))
                if len(out) >= limit:
                    break
            return out
    return []


def yoy_growth(pairs):
    if len(pairs) >= 5 and pairs[4][1] not in (0, None):
        return float((pairs[0][1] / pairs[4][1] - 1) * 100) if pairs[4][1] > 0 else MISSING
    return MISSING


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_company(ticker):
    ticker = ticker.strip().upper()
    if yf is None:
        return {"ticker": ticker, "error": "yfinance is not installed. Run: pip install -r requirements.txt"}
    try:
        t = yf.Ticker(ticker)
        hist = t.history(period="2y", auto_adjust=False)
        try:
            info = t.info or {}
        except Exception:
            info = {}
    except Exception:
        hist, info = pd.DataFrame(), {}
    if (hist is None or hist.empty) and not info.get("longName"):
        return {"ticker": ticker,
                "error": f"Could not find '{ticker}'. Check the ticker spelling "
                         "(example: NVDA, AAPL, JPM) and try again. No data was invented."}
    if hist is None:
        hist = pd.DataFrame()

    sector = info.get("sector", MISSING)
    etf = SECTOR_ETF.get(sector, "SPY")
    sector_hist = pd.DataFrame()
    try:
        sector_hist = yf.Ticker(etf).history(period="1y", auto_adjust=False)
    except Exception:
        pass
    m = compute_price_metrics(hist, sector_hist)
    price = m.get("price", info.get("currentPrice", info.get("regularMarketPrice", MISSING)))
    stooq = stooq_price(ticker)
    mismatch = MISSING
    if not is_missing(price) and not is_missing(stooq) and stooq:
        mismatch = float((price / stooq - 1) * 100)
    # If yfinance price failed but Stooq worked, use Stooq and label it.
    price_source = "yfinance raw close"
    if is_missing(price) and not is_missing(stooq):
        price, price_source = stooq, "Stooq close (yfinance failed)"

    div_yield = info.get("trailingAnnualDividendYield", info.get("dividendYield"))
    if not is_missing(div_yield):
        div_yield = float(div_yield) * 100 if float(div_yield) <= 1 else float(div_yield)

    snapshot = section("yfinance info + price history", {
        "Company name": info.get("longName", info.get("shortName", MISSING)),
        "Ticker": ticker, "Sector": sector, "Industry": info.get("industry", MISSING),
        "Market cap ($)": info.get("marketCap", MISSING),
        f"Current price ({price_source}, $)": price,
        "Stooq cross-check price ($)": stooq,
        "yfinance vs Stooq mismatch %": mismatch,
        "Last price date": m.get("last_price_date", MISSING),
        "52-week high ($)": m.get("high52", info.get("fiftyTwoWeekHigh", MISSING)),
        "52-week low ($)": m.get("low52", info.get("fiftyTwoWeekLow", MISSING)),
        "Beta": info.get("beta", MISSING), "Dividend yield %": div_yield,
        "Shares outstanding": info.get("sharesOutstanding", MISSING),
        "Employees": info.get("fullTimeEmployees", MISSING),
        "Website": info.get("website", MISSING),
        "Business summary (company words, read critically)":
            (info.get("longBusinessSummary") or MISSING)[:1200] if info.get("longBusinessSummary") else MISSING,
    })

    price_sec = section("yfinance adjusted close for returns, raw close for price", {
        "Return 1M % (adjusted close)": m.get("return_1m", MISSING),
        "Return 3M % (adjusted close)": m.get("return_3m", MISSING),
        "Return 6M % (adjusted close)": m.get("return_6m", MISSING),
        "Return 1Y % (adjusted close)": m.get("return_1y", MISSING),
        "Realized volatility 20-day %/yr": m.get("vol20", MISSING),
        "Realized volatility 60-day %/yr": m.get("vol60", MISSING),
        "ATR 14 ($)": m.get("atr", MISSING), "ATR %": m.get("atr_pct", MISSING),
        "RSI 14": m.get("rsi", MISSING),
        "Price vs 20MA %": m.get("vs20", MISSING), "Price vs 50MA %": m.get("vs50", MISSING),
        "Price vs 200MA %": m.get("vs200", MISSING),
        "Distance from 52-week high %": m.get("from_high", MISSING),
        "Average volume 20-day (shares)": m.get("avg_volume", MISSING),
        "Average dollar volume 20-day ($)": m.get("avg_dollar_volume", MISSING),
        "Sector ETF": etf, "Sector ETF 3M return %": m.get("sector_return_3m", MISSING),
        "Idiosyncratic alpha (3M minus sector, / volatility)": m.get("idiosyncratic", MISSING),
    })

    # Fundamentals
    try:
        q_fin = t.quarterly_income_stmt
    except Exception:
        q_fin = pd.DataFrame()
    revenue = statement_row(q_fin, ["Total Revenue", "Operating Revenue"])
    eps_q = statement_row(q_fin, ["Diluted EPS", "Basic EPS"])
    rev_growth = yoy_growth(revenue)
    if is_missing(rev_growth):
        rev_growth = pct_from_decimal(info.get("revenueGrowth"))
    eps_growth = yoy_growth(eps_q)
    if is_missing(eps_growth):
        eps_growth = pct_from_decimal(info.get("earningsGrowth"))
    eps_capped = MISSING if is_missing(eps_growth) else float(np.clip(eps_growth, -50, 50))
    debt_equity = info.get("debtToEquity", MISSING)
    if not is_missing(debt_equity):
        debt_equity = float(debt_equity) / 100  # yfinance reports it as percent-like
    fcf = info.get("freeCashflow", MISSING)
    fundamentals = section("yfinance quarterly statements + info", {
        "Revenue growth YoY %": rev_growth, "EPS growth YoY %": eps_growth,
        "EPS growth capped +/-50% for scoring %": eps_capped,
        "Gross margin %": pct_from_decimal(info.get("grossMargins")),
        "Operating margin %": pct_from_decimal(info.get("operatingMargins")),
        "Net margin %": pct_from_decimal(info.get("profitMargins")),
        "Free cash flow ($)": fcf, "Operating cash flow ($)": info.get("operatingCashflow", MISSING),
        "Total cash ($)": info.get("totalCash", MISSING), "Total debt ($)": info.get("totalDebt", MISSING),
        "Debt/equity (x)": debt_equity, "Current ratio (x)": info.get("currentRatio", MISSING),
        "ROE %": pct_from_decimal(info.get("returnOnEquity")),
        "ROA %": pct_from_decimal(info.get("returnOnAssets")),
        "Trailing P/E (x)": info.get("trailingPE", MISSING),
        "Forward P/E (x)": info.get("forwardPE", MISSING),
        "PEG (x)": info.get("trailingPegRatio", info.get("pegRatio", MISSING)),
        "Price/sales (x)": info.get("priceToSalesTrailing12Months", MISSING),
        "Price/book (x)": info.get("priceToBook", MISSING),
        "EV/EBITDA (x)": info.get("enterpriseToEbitda", MISSING),
    }, tables={
        "Revenue last 4 quarters": [{"Quarter end": d, "Revenue ($)": v} for d, v in revenue[:4]],
        "EPS last 4 quarters": [{"Quarter end": d, "EPS ($)": v} for d, v in eps_q[:4]],
    })

    # Earnings and analysts
    earn_rows, next_earn, last_earn = [], MISSING, MISSING
    try:
        ed = t.get_earnings_dates(limit=12)
        if ed is not None and not ed.empty:
            today = pd.Timestamp.now(tz=ed.index.tz) if ed.index.tz else pd.Timestamp.now()
            future = [d for d in ed.index if d >= today]
            past = [d for d in ed.index if d < today]
            next_earn = str(min(future))[:10] if future else MISSING
            last_earn = str(max(past))[:10] if past else MISSING
            for d, row in ed[ed.index < today].head(4).iterrows():
                earn_rows.append({"Earnings date": str(d)[:10],
                                  "EPS actual ($)": clean(row.get("Reported EPS")),
                                  "EPS estimate ($)": clean(row.get("EPS Estimate")),
                                  "Surprise %": clean(row.get("Surprise(%)"))})
    except Exception:
        pass
    if is_missing(next_earn):
        try:
            cal = t.calendar or {}
            dates = cal.get("Earnings Date") if isinstance(cal, dict) else None
            if dates:
                next_earn = str(dates[0])[:10]
        except Exception:
            pass
    earn_days = MISSING
    if not is_missing(next_earn):
        try:
            earn_days = (date.fromisoformat(str(next_earn)[:10]) - date.today()).days
        except Exception:
            pass
    # PEAD check on last earnings day
    pead = {"Earnings day gap %": MISSING, "Earnings day close vs open %": MISSING,
            "Price now vs earnings day close %": MISSING}
    if not hist.empty and not is_missing(last_earn):
        try:
            h = hist.copy()
            h.index = pd.to_datetime(h.index).tz_localize(None)
            after = h[h.index >= pd.Timestamp(last_earn)]
            before = h[h.index < pd.Timestamp(last_earn)]
            if not after.empty and not before.empty:
                day, prev_close = after.iloc[0], float(before["Close"].iloc[-1])
                pead = {
                    "Earnings day gap %": float((day["Open"] / prev_close - 1) * 100),
                    "Earnings day close vs open %": float((day["Close"] / day["Open"] - 1) * 100),
                    "Price now vs earnings day close %":
                        float((price / day["Close"] - 1) * 100) if not is_missing(price) else MISSING,
                }
        except Exception:
            pass
    fwd_eps = {"Forward EPS estimate current year ($)": MISSING,
               "Forward EPS estimate next year ($)": MISSING}
    try:
        ee = t.earnings_estimate
        if ee is not None and not ee.empty and "avg" in ee:
            if "0y" in ee.index:
                fwd_eps["Forward EPS estimate current year ($)"] = float(ee.loc["0y", "avg"])
            if "+1y" in ee.index:
                fwd_eps["Forward EPS estimate next year ($)"] = float(ee.loc["+1y", "avg"])
    except Exception:
        pass
    earnings_sec = section("yfinance earnings dates, estimates, analyst targets", {
        "Next earnings date": next_earn if not is_missing(next_earn) else "Unknown",
        "Last earnings date": last_earn, "Days until earnings": earn_days,
        **pead,
        "Analyst recommendation mean (1=strong buy, 5=sell)": info.get("recommendationMean", MISSING),
        "Analyst target mean ($)": info.get("targetMeanPrice", MISSING),
        "Analyst target high ($)": info.get("targetHighPrice", MISSING),
        "Analyst target low ($)": info.get("targetLowPrice", MISSING),
        "Number of analysts": info.get("numberOfAnalystOpinions", MISSING),
        **fwd_eps,
        "Estimate revisions": "Missing (free historical revision data not available; not invented)",
    }, tables={"EPS actual vs estimate, last 4 quarters": earn_rows})

    tag, reason = setup_tag(m.get("rsi"), m.get("vs20"), m.get("vs200"), m.get("from_high"))
    liq_pass = (not is_missing(m.get("avg_dollar_volume")) and m["avg_dollar_volume"] >= 50e6
                and not is_missing(m.get("avg_volume")) and m["avg_volume"] >= 200_000)
    factor_sec = section("Calculated here from price + earnings above", {
        "Raw Momentum factor (avg 1M/3M/6M return / volatility)": m.get("momentum", MISSING),
        "Raw Idiosyncratic factor": m.get("idiosyncratic", MISSING),
        "Raw Earnings factor (EPS growth capped +/-50%)": eps_capped,
        "Raw Trend factor (price vs 200MA %)": m.get("trend", MISSING),
        "Final StockRanker score": "Z-score needs full universe, raw factors only.",
        "Setup tag": tag, "Setup reason": reason,
        "Liquidity tag": "Pass" if liq_pass else "Fail",
        "Liquidity rule": "$50M average dollar volume and 200k average volume",
    })

    sec = sec_filings(ticker)
    sec_sec = section("SEC EDGAR submissions API", {
        "CIK": sec["cik"],
        "EDGAR company page": (f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany"
                               f"&CIK={sec['cik']}&type=&dateb=&owner=include&count=10")
        if not is_missing(sec["cik"]) else MISSING,
    }, tables={"Latest 10-K / 10-Q / 8-K": sec["rows"],
               "Latest insider Form 4 filings": sec["insider"]})

    news_rows = []
    try:
        for item in (t.news or [])[:10]:
            c = item.get("content", item)
            title = c.get("title", MISSING)
            when = c.get("pubDate") or item.get("providerPublishTime", MISSING)
            if isinstance(when, (int, float)):
                when = datetime.fromtimestamp(when, timezone.utc).strftime("%Y-%m-%d")
            provider = c.get("provider") or {}
            source = provider.get("displayName") if isinstance(provider, dict) else item.get("publisher", MISSING)
            url = (c.get("canonicalUrl") or {}).get("url") if isinstance(c.get("canonicalUrl"), dict) \
                else item.get("link", MISSING)
            news_rows.append({"Date": str(when)[:10], "Headline": title,
                              "Source": source or MISSING, "Link": url or MISSING})
    except Exception:
        pass
    news_sec = section("yfinance news, headlines only, no AI opinion", {},
                       tables={"Last 10 headlines": news_rows})

    flags = build_red_flags(m, earn_days, is_missing(next_earn), eps_growth,
                            debt_equity, fcf, mismatch, m.get("last_price_date", MISSING))
    flags_sec = section("Calculated here", {}, tables={"Red flags checklist": flags})

    return {"ticker": ticker, "generated_at": now_str(), "error": None,
            "sections": {"Snapshot": snapshot, "Price and Momentum": price_sec,
                         "Fundamentals": fundamentals, "Earnings and Analysts": earnings_sec,
                         "StockRanker Factor Breakdown": factor_sec, "SEC Filings": sec_sec,
                         "News": news_sec, "Red Flags Checklist": flags_sec}}


def score_from_z(z):
    """z: dict with Z_mom, Z_idio, Z_earn, Z_trend. Capped +/-3."""
    cap = lambda v: float(np.clip(float(v), -3, 3))
    return 50 + 20 * (0.40 * cap(z["Z_mom"]) + 0.35 * cap(z["Z_idio"])
                      + 0.25 * cap(z["Z_earn"]) + 0.0 * cap(z.get("Z_trend", 0)))


def build_markdown(data, z=None):
    lines = [f"# {data['ticker']} Company Dump", "",
             f"Generated: {data['generated_at']} · Research only, not financial advice.",
             "Missing = free data did not provide it. Nothing was invented or filled with future data.", ""]
    for name, sec in data["sections"].items():
        lines += [f"## {name}", "",
                  f"Source: {sec['source']} · Timestamp: {sec['timestamp']} · "
                  f"Missing data count: {missing_count(sec)}", ""]
        for k, v in sec["fields"].items():
            lines.append(f"- **{k}:** {fmt(k, v)}")
        if name == "StockRanker Factor Breakdown" and z:
            lines.append(f"- **Final score from uploaded universe Z-scores:** {score_from_z(z):.1f}")
        for tname, rows in sec["tables"].items():
            lines += ["", f"### {tname}", ""]
            if not rows:
                lines.append(MISSING)
                continue
            cols = list(rows[0].keys())
            lines.append("| " + " | ".join(cols) + " |")
            lines.append("| " + " | ".join("---" for _ in cols) + " |")
            for row in rows:
                lines.append("| " + " | ".join(fmt(c, row.get(c, MISSING)) for c in cols) + " |")
        lines.append("")
    return "\n".join(lines)


def build_csv(data):
    rows = []
    for name, sec in data["sections"].items():
        for k, v in sec["fields"].items():
            rows.append({"Section": name, "Field": k, "Value": fmt(k, v),
                         "Source": sec["source"], "Timestamp": sec["timestamp"]})
        for tname, trows in sec["tables"].items():
            for i, row in enumerate(trows, 1):
                for k, v in row.items():
                    rows.append({"Section": f"{name} / {tname} / row {i}", "Field": k,
                                 "Value": fmt(k, v), "Source": sec["source"],
                                 "Timestamp": sec["timestamp"]})
    return pd.DataFrame(rows).to_csv(index=False)


def parse_universe_z(uploaded, ticker):
    try:
        df = pd.read_csv(uploaded)
        df.columns = [c.strip() for c in df.columns]
        row = df[df["Ticker"].astype(str).str.upper() == ticker]
        if row.empty:
            return None
        return {c: float(row.iloc[0][c]) for c in ["Z_mom", "Z_idio", "Z_earn", "Z_trend"]
                if c in df.columns}
    except Exception:
        return None


def main():
    st.set_page_config(page_title="CompanyDumper", page_icon="🗂")
    st.title("🗂 CompanyDumper")
    st.caption("One ticker in, one timestamped research dump out. Research only, "
               "not paper trading, not real trading, not financial advice. "
               "Free data: yfinance, SEC EDGAR, Stooq. Cached 1 hour.")
    c1, c2 = st.columns([3, 1])
    ticker = c1.text_input("Ticker (stock code)", value="NVDA",
                           help="Short nickname. Nvidia = NVDA, Apple = AAPL, JPMorgan = JPM.")
    dump = c2.button("Dump Company", type="primary", use_container_width=True)
    uploaded = st.file_uploader(
        "Optional: StockRanker universe Z-score CSV (columns Ticker, Z_mom, Z_idio, Z_earn, Z_trend)",
        type="csv", help="Without this, factor tab shows raw factors only. "
                         "A Z-score needs the full universe to compare against.")
    with st.expander("❓ Simple English glossary (every finance term)"):
        for term, meaning in GLOSSARY.items():
            st.write(f"**{term}:** {meaning}")
    if dump:
        st.session_state["ticker"] = ticker.strip().upper()
    if "ticker" not in st.session_state:
        st.info("Type a ticker, example NVDA, then press Dump Company.")
        return
    with st.spinner("Dumping company data... first time can take a minute, then cached 1 hour."):
        data = fetch_company(st.session_state["ticker"])
    if data.get("error"):
        st.error(data["error"])
        return
    z = parse_universe_z(uploaded, data["ticker"]) if uploaded else None
    if uploaded and not z:
        st.warning("Universe CSV loaded but this ticker / Z columns were not found. Raw factors only.")
    today = date.today().isoformat()
    base = f"{data['ticker']}_{today}"
    d1, d2, d3 = st.columns(3)
    d1.download_button("⬇ Markdown dump", build_markdown(data, z), f"{base}.md", "text/markdown")
    d2.download_button("⬇ JSON dump", json.dumps(data, indent=2, default=str),
                       f"{base}.json", "application/json")
    d3.download_button("⬇ CSV summary", build_csv(data), f"{base}.csv", "text/csv")
    st.caption(f"Generated {data['generated_at']}. Save the .md/.json files to build "
               "your own timestamped database.")

    tabs = st.tabs(list(data["sections"].keys()))
    for tab, (name, sec) in zip(tabs, data["sections"].items()):
        with tab:
            st.caption(f"Source: {sec['source']} · Timestamp: {sec['timestamp']} · "
                       f"Missing data count: {missing_count(sec)}")
            fields = list(sec["fields"].items())
            for i in range(0, len(fields), 3):
                cols = st.columns(3)
                for col, (k, v) in zip(cols, fields[i:i + 3]):
                    help_txt = next((g for term, g in GLOSSARY.items()
                                     if term.lower() in k.lower()), None)
                    if len(str(v)) > 60:
                        col.write(f"**{k}:** {v}")
                    else:
                        col.metric(k, fmt(k, v), help=help_txt)
            if name == "StockRanker Factor Breakdown" and z:
                st.success(f"Final score from uploaded universe Z-scores: **{score_from_z(z):.1f}** "
                           "(40% Momentum, 35% Idiosyncratic, 25% Earnings, 0% Trend, Z capped +/-3)")
            for tname, rows in sec["tables"].items():
                st.subheader(tname)
                if rows:
                    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
                else:
                    st.info(MISSING)


if __name__ == "__main__":
    main()
