CompanyDumper
Separate from StockRanker. One ticker in, one timestamped research dump out.
Research only. Not paper trading, not real trading, not financial advice.

Run
pip install -r requirements.txt
streamlit run app.py
Type a ticker (example NVDA), press Dump Company.

What it does
Free data only, no API keys: yfinance (price, fundamentals, earnings, news),
SEC EDGAR (10-K, 10-Q, 8-K, insider Form 4), Stooq (price cross-check).
Data cached 1 hour. Every section shows source, timestamp, and missing data count.
Missing data is labeled Missing and the dump keeps going. Nothing is invented,
nothing is filled with future data. Estimate revisions are labeled Missing because
free historical revision data is not available.

Tabs: Snapshot, Price and Momentum, Fundamentals, Earnings and Analysts,
StockRanker Factor Breakdown, SEC Filings, News, Red Flags Checklist.

Downloads: TICKER_YYYY-MM-DD.md, TICKER_YYYY-MM-DD.json, TICKER_YYYY-MM-DD.csv
so you can build your own timestamped database folder.

Adjusted close is used for returns, raw close for current price, both labeled.
yfinance vs Stooq price mismatch over 1% is flagged in Red Flags.

StockRanker score
Raw Momentum / Idiosyncratic / Earnings / Trend factors always show.
Final score needs full-universe Z-scores: optionally upload a CSV with columns
Ticker,Z_mom,Z_idio,Z_earn,Z_trend. Score = 50 + 20 x (40% Momentum Z +
35% Idiosyncratic Z + 25% Earnings Z + 0% Trend Z), Z capped +/-3.
Without the upload it says: "Z-score needs full universe, raw factors only."

Test
Try NVDA, AAPL, JPM, and a bad ticker like XXXX (friendly error, no traceback).

