# Quantitative Value Lab — ACCT 3343 analysis app

An interactive Streamlit app that screens ~2,000 U.S.-listed companies for overvalued (SELL) and
undervalued, high-quality (BUY) stocks using the course's financial-statement techniques, and
backtests the same rules every 1 July from 2015 to 2026.

## Pages

| Page | What it shows |
|---|---|
| 📊 Dashboard | Signal counts, cheapness-vs-quality map, funnel, signals by sector, backtest headline |
| ⭐ Top ideas | Best BUY / SELL / speculative-SELL candidates with written, number-backed theses |
| 🔎 Screener | What each step removes, value traps avoided, full sortable table + CSV, signal comparisons, red flags |
| 🏢 Company deep dive | Percentile scorecard, sector comparison, Beneish/Montier/accruals, Altman waterfall, PFD, Ohlson, F_SCORE checklist, franchise power, DuPont, 10-K history, price vs S&P with the screen's past verdicts, point-in-time walkthrough |
| 📈 Backtest | Growth of $10k, CAGR / Sharpe / Sortino / CAPM alpha & beta / drawdowns, year-by-year, monthly heatmap, quintile & decile sorts, the price-ratio horse race, robustness split |
| 🧪 Strategy lab | Build a weighted rule from accounting and value signals and test it, with an in-sample / out-of-sample split |
| 📚 Methodology | Every formula by screening step, data sources, point-in-time rules, limitations |

## Design

One dark "Deep Ocean" design for everyone (navy gradient, electric-blue accents, slow-moving light
waves, Manrope + IBM Plex Mono), defined in `core/skins.py` with the matching theme in
`.streamlit/config.toml`. Colorblind-friendly colours and larger text are available in the sidebar.

## Run locally

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy free on Streamlit Community Cloud

1. Create a GitHub repository and push this folder (the `data/*.parquet` files are included; `data/raw` and
   `data/cache` are ignored).
2. On share.streamlit.io choose **Create app → Deploy a public app from GitHub**, pick the repo, branch `main`
   and main file `streamlit_app.py`.

## Refresh the data (optional, ~30–45 min)

```
pip install yfinance requests scipy
curl -A "Your Name you@example.com" -o data/raw/company_tickers_exchange.json https://www.sec.gov/files/company_tickers_exchange.json
curl -A "Your Name you@example.com" -o data/raw/companyfacts.zip https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip
python pipeline/run_all.py
```
