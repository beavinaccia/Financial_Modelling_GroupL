# Conservative ETF Portfolio – Backtest App

2270 Financial Modeling, Nova SBE – Group L

Interactive companion to our investor prospectus. The portfolio holds five iShares ETFs
(25% ACWI, 15% ACWV, 35% AGG, 15% SHY, 10% IAU), rebalanced quarterly with 10 bps transaction costs,
and is compared with the iShares Core Moderate Allocation fund (AOM, 40/60).

**Live app:** <paste your Streamlit URL here>

## What you can change
- "Your mix": the split between shares, bonds and gold (presets Safer / Ours / Growth, or sliders).
  Within each group the money is split like our strategy (shares ACWI:ACWV 25:15, bonds AGG:SHY 35:15).
- Rebalancing frequency (monthly, quarterly, annually, never)
- Trading cost (bps of the amount traded) and benchmark (AOM, AOK or ACWI), under "More settings"
- Period: since 2011, last 10 years or last 5 years

The app compares "Your mix" with our strategy (fixed, as in the prospectus) and the benchmark: growth of
$1 and of $10,000, annualized average return, CAGR, volatility, Sharpe ratio, maximum drawdown,
positive calendar years, beta (not annualized), alpha, tracking error and information ratio.

## Data and calculations
Daily adjusted closing prices from Yahoo Finance via `yfinance`, 1 Oct 2011 to 31 Oct 2026, converted
to monthly total returns. Risk-free rate: 13-week US T-bill (^IRX), lagged one month. All formulas are
copied from the group notebook, so with the default settings the app reproduces the prospectus numbers.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `app.py` – the app
- `requirements.txt` – Python packages needed
- `.streamlit/config.toml` – colour theme
