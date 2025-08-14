# Mean-Variance Portfolio + VaR (Historical/Parametric) with Stress & Factor Tilt

Turnkey project to demonstrate core buy-side/risk skills:
- Build a mean-variance (Markowitz) **tangency portfolio**
- Compute **parametric (variance–covariance)** and **historical** Value-at-Risk (VaR)
- Run **stress scenarios**
- Apply a simple **factor tilt** (over/under-weight a theme like Energy vs Defensives)

## Why this matters
Hiring teams in investments and risk look for evidence that you can:
- Clean and load market data
- Construct portfolios from return/volatility estimates
- Quantify downside risk (VaR) and analyse scenarios
- Explain assumptions clearly

## Quickstart

```bash
# 1) Create environment
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt

# 2) Option A: Run the notebook
jupyter lab notebooks/mv_var_factor_tilt.ipynb

# 2) Option B: Run from the CLI (uses yfinance by default)
python src/mv_var.py --tickers "SHEL.L BP.L HSBA.L ULVR.L VOD.L" --start 2020-01-01 --end 2025-08-01 --rf 0.02 --alpha 0.99 --method parametric --tilt_lambda 0.5 --stress_global -0.08
```

> **Note**: If you cannot or do not want to download prices, pass `--prices_csv data/sample_prices.csv` to use the included sample synthetic dataset.

## Key Concepts (plain English)

- **Mean-Variance (Markowitz)**: choose weights that maximise expected Sharpe ratio:  
  \( w \propto \Sigma^-1(\mu - r_f \mathbf{1}) \) and normalise to sum to 1.
- **Parametric VaR**: assuming normal returns, portfolio standard deviation \(\sigma_p = \sqrt{w' \Sigma w}\), then VaR at confidence \(\alpha\) is \(z_\alpha \sigma_p\). 
- **Historical VaR**: take the empirical distribution of portfolio returns and pick the worst \((1-\alpha)\) quantile.
- **Stress**: apply a shock vector (e.g., -8% across the board) and compute the one-day P/L under that scenario.
- **Factor tilt**: nudge weights using a factor score `s_i` via `w_i' ∝ w_i * exp(λ * s_i)` (λ>0 over-weights high-score names).

## Repo layout

```
mv-var-factor-tilt/
  data/
    sample_prices.csv
  notebooks/
    mv_var_factor_tilt.ipynb
  outputs/
  src/
    mv_var.py
    utils.py
  requirements.txt
  README.md
```

## Deliverables you can show
- Screenshot of the notebook's charts
- `outputs/` images: portfolio cumulative returns, VaR breakdown, stress P/L table
- A short LinkedIn post summarising your method and 1–2 insights

