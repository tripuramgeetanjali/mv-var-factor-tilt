import argparse, os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from utils import compute_tangency_weights, apply_factor_tilt, portfolio_series, parametric_var, historical_var, to_cumulative

def load_prices(tickers, start, end, prices_csv=None):
    if prices_csv:
        df = pd.read_csv(prices_csv, parse_dates=['Date']).set_index('Date')
        return df[tickers].dropna(how='all')
    else:
        import yfinance as yf
        data = yf.download(tickers, start=start, end=end, progress=False)['Adj Close']
        if isinstance(data, pd.Series):
            data = data.to_frame()
        data = data.dropna(how='all')
        data.columns = [c if isinstance(c, str) else c[1] for c in data.columns]
        return data

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tickers', type=str, default='SHEL.L BP.L HSBA.L ULVR.L VOD.L')
    ap.add_argument('--start', type=str, default='2020-01-01')
    ap.add_argument('--end', type=str, default=datetime.today().strftime('%Y-%m-%d'))
    ap.add_argument('--rf', type=float, default=0.02)
    ap.add_argument('--alpha', type=float, default=0.99)
    ap.add_argument('--method', type=str, choices=['parametric','historical'], default='parametric')
    ap.add_argument('--allow_short', action='store_true')
    ap.add_argument('--tilt_lambda', type=float, default=0.0)
    ap.add_argument('--factor_scores', type=str, default='')  # e.g., "SHEL.L:1,BP.L:1,ULVR.L:-1"
    ap.add_argument('--stress_global', type=float, default=0.0)
    ap.add_argument('--prices_csv', type=str, default='')
    ap.add_argument('--outdir', type=str, default='outputs')
    args = ap.parse_args()

    tickers = [t.strip() for t in args.tickers.split()]
    prices = load_prices(tickers, args.start, args.end, prices_csv=args.prices_csv if args.prices_csv else None)
    returns = prices.pct_change().dropna()

    weights, mu, cov = compute_tangency_weights(returns, rf=args.rf, allow_short=args.allow_short)

    fs = None
    if args.factor_scores:
        parts = [p for p in args.factor_scores.split(',') if ':' in p]
        fs = {k: float(v) for k,v in (p.split(':') for p in parts)}
        fs = pd.Series(fs)
        weights_tilted = apply_factor_tilt(weights, fs, args.tilt_lambda)
    else:
        weights_tilted = weights.copy()

    port = portfolio_series(returns, weights_tilted)

    if args.method == 'parametric':
        var_val = parametric_var(port, alpha=args.alpha)
    else:
        var_val = historical_var(port, alpha=args.alpha)

    cum = to_cumulative(port)

    # Plots
    os.makedirs(args.outdir, exist_ok=True)

    plt.figure()
    cum.plot(title='Portfolio Cumulative Return')
    plt.xlabel('Date'); plt.ylabel('Index (Start=1.0)')
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, 'cumulative_return.png'))
    plt.close()

    plt.figure()
    port.plot(kind='hist', bins=50, title='Distribution of Daily Returns')
    plt.xlabel('Daily Return')
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, 'return_histogram.png'))
    plt.close()

    # Save weights
    weights_tilted.to_csv(os.path.join(args.outdir, 'weights.csv'))

    # Stress (simple percent shock)
    stress_pl_pct = args.stress_global
    stress_msg = None
    if stress_pl_pct != 0.0:
        stress_msg = f"Uniform stress shock {stress_pl_pct:.2%} applied: portfolio P/L ≈ {stress_pl_pct:.2%}"

    summary = {
        'method': args.method,
        'alpha': args.alpha,
        'VaR (1-day % loss)': var_val,
        'rf': args.rf,
        'num_assets': len(tickers),
        'stress_applied': stress_pl_pct
    }
    pd.Series(summary).to_csv(os.path.join(args.outdir, 'summary.csv'))
    print('Summary:')
    print(pd.Series(summary))

    if stress_msg:
        print(stress_msg)

if __name__ == '__main__':
    main()
