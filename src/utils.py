import numpy as np
import pandas as pd

def compute_tangency_weights(returns: pd.DataFrame, rf: float = 0.0, allow_short: bool = False):
    mu = returns.mean()
    cov = returns.cov()

    ones = np.ones(len(mu))
    inv_cov = np.linalg.pinv(cov.values)
    excess = mu.values - rf

    w = inv_cov @ excess
    w = w / w.sum()

    if not allow_short:
        # Project negative weights to zero and renormalise
        w = np.maximum(w, 0)
        if w.sum() == 0:
            # fallback to equal weight if everything zeroed
            w = np.ones_like(w) / len(w)
        else:
            w = w / w.sum()

    weights = pd.Series(w, index=returns.columns, name="weight")
    return weights, mu, cov

def apply_factor_tilt(weights: pd.Series, factor_scores: pd.Series, tilt_lambda: float = 0.0):
    if tilt_lambda == 0 or factor_scores is None:
        return weights
    aligned_scores = factor_scores.reindex(weights.index).fillna(0.0)
    raw = weights.values * np.exp(tilt_lambda * aligned_scores.values)
    if raw.sum() == 0:
        return weights
    tilted = raw / raw.sum()
    return pd.Series(tilted, index=weights.index, name="weight_tilted")

def portfolio_series(returns: pd.DataFrame, weights: pd.Series):
    w = weights.reindex(returns.columns).fillna(0.0).values
    port_ret = returns.values @ w
    return pd.Series(port_ret, index=returns.index, name='portfolio_return')

def parametric_var(port_returns: pd.Series, alpha: float = 0.99):
    import scipy.stats as st
    sigma = port_returns.std(ddof=1)
    z = st.norm.ppf(alpha)
    var = z * sigma
    return float(var)

def historical_var(port_returns: pd.Series, alpha: float = 0.99):
    q = port_returns.quantile(1 - alpha)
    return float(-q)  # positive number representing loss

def stress_pl(weights: pd.Series, shock: float = -0.08, prices: pd.DataFrame = None):
    # Apply a uniform return shock; if prices provided, scale by last weights * price to show £ impact is left to user
    # Return percentage P/L under the shock
    return float((weights.sum()) * shock)  # assuming 100% invested and uniform shock

def to_cumulative(r: pd.Series):
    return (1 + r).cumprod()
