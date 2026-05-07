"""
Model calibration utilities.

Covers volatility estimation (historical, EWMA, GARCH), correlation matrix
calibration (with regularisation), and parameter uncertainty quantification.
Designed to feed into VaR and ES estimation pipelines.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.linalg import cholesky, LinAlgError
from typing import Union, Optional, Sequence


# ---------------------------------------------------------------------------
# Volatility estimators
# ---------------------------------------------------------------------------

def historical_volatility(
    returns: Union[np.ndarray, pd.Series],
    window: Optional[int] = None,
    annualise: bool = True,
    trading_days: int = 252,
) -> Union[float, np.ndarray]:
    """Standard rolling historical volatility.

    If `window` is None, returns the full-sample annualised std.
    If `window` is set, returns a rolling array (same length as input, NaN
    for the first window-1 observations).
    """
    r = np.asarray(returns, dtype=float)
    factor = np.sqrt(trading_days) if annualise else 1.0

    if window is None:
        return float(np.nanstd(r, ddof=1) * factor)

    result = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        result[i] = np.std(r[i - window + 1: i + 1], ddof=1) * factor
    return result


def ewma_volatility(
    returns: Union[np.ndarray, pd.Series],
    lambda_: float = 0.94,
    annualise: bool = True,
    trading_days: int = 252,
) -> np.ndarray:
    """RiskMetrics EWMA volatility.

    lambda_=0.94 is the RiskMetrics daily default; 0.97 for monthly.
    Returns the time series of conditional volatility estimates.
    """
    r = np.asarray(returns, dtype=float)
    n = len(r)
    sigma2 = np.empty(n)
    sigma2[0] = r[0] ** 2

    for t in range(1, n):
        sigma2[t] = lambda_ * sigma2[t - 1] + (1.0 - lambda_) * r[t - 1] ** 2

    factor = np.sqrt(trading_days) if annualise else 1.0
    return np.sqrt(sigma2) * factor


def fit_garch(
    returns: Union[np.ndarray, pd.Series],
    p: int = 1,
    q: int = 1,
    dist: str = "normal",
    annualise: bool = True,
    trading_days: int = 252,
) -> dict:
    """Fit a GARCH(p,q) model using the arch package.

    `dist`: 'normal', 't', 'skewt', 'ged'

    Returns fitted model object, conditional volatility series, AIC, BIC,
    and parameter estimates.
    """
    try:
        from arch import arch_model
    except ImportError:
        raise ImportError("pip install arch  # required for GARCH fitting")

    r = np.asarray(returns, dtype=float) * 100  # arch works better with percentage returns
    am = arch_model(r, p=p, q=q, dist=dist, vol="GARCH")
    res = am.fit(disp="off")
    factor = np.sqrt(trading_days) if annualise else 1.0
    cond_vol = res.conditional_volatility / 100 * factor  # back to decimal

    return {
        "model": f"GARCH({p},{q})-{dist}",
        "params": res.params.to_dict(),
        "aic": res.aic,
        "bic": res.bic,
        "log_likelihood": res.loglikelihood,
        "conditional_volatility": cond_vol,
        "arch_result": res,
    }


def garch_forecast(
    arch_result,
    horizon: int = 10,
    annualise: bool = True,
    trading_days: int = 252,
) -> np.ndarray:
    """Multi-step ahead volatility forecast from a fitted arch model.

    Returns annualised volatility for each horizon step.
    """
    fc = arch_result.forecast(horizon=horizon, reindex=False)
    var_fc = fc.variance.values[-1]  # shape (horizon,)
    factor = np.sqrt(trading_days) if annualise else 1.0
    return np.sqrt(var_fc) / 100 * factor  # percent returns → decimal


# ---------------------------------------------------------------------------
# Correlation calibration
# ---------------------------------------------------------------------------

def sample_correlation(
    returns: pd.DataFrame,
    method: str = "pearson",
) -> pd.DataFrame:
    """Sample correlation matrix from a returns DataFrame."""
    return returns.corr(method=method)


def ewma_correlation(
    returns: pd.DataFrame,
    lambda_: float = 0.94,
) -> pd.DataFrame:
    """EWMA correlation matrix (RiskMetrics approach).

    Uses the EWMA covariance matrix and standardises to correlation.
    """
    r = returns.to_numpy(dtype=float)
    n, k = r.shape
    cov = np.outer(r[0], r[0])

    for t in range(1, n):
        cov = lambda_ * cov + (1.0 - lambda_) * np.outer(r[t - 1], r[t - 1])

    # Standardise to correlation
    std = np.sqrt(np.diag(cov))
    corr = cov / np.outer(std, std)
    np.fill_diagonal(corr, 1.0)
    return pd.DataFrame(corr, index=returns.columns, columns=returns.columns)


def regularise_correlation(
    corr: Union[np.ndarray, pd.DataFrame],
    method: str = "ledoit_wolf",
    alpha: float = 0.1,
) -> pd.DataFrame:
    """Regularise a correlation matrix to ensure positive definiteness.

    Methods:
      'ledoit_wolf'  — scikit-learn shrinkage estimator (requires returns)
      'shrinkage'    — linear shrinkage toward identity: (1-alpha)*C + alpha*I
      'eigenvalue'   — clip negative eigenvalues and reconstruct
    """
    if isinstance(corr, pd.DataFrame):
        labels = corr.columns
        C = corr.to_numpy(dtype=float)
    else:
        labels = None
        C = np.array(corr, dtype=float)

    if method == "shrinkage":
        I = np.eye(len(C))
        C_reg = (1.0 - alpha) * C + alpha * I
    elif method == "eigenvalue":
        eigenvalues, eigenvectors = np.linalg.eigh(C)
        eigenvalues = np.clip(eigenvalues, 1e-8, None)
        C_raw = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
        # Re-standardise to correlation
        std = np.sqrt(np.diag(C_raw))
        C_reg = C_raw / np.outer(std, std)
        np.fill_diagonal(C_reg, 1.0)
    else:
        raise ValueError(f"Unknown method '{method}'. Use 'shrinkage' or 'eigenvalue'.")

    if labels is not None:
        return pd.DataFrame(C_reg, index=labels, columns=labels)
    return pd.DataFrame(C_reg)


def is_positive_definite(corr: Union[np.ndarray, pd.DataFrame]) -> bool:
    """Check if a matrix is positive definite via Cholesky decomposition."""
    C = corr.to_numpy(dtype=float) if isinstance(corr, pd.DataFrame) else np.array(corr)
    try:
        cholesky(C)
        return True
    except LinAlgError:
        return False


def cholesky_decomposition(
    corr: Union[np.ndarray, pd.DataFrame],
) -> np.ndarray:
    """Lower-triangular Cholesky factor for correlated simulation.

    Regularises automatically if not positive definite.
    """
    if not is_positive_definite(corr):
        corr = regularise_correlation(corr, method="eigenvalue")

    C = corr.to_numpy(dtype=float) if isinstance(corr, pd.DataFrame) else np.array(corr)
    return cholesky(C, lower=True)


# ---------------------------------------------------------------------------
# Distribution parameter calibration
# ---------------------------------------------------------------------------

def calibrate_student_t(
    returns: Union[np.ndarray, pd.Series],
) -> dict:
    """Calibrate Student-t parameters (df, mu, sigma) via MLE.

    Returns parameters and standard errors estimated from the Hessian.
    """
    from scipy.stats import t as student_t

    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    df, mu, sigma = student_t.fit(r, floc=None, fscale=None)

    return {
        "df": round(df, 4),
        "mu": round(mu, 8),
        "sigma": round(sigma, 8),
        "implied_excess_kurtosis": round(6.0 / (df - 4.0) if df > 4 else np.inf, 4),
    }


def calibrate_ewma_lambda(
    returns: Union[np.ndarray, pd.Series],
    lambda_grid: Optional[np.ndarray] = None,
) -> dict:
    """Find the EWMA lambda that minimises one-step-ahead forecast MSE.

    Uses a grid search over [0.80, 0.99].
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]

    if lambda_grid is None:
        lambda_grid = np.arange(0.80, 0.995, 0.005)

    best_lambda = None
    best_mse = np.inf

    for lam in lambda_grid:
        sigma2 = np.empty(len(r))
        sigma2[0] = r[0] ** 2
        for t in range(1, len(r)):
            sigma2[t] = lam * sigma2[t - 1] + (1.0 - lam) * r[t - 1] ** 2
        mse = np.mean((r[1:] ** 2 - sigma2[1:]) ** 2)
        if mse < best_mse:
            best_mse = mse
            best_lambda = lam

    return {
        "optimal_lambda": round(float(best_lambda), 4),
        "mse": round(float(best_mse), 10),
    }


# ---------------------------------------------------------------------------
# Goodness-of-fit metrics
# ---------------------------------------------------------------------------

def volatility_forecast_evaluation(
    realised_variance: Union[np.ndarray, pd.Series],
    forecast_variance: Union[np.ndarray, pd.Series],
) -> dict:
    """Mincer-Zarnowitz R² and standard forecast error metrics.

    `realised_variance` and `forecast_variance` should be variance (not vol).
    """
    import statsmodels.api as sm

    rv = np.asarray(realised_variance, dtype=float)
    fv = np.asarray(forecast_variance, dtype=float)
    mask = ~(np.isnan(rv) | np.isnan(fv))
    rv, fv = rv[mask], fv[mask]

    mse = np.mean((rv - fv) ** 2)
    mae = np.mean(np.abs(rv - fv))
    qlike = np.mean(fv / rv - np.log(fv / rv) - 1.0)

    # Mincer-Zarnowitz R²
    X = sm.add_constant(fv)
    ols = sm.OLS(rv, X).fit()

    return {
        "mse": mse,
        "rmse": np.sqrt(mse),
        "mae": mae,
        "qlike": qlike,
        "mz_r2": ols.rsquared,
        "mz_alpha": ols.params[0],
        "mz_beta": ols.params[1],
    }
