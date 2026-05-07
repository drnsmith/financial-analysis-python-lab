"""
Distributional tests for financial return series.

Covers normality tests, goodness-of-fit, tail behaviour, and distribution
comparison. All functions return structured dicts so results compose cleanly
with pandas DataFrames or reporting pipelines.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import (
    norm, t, nct, gennorm, genpareto, lognorm,
    shapiro, jarque_bera, kstest, anderson
)
from typing import Union, Optional


# ---------------------------------------------------------------------------
# Normality tests
# ---------------------------------------------------------------------------

def test_normality(
    x: Union[np.ndarray, pd.Series],
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Run a battery of normality tests on a return series.

    Returns a DataFrame with test name, statistic, p-value, and whether the
    null of normality is rejected at `alpha`.
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]

    results = []

    # Shapiro-Wilk (best for n < 5000)
    stat, pval = shapiro(x[:5000] if len(x) > 5000 else x)
    results.append(("Shapiro-Wilk", stat, pval))

    # Jarque-Bera
    stat, pval = jarque_bera(x)
    results.append(("Jarque-Bera", stat, pval))

    # Anderson-Darling
    ad = anderson(x, dist="norm")
    # Use 5% critical value by convention
    idx = list(ad.significance_level).index(5.0)
    stat = ad.statistic
    crit = ad.critical_values[idx]
    # Approximate p-value: rejected if stat > critical value
    pval = np.nan  # scipy doesn't return p-values for Anderson-Darling
    results.append(("Anderson-Darling", stat, pval))

    # KS test against fitted normal
    mu, sigma = norm.fit(x)
    stat, pval = kstest(x, "norm", args=(mu, sigma))
    results.append(("KS (fitted normal)", stat, pval))

    # D'Agostino-Pearson omnibus
    stat, pval = stats.normaltest(x)
    results.append(("D'Agostino-Pearson", stat, pval))

    df = pd.DataFrame(results, columns=["test", "statistic", "p_value"])
    df["reject_null"] = df["p_value"].apply(
        lambda p: (p < alpha) if not np.isnan(p) else (
            # Anderson-Darling: compare stat to 5% critical value
            ad.statistic > ad.critical_values[idx] if True else None
        )
    )
    # Fix Anderson-Darling reject_null explicitly
    df.loc[df["test"] == "Anderson-Darling", "reject_null"] = (
        ad.statistic > ad.critical_values[idx]
    )
    return df


def excess_kurtosis(x: Union[np.ndarray, pd.Series]) -> float:
    """Excess kurtosis (Fisher definition; normal = 0)."""
    return float(stats.kurtosis(np.asarray(x, dtype=float), fisher=True, nan_policy="omit"))


def skewness(x: Union[np.ndarray, pd.Series]) -> float:
    """Sample skewness."""
    return float(stats.skew(np.asarray(x, dtype=float), nan_policy="omit"))


def descriptive_moments(x: Union[np.ndarray, pd.Series]) -> pd.Series:
    """Mean, std, skewness, excess kurtosis, min, max for a return series."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return pd.Series({
        "mean": np.mean(x),
        "std": np.std(x, ddof=1),
        "skewness": skewness(x),
        "excess_kurtosis": excess_kurtosis(x),
        "min": np.min(x),
        "max": np.max(x),
        "n": len(x),
    })


# ---------------------------------------------------------------------------
# Distribution fitting
# ---------------------------------------------------------------------------

SUPPORTED_DISTRIBUTIONS = {
    "normal": stats.norm,
    "student_t": stats.t,
    "skew_t": stats.nct,
    "laplace": stats.laplace,
    "logistic": stats.logistic,
    "gen_hyperbolic": stats.genhyperbolic,
    "nig": stats.norminvgauss,
    "gen_normal": stats.gennorm,
}


def fit_distribution(
    x: Union[np.ndarray, pd.Series],
    distribution: str = "student_t",
) -> dict:
    """Fit a parametric distribution to returns using MLE.

    Returns params, log-likelihood, AIC, and BIC.
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]

    if distribution not in SUPPORTED_DISTRIBUTIONS:
        raise ValueError(
            f"Unknown distribution '{distribution}'. "
            f"Choose from: {list(SUPPORTED_DISTRIBUTIONS)}"
        )

    dist = SUPPORTED_DISTRIBUTIONS[distribution]
    params = dist.fit(x)
    log_lik = np.sum(dist.logpdf(x, *params))
    k = len(params)
    n = len(x)
    aic = 2 * k - 2 * log_lik
    bic = k * np.log(n) - 2 * log_lik

    return {
        "distribution": distribution,
        "params": params,
        "log_likelihood": log_lik,
        "aic": aic,
        "bic": bic,
        "n": n,
    }


def compare_distributions(
    x: Union[np.ndarray, pd.Series],
    distributions: Optional[list] = None,
) -> pd.DataFrame:
    """Fit multiple distributions and rank by AIC/BIC.

    Returns a DataFrame sorted by AIC (ascending = better fit).
    """
    if distributions is None:
        distributions = ["normal", "student_t", "laplace", "logistic", "nig"]

    rows = []
    for d in distributions:
        try:
            result = fit_distribution(x, d)
            rows.append({
                "distribution": d,
                "log_likelihood": result["log_likelihood"],
                "aic": result["aic"],
                "bic": result["bic"],
                "params": result["params"],
            })
        except Exception as e:
            rows.append({
                "distribution": d,
                "log_likelihood": np.nan,
                "aic": np.nan,
                "bic": np.nan,
                "params": None,
            })

    df = pd.DataFrame(rows).sort_values("aic").reset_index(drop=True)
    df["delta_aic"] = df["aic"] - df["aic"].iloc[0]
    return df


def ks_goodness_of_fit(
    x: Union[np.ndarray, pd.Series],
    distribution: str = "student_t",
) -> dict:
    """KS goodness-of-fit test against a fitted parametric distribution."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    result = fit_distribution(x, distribution)
    dist = SUPPORTED_DISTRIBUTIONS[distribution]
    stat, pval = kstest(x, dist.cdf, args=result["params"])
    return {
        "distribution": distribution,
        "ks_statistic": stat,
        "p_value": pval,
        "params": result["params"],
    }


# ---------------------------------------------------------------------------
# Tail analysis
# ---------------------------------------------------------------------------

def hill_estimator(
    x: Union[np.ndarray, pd.Series],
    k: Optional[int] = None,
    tail: str = "lower",
) -> dict:
    """Hill estimator for the tail index of heavy-tailed distributions.

    `k` is the number of order statistics to use. If None, defaults to
    sqrt(n) (a common heuristic). Smaller k → less bias, more variance.

    Returns the tail index (xi), the threshold, and the implied degrees of
    freedom for a Student-t (df = 1/xi).
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)

    if k is None:
        k = max(10, int(np.sqrt(n)))

    if tail == "lower":
        sorted_x = np.sort(np.abs(x[x < 0]))[::-1]
    else:
        sorted_x = np.sort(x[x > 0])[::-1]

    if len(sorted_x) < k + 1:
        raise ValueError(f"Not enough tail observations for k={k}.")

    threshold = sorted_x[k]
    log_ratios = np.log(sorted_x[:k] / threshold)
    xi = np.mean(log_ratios)

    return {
        "tail": tail,
        "tail_index_xi": xi,
        "implied_t_df": 1.0 / xi if xi > 0 else np.inf,
        "threshold": threshold,
        "k": k,
        "n": n,
    }


def extreme_value_stats(
    x: Union[np.ndarray, pd.Series],
    quantiles: list = [0.01, 0.05, 0.95, 0.99],
) -> pd.DataFrame:
    """Empirical vs normal quantiles to characterise tail behaviour."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    mu, sigma = np.mean(x), np.std(x, ddof=1)

    rows = []
    for q in quantiles:
        emp = np.quantile(x, q)
        normal = norm.ppf(q, loc=mu, scale=sigma)
        rows.append({
            "quantile": q,
            "empirical": emp,
            "normal_theoretical": normal,
            "ratio": emp / normal if normal != 0 else np.nan,
        })
    return pd.DataFrame(rows)


def tail_ratio(
    x: Union[np.ndarray, pd.Series],
    quantile: float = 0.05,
) -> float:
    """Ratio of left-tail empirical quantile to normal theoretical quantile.

    Values > 1 indicate heavier left tails than normal. Used as a quick
    fat-tail diagnostic.
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    mu, sigma = np.mean(x), np.std(x, ddof=1)
    emp = np.quantile(x, quantile)
    normal = norm.ppf(quantile, loc=mu, scale=sigma)
    if normal == 0:
        return np.nan
    return abs(emp / normal)


# ---------------------------------------------------------------------------
# Stationarity and autocorrelation diagnostics
# ---------------------------------------------------------------------------

def ljung_box_test(
    x: Union[np.ndarray, pd.Series],
    lags: int = 10,
    squared: bool = False,
) -> pd.DataFrame:
    """Ljung-Box test for serial autocorrelation.

    Set `squared=True` to test for ARCH effects (autocorrelation in squared
    returns).
    """
    from statsmodels.stats.diagnostic import acorr_ljungbox

    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    series = x ** 2 if squared else x

    result = acorr_ljungbox(series, lags=lags, return_df=True)
    result.index.name = "lag"
    result.columns = ["lb_statistic", "p_value"]
    result["reject_null"] = result["p_value"] < 0.05
    return result


def arch_test(
    x: Union[np.ndarray, pd.Series],
    lags: int = 5,
) -> dict:
    """Engle's ARCH LM test for conditional heteroskedasticity."""
    from statsmodels.stats.diagnostic import het_arch

    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    lm_stat, lm_pval, f_stat, f_pval = het_arch(x, nlags=lags)
    return {
        "lm_statistic": lm_stat,
        "lm_p_value": lm_pval,
        "f_statistic": f_stat,
        "f_p_value": f_pval,
        "arch_effects_present": lm_pval < 0.05,
    }
