"""
VaR and Expected Shortfall backtesting.

Implements the standard regulatory backtesting suite:
  - Kupiec (1995) Proportion of Failures (POF) test
  - Christoffersen (1998) conditional coverage test
  - Combined (unconditional + independence) test
  - Basel traffic light framework (Basel II/III buckets)

All tests return structured dicts; summary helpers aggregate across confidence
levels and time windows for reporting.
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2, binom
from typing import Union, Optional, Sequence


# ---------------------------------------------------------------------------
# Exceptions / violations
# ---------------------------------------------------------------------------

def compute_exceptions(
    returns: Union[np.ndarray, pd.Series],
    var_forecasts: Union[np.ndarray, pd.Series],
) -> np.ndarray:
    """Return a binary array: 1 where return < -VaR (a VaR breach).

    `var_forecasts` should be positive values representing the loss threshold
    (e.g. 0.02 means the portfolio can lose up to 2%).
    """
    r = np.asarray(returns, dtype=float)
    v = np.asarray(var_forecasts, dtype=float)
    if r.shape != v.shape:
        raise ValueError("returns and var_forecasts must have the same length.")
    return (r < -np.abs(v)).astype(int)


# ---------------------------------------------------------------------------
# Kupiec POF test (unconditional coverage)
# ---------------------------------------------------------------------------

def kupiec_pof_test(
    exceptions: Union[np.ndarray, pd.Series],
    confidence_level: float = 0.99,
) -> dict:
    """Kupiec (1995) Proportion of Failures test.

    H0: true exception rate equals 1 - confidence_level.
    Test statistic is LR_uc ~ chi2(1) under H0.
    """
    x = np.asarray(exceptions, dtype=int)
    n = len(x)
    n_exceptions = int(x.sum())
    p_hat = n_exceptions / n
    p = 1.0 - confidence_level

    # Guard against boundary cases
    if n_exceptions == 0:
        lr_uc = -2.0 * (n * np.log(1.0 - p))
    elif n_exceptions == n:
        lr_uc = -2.0 * (n * np.log(p))
    else:
        lr_uc = -2.0 * (
            n_exceptions * np.log(p / p_hat)
            + (n - n_exceptions) * np.log((1.0 - p) / (1.0 - p_hat))
        )

    p_value = 1.0 - chi2.cdf(lr_uc, df=1)

    return {
        "test": "Kupiec POF",
        "n": n,
        "n_exceptions": n_exceptions,
        "expected_exceptions": round(n * p, 2),
        "exception_rate": round(p_hat, 6),
        "expected_rate": p,
        "lr_statistic": lr_uc,
        "p_value": p_value,
        "reject_null": p_value < 0.05,
        "confidence_level": confidence_level,
    }


# ---------------------------------------------------------------------------
# Christoffersen independence and conditional coverage tests
# ---------------------------------------------------------------------------

def _transition_counts(exceptions: np.ndarray) -> tuple:
    """Count transitions (00, 01, 10, 11) in a binary exception series."""
    n00 = int(np.sum((exceptions[:-1] == 0) & (exceptions[1:] == 0)))
    n01 = int(np.sum((exceptions[:-1] == 0) & (exceptions[1:] == 1)))
    n10 = int(np.sum((exceptions[:-1] == 1) & (exceptions[1:] == 0)))
    n11 = int(np.sum((exceptions[:-1] == 1) & (exceptions[1:] == 1)))
    return n00, n01, n10, n11


def christoffersen_test(
    exceptions: Union[np.ndarray, pd.Series],
    confidence_level: float = 0.99,
) -> dict:
    """Christoffersen (1998) conditional coverage test.

    Decomposes into:
      LR_cc = LR_uc + LR_ind   (df=2)
    where LR_ind tests independence of exceptions (df=1).
    """
    x = np.asarray(exceptions, dtype=int)
    n00, n01, n10, n11 = _transition_counts(x)

    # Independence test
    n_0 = n00 + n01
    n_1 = n10 + n11
    pi_01 = n01 / n_0 if n_0 > 0 else 0.0
    pi_11 = n11 / n_1 if n_1 > 0 else 0.0
    pi_hat = (n01 + n11) / (n00 + n01 + n10 + n11)

    def _safe_log(v: float) -> float:
        return np.log(v) if v > 0 else 0.0

    lr_ind = -2.0 * (
        n00 * _safe_log(1.0 - pi_hat) + n01 * _safe_log(pi_hat)
        + n10 * _safe_log(1.0 - pi_hat) + n11 * _safe_log(pi_hat)
    ) + 2.0 * (
        n00 * _safe_log(1.0 - pi_01) + n01 * _safe_log(pi_01)
        + n10 * _safe_log(1.0 - pi_11) + n11 * _safe_log(pi_11)
    )

    # Unconditional coverage component
    kupiec = kupiec_pof_test(x, confidence_level)
    lr_uc = kupiec["lr_statistic"]
    lr_cc = lr_uc + lr_ind

    return {
        "test": "Christoffersen",
        "n": len(x),
        "n_exceptions": int(x.sum()),
        "transition_counts": {"n00": n00, "n01": n01, "n10": n10, "n11": n11},
        "pi_01": round(pi_01, 6),
        "pi_11": round(pi_11, 6),
        "lr_uc": lr_uc,
        "lr_ind": lr_ind,
        "lr_cc": lr_cc,
        "p_value_uc": kupiec["p_value"],
        "p_value_ind": 1.0 - chi2.cdf(lr_ind, df=1),
        "p_value_cc": 1.0 - chi2.cdf(lr_cc, df=2),
        "reject_uc": kupiec["reject_null"],
        "reject_ind": (1.0 - chi2.cdf(lr_ind, df=1)) < 0.05,
        "reject_cc": (1.0 - chi2.cdf(lr_cc, df=2)) < 0.05,
        "confidence_level": confidence_level,
    }


# ---------------------------------------------------------------------------
# Basel traffic light system
# ---------------------------------------------------------------------------

BASEL_TRAFFIC_LIGHT = {
    # (lower, upper) inclusive exception counts for 250 trading days
    "green": (0, 4),
    "yellow": (5, 9),
    "red": (10, 250),
}

YELLOW_SCALING_FACTORS = {5: 0.40, 6: 0.50, 7: 0.65, 8: 0.75, 9: 0.85}


def basel_traffic_light(
    exceptions: Union[np.ndarray, pd.Series],
    window: int = 250,
) -> dict:
    """Basel II/III traffic light backtesting framework.

    Uses a rolling window of `window` trading days. Returns zone, number of
    exceptions, and the capital multiplier add-on for yellow zone.
    """
    x = np.asarray(exceptions, dtype=int)
    if len(x) > window:
        x = x[-window:]

    n_exc = int(x.sum())
    n_obs = len(x)

    if n_exc <= 4:
        zone = "green"
        plus_factor = 0.0
    elif n_exc <= 9:
        zone = "yellow"
        plus_factor = YELLOW_SCALING_FACTORS.get(n_exc, 0.85)
    else:
        zone = "red"
        plus_factor = 1.0

    # Binomial p-values (probability of observing >= n_exc exceptions by chance)
    p = 0.01  # 99% VaR
    p_exceed = 1.0 - binom.cdf(n_exc - 1, n_obs, p)

    return {
        "zone": zone,
        "n_exceptions": n_exc,
        "n_observations": n_obs,
        "exception_rate": round(n_exc / n_obs, 6),
        "plus_factor": plus_factor,
        "p_value": round(p_exceed, 6),
    }


# ---------------------------------------------------------------------------
# Expected Shortfall backtesting (McNeil & Frey, 2000; Acerbi & Szekely, 2014)
# ---------------------------------------------------------------------------

def es_backtest_acerbi_szekely(
    returns: Union[np.ndarray, pd.Series],
    var_forecasts: Union[np.ndarray, pd.Series],
    es_forecasts: Union[np.ndarray, pd.Series],
    confidence_level: float = 0.975,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict:
    """Acerbi & Szekely (2014) Z2 test for Expected Shortfall.

    H0: ES forecast is correctly specified.
    Uses bootstrap to approximate the null distribution.
    """
    rng = np.random.default_rng(seed)
    r = np.asarray(returns, dtype=float)
    v = np.asarray(var_forecasts, dtype=float)
    es = np.asarray(es_forecasts, dtype=float)

    exceptions = (r < -np.abs(v)).astype(float)
    n_exc = int(exceptions.sum())

    if n_exc == 0:
        return {
            "test": "Acerbi-Szekely Z2",
            "n_exceptions": 0,
            "z2_statistic": np.nan,
            "p_value": np.nan,
            "note": "No exceptions — test cannot be computed.",
        }

    # Z2 statistic
    z2 = (
        np.sum(exceptions * r / np.abs(es)) / n_exc
    ) + 1.0

    # Bootstrap p-value under H0: returns drawn from forecasted distribution
    z2_boot = []
    alpha = 1.0 - confidence_level
    for _ in range(n_bootstrap):
        u = rng.uniform(size=len(r))
        r_sim = np.where(u < alpha, -np.abs(es) * rng.exponential(1, size=len(r)), 0.0)
        exc_sim = (r_sim < -np.abs(v)).astype(float)
        n_exc_sim = exc_sim.sum()
        if n_exc_sim > 0:
            z_sim = (np.sum(exc_sim * r_sim / np.abs(es)) / n_exc_sim) + 1.0
            z2_boot.append(z_sim)

    p_value = np.mean(np.array(z2_boot) <= z2) if z2_boot else np.nan

    return {
        "test": "Acerbi-Szekely Z2",
        "n": len(r),
        "n_exceptions": n_exc,
        "z2_statistic": round(z2, 6),
        "p_value": round(float(p_value), 6),
        "reject_null": float(p_value) < 0.05 if not np.isnan(p_value) else None,
        "confidence_level": confidence_level,
    }


# ---------------------------------------------------------------------------
# Full backtesting summary
# ---------------------------------------------------------------------------

def backtest_var(
    returns: Union[np.ndarray, pd.Series],
    var_forecasts: Union[np.ndarray, pd.Series],
    confidence_level: float = 0.99,
    window: int = 250,
) -> dict:
    """Run the full backtesting suite (Kupiec + Christoffersen + Basel).

    Returns a nested dict with all test results.
    """
    exceptions = compute_exceptions(returns, var_forecasts)
    return {
        "kupiec": kupiec_pof_test(exceptions, confidence_level),
        "christoffersen": christoffersen_test(exceptions, confidence_level),
        "basel": basel_traffic_light(exceptions, window),
    }


def backtest_summary_table(
    returns: Union[np.ndarray, pd.Series],
    var_forecasts_dict: dict,
) -> pd.DataFrame:
    """Summarise backtesting results across multiple VaR models.

    `var_forecasts_dict`: {model_name: var_forecasts_array}
    Returns a DataFrame with one row per model.
    """
    rows = []
    for name, forecasts in var_forecasts_dict.items():
        exc = compute_exceptions(returns, forecasts)
        n = len(exc)
        n_exc = int(exc.sum())
        kupiec = kupiec_pof_test(exc)
        ch = christoffersen_test(exc)
        bl = basel_traffic_light(exc)
        rows.append({
            "model": name,
            "n_obs": n,
            "n_exceptions": n_exc,
            "exception_rate_%": round(100 * n_exc / n, 2),
            "kupiec_p": round(kupiec["p_value"], 4),
            "kupiec_reject": kupiec["reject_null"],
            "cc_p": round(ch["p_value_cc"], 4),
            "cc_reject": ch["reject_cc"],
            "basel_zone": bl["zone"],
        })
    return pd.DataFrame(rows)
