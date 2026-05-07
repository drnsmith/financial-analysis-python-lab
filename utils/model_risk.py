"""
Model risk assessment utilities.

Covers parameter sensitivity, model uncertainty, benchmark comparison, and
the basic mechanics of the SR 11-7 / Basel model risk management framework.
These tools are diagnostic — they quantify how much conclusions depend on
modelling choices.
"""

import numpy as np
import pandas as pd
from typing import Callable, Union, Optional, Sequence


# ---------------------------------------------------------------------------
# Parameter sensitivity
# ---------------------------------------------------------------------------

def parameter_sensitivity(
    model_fn: Callable,
    base_params: dict,
    param_ranges: dict,
    n_points: int = 20,
) -> pd.DataFrame:
    """One-at-a-time sensitivity: vary each parameter across its range.

    `model_fn(params) -> float` — any scalar risk measure.
    `base_params`: {name: value} baseline.
    `param_ranges`: {name: (low, high)} for each parameter to vary.

    Returns a DataFrame with columns: parameter, value, output, delta_pct.
    """
    base_output = model_fn(base_params)
    rows = []

    for param, (low, high) in param_ranges.items():
        for v in np.linspace(low, high, n_points):
            p = {**base_params, param: v}
            out = model_fn(p)
            rows.append({
                "parameter": param,
                "value": v,
                "output": out,
                "delta_pct": 100.0 * (out - base_output) / abs(base_output)
                    if base_output != 0 else np.nan,
            })

    return pd.DataFrame(rows)


def parameter_elasticity(
    model_fn: Callable,
    base_params: dict,
    param_name: str,
    h: float = 0.01,
) -> float:
    """Numerical elasticity: % change in output per % change in parameter.

    Uses central finite differences.
    """
    base_val = base_params[param_name]
    base_out = model_fn(base_params)

    p_up = {**base_params, param_name: base_val * (1 + h)}
    p_dn = {**base_params, param_name: base_val * (1 - h)}

    d_out = (model_fn(p_up) - model_fn(p_dn)) / (2 * h * base_val)
    return float(d_out * base_val / base_out) if base_out != 0 else np.nan


def sensitivity_heatmap_data(
    model_fn: Callable,
    base_params: dict,
    param1: str,
    param2: str,
    range1: tuple,
    range2: tuple,
    n: int = 15,
) -> pd.DataFrame:
    """Two-parameter grid for a sensitivity heatmap.

    Returns a DataFrame suitable for pivot_table → seaborn heatmap.
    """
    rows = []
    for v1 in np.linspace(*range1, n):
        for v2 in np.linspace(*range2, n):
            p = {**base_params, param1: v1, param2: v2}
            out = model_fn(p)
            rows.append({param1: v1, param2: v2, "output": out})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Monte Carlo confidence intervals for risk measures
# ---------------------------------------------------------------------------

def bootstrap_var_uncertainty(
    returns: Union[np.ndarray, pd.Series],
    confidence_level: float = 0.99,
    n_bootstrap: int = 2000,
    seed: int = 42,
    window: Optional[int] = None,
) -> dict:
    """Bootstrap confidence interval for historical VaR.

    Resamples the return series with replacement `n_bootstrap` times.
    If `window` is set, uses only the last `window` observations.
    """
    rng = np.random.default_rng(seed)
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if window is not None:
        r = r[-window:]

    point_estimate = float(np.quantile(r, 1.0 - confidence_level))
    boot_vars = []

    for _ in range(n_bootstrap):
        sample = rng.choice(r, size=len(r), replace=True)
        boot_vars.append(np.quantile(sample, 1.0 - confidence_level))

    boot_vars = np.array(boot_vars)
    ci_low, ci_high = np.percentile(boot_vars, [2.5, 97.5])

    return {
        "var_estimate": round(point_estimate, 6),
        "ci_lower_95": round(float(ci_low), 6),
        "ci_upper_95": round(float(ci_high), 6),
        "std_error": round(float(np.std(boot_vars)), 6),
        "confidence_level": confidence_level,
        "n_bootstrap": n_bootstrap,
        "n_obs": len(r),
    }


def parameter_uncertainty_mc(
    model_fn: Callable,
    param_distributions: dict,
    n_simulations: int = 5000,
    seed: int = 42,
) -> dict:
    """Propagate parameter uncertainty through a model via Monte Carlo.

    `param_distributions`: {name: scipy.stats frozen distribution}
      e.g. {"mu": norm(0, 0.001), "sigma": norm(0.02, 0.002)}

    Returns percentiles of the output distribution.
    """
    rng = np.random.default_rng(seed)
    outputs = []

    for _ in range(n_simulations):
        params = {
            name: dist.rvs(random_state=rng)
            for name, dist in param_distributions.items()
        }
        outputs.append(model_fn(params))

    outputs = np.array(outputs)
    return {
        "mean": float(np.mean(outputs)),
        "std": float(np.std(outputs)),
        "p5": float(np.percentile(outputs, 5)),
        "p25": float(np.percentile(outputs, 25)),
        "p50": float(np.percentile(outputs, 50)),
        "p75": float(np.percentile(outputs, 75)),
        "p95": float(np.percentile(outputs, 95)),
        "n_simulations": n_simulations,
    }


# ---------------------------------------------------------------------------
# Model comparison and benchmarking
# ---------------------------------------------------------------------------

def model_comparison_table(
    returns: Union[np.ndarray, pd.Series],
    var_models: dict,
    confidence_level: float = 0.99,
) -> pd.DataFrame:
    """Compare VaR estimates across models at a given confidence level.

    `var_models`: {model_name: callable(returns, cl) -> float}
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]

    rows = []
    for name, fn in var_models.items():
        try:
            var = fn(r, confidence_level)
            rows.append({"model": name, "var": var, "status": "ok"})
        except Exception as e:
            rows.append({"model": name, "var": np.nan, "status": str(e)})

    df = pd.DataFrame(rows)
    if df["var"].notna().any():
        median_var = df["var"].median()
        df["deviation_from_median_%"] = (
            100.0 * (df["var"] - median_var) / abs(median_var)
        ).round(2)
    return df


def procyclicality_measure(
    var_series: Union[np.ndarray, pd.Series],
    returns_series: Union[np.ndarray, pd.Series],
) -> dict:
    """Measure procyclicality: correlation between rolling VaR and realised vol.

    High positive correlation suggests the model amplifies market stress —
    a key model risk concern under Basel capital frameworks.
    """
    v = np.asarray(var_series, dtype=float)
    r = np.asarray(returns_series, dtype=float)
    mask = ~(np.isnan(v) | np.isnan(r))
    v, r = v[mask], r[mask]

    from scipy.stats import pearsonr, spearmanr
    roll_vol = pd.Series(r).rolling(21).std().values
    mask2 = ~np.isnan(roll_vol)

    pearson_r, pearson_p = pearsonr(v[mask2], roll_vol[mask2])
    spearman_r, spearman_p = spearmanr(v[mask2], roll_vol[mask2])

    return {
        "pearson_r": round(pearson_r, 4),
        "pearson_p": round(pearson_p, 4),
        "spearman_r": round(spearman_r, 4),
        "spearman_p": round(spearman_p, 4),
        "procyclical": pearson_r > 0.5,
    }


# ---------------------------------------------------------------------------
# Stress testing / scenario analysis helpers
# ---------------------------------------------------------------------------

def historical_stress_scenarios(
    returns: pd.DataFrame,
    scenarios: Optional[dict] = None,
) -> pd.DataFrame:
    """Apply named historical stress periods and return portfolio impact.

    `scenarios`: {label: (start_date, end_date)} as pd.Timestamp or str.
    If None, uses a default set of well-known stress events.
    """
    if scenarios is None:
        scenarios = {
            "GFC_peak": ("2008-09-01", "2009-03-31"),
            "Eurozone_crisis": ("2011-07-01", "2012-01-31"),
            "COVID_crash": ("2020-02-19", "2020-03-23"),
            "2022_rate_shock": ("2022-01-01", "2022-06-30"),
        }

    results = []
    for label, (start, end) in scenarios.items():
        try:
            window = returns.loc[start:end]
            if len(window) == 0:
                results.append({"scenario": label, "n_days": 0,
                                 "cum_return": np.nan, "max_drawdown": np.nan,
                                 "annualised_vol": np.nan})
                continue

            cum_return = float((1 + window).prod().mean() - 1)
            ann_vol = float(window.std().mean() * np.sqrt(252))
            cumulative = (1 + window).cumprod()
            rolling_max = cumulative.cummax()
            drawdowns = (cumulative / rolling_max) - 1
            max_dd = float(drawdowns.min().mean())

            results.append({
                "scenario": label,
                "n_days": len(window),
                "cum_return_%": round(cum_return * 100, 2),
                "max_drawdown_%": round(max_dd * 100, 2),
                "annualised_vol_%": round(ann_vol * 100, 2),
            })
        except Exception:
            results.append({"scenario": label, "error": "failed"})

    return pd.DataFrame(results)


def scaled_shock(
    current_vol: float,
    stress_vol: float,
    current_position: float,
    scaling: str = "sqrt",
) -> float:
    """Scale a position shock from current to stress volatility.

    `scaling`: 'linear' or 'sqrt' (square-root-of-time convention).
    """
    ratio = stress_vol / current_vol if current_vol > 0 else 1.0
    if scaling == "sqrt":
        return current_position * np.sqrt(ratio)
    return current_position * ratio


# ---------------------------------------------------------------------------
# SR 11-7 aligned model documentation helpers
# ---------------------------------------------------------------------------

def model_inventory_entry(
    model_name: str,
    model_type: str,
    intended_use: str,
    assumptions: list,
    known_limitations: list,
    last_validated: str,
    owner: str,
) -> dict:
    """Create a structured model inventory entry (SR 11-7 / Basel MRM).

    Returns a dict that can be appended to a model registry DataFrame.
    """
    return {
        "model_name": model_name,
        "model_type": model_type,
        "intended_use": intended_use,
        "assumptions": "; ".join(assumptions),
        "known_limitations": "; ".join(known_limitations),
        "last_validated": last_validated,
        "owner": owner,
    }
