# Financial Risk Modelling Lab

FRM preparation meets model validation rigor.

This repository is a working laboratory for financial risk modelling in Python, organised around the FRM curriculum but built with validation-first principles. Every model includes assumption testing, calibration diagnostics, and model risk checks — not just formula implementation.

## What makes this different

Most FRM Python repos are cookbooks: here's VaR, here's Black-Scholes, here's the Greeks. This lab treats each model as a hypothesis to be validated:

- **VaR**: Parametric, historical, Monte Carlo — plus backtesting frameworks, distributional assumption tests, and coverage diagnostics
- **Option pricing**: Delta, gamma, vega — plus finite difference checks, bump-and-revalue validation, numerical stability tests
- **Portfolio theory**: MPT, CAPM, multifactor models — plus empirical tests of mean-variance assumptions, factor loading stability, model comparison
- **Credit risk**: Structural and reduced-form models — plus PD calibration, default rate validation, discriminatory power analysis

## Notebook structure

Every major topic follows the same three-notebook pattern:

| Notebook | Purpose |
|---|---|
| `theory.ipynb` | Mathematical foundations |
| `implementation.ipynb` | Python implementation |
| `validation.ipynb` | Assumption tests, model risk checks, calibration diagnostics |

## Why this matters

Financial models fail in specific, measurable ways:

- VaR models assume normal distributions when returns have fat tails
- CAPM assumes mean-variance preferences when investors care about higher moments
- Credit models calibrated on one period break down in stress scenarios

This lab shows how to test for these failures before they matter.

## Repository structure

```
utils/                          Shared validation functions
├── distributional_tests.py     Normality tests, tail analysis, distribution fitting
├── backtesting.py              Kupiec, Christoffersen, Basel traffic light, ES backtests
├── calibration.py              Volatility (historical, EWMA, GARCH), correlation, MLE
└── model_risk.py               Sensitivity analysis, parameter uncertainty, stress testing

01_quantitative_foundations/
├── probability_distributions/  Core distributions and their properties
├── hypothesis_testing/         Statistical inference for risk applications
├── linear_regression/          OLS, GLS, regression diagnostics
└── time_series/                ARMA, GARCH, cointegration

02_market_risk/
├── var_methods/                Parametric, historical simulation, Monte Carlo VaR
├── expected_shortfall/         ES estimation and backtesting
├── greeks/                     Delta, gamma, vega, higher-order sensitivities
├── mpt_capm/                   Mean-variance optimisation, CAPM empirical tests
└── multifactor_models/         Fama-French, APT, factor model validation

03_credit_risk/
├── structural_models/          Merton model, distance-to-default
├── reduced_form/               Intensity models, hazard rates
└── credit_derivatives/         CDS pricing, CDO tranching

04_operational_risk/
├── loss_distribution_approach/ Severity and frequency modelling
└── scenario_analysis/          Expert judgment integration, stress calibration

case_studies/                   Integrated workflows across risk types
data/                           Market data (not tracked in git)
```

## Setup

```bash
# Conda
conda env create -f environment.yml
conda activate fin-analysis

# pip
pip install -r requirements.txt
```

## Navigation

**FRM candidates** — follow the curriculum order:

1. `01_quantitative_foundations/` — probability and statistics
2. `02_market_risk/var_methods/` — core risk metrics
3. `02_market_risk/greeks/` — derivatives
4. `03_credit_risk/` — credit modelling
5. `case_studies/` — integrated workflows

**Validation focus** — start anywhere:

- Open any `validation.ipynb` to see assumption testing frameworks in context
- Browse `utils/` for reusable functions applicable to your own models
- Use `case_studies/` for complete end-to-end validation workflows
