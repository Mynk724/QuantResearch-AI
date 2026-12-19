# QuantResearch AI

<!-- QUANTRESEARCH_DEPLOYMENT_START -->

## Live application

**[Open QuantResearch AI](https://mynk724.github.io/QuantResearch-AI/)** · [Stock research explorer](https://mynk724.github.io/QuantResearch-AI/#stock-explorer) · [Deployment & usage guide](research_updates/quantresearch_v2/deployment/README.md)

Deployed interactive equity research prototype: 240 searchable securities, historical model rankings, risk-optimized target weights, 20-session forecast horizon, and separate current-forecast eligibility checks. Historical reference outputs are not live investment recommendations. The private Colab backend is refreshed manually; independent prospective profitability is not yet established.

<!-- QUANTRESEARCH_DEPLOYMENT_END -->


## Multi-Agent Financial Research and Portfolio
## Risk Intelligence Platform

An end-to-end financial analytics and quantitative
research platform focused on the Indian equity market.

## Project Objective

Transform raw financial data into evidence-backed
research insights through statistical modelling,
portfolio optimization, risk management, machine
learning and multi-agent AI.

## Implemented Features

- Historical OHLCV data ingestion
- Interactive financial dashboard
- Financial performance indicators
- Annualized volatility and maximum drawdown
- Cumulative return analysis
- DuckDB SQL analytics
- Historical dataset export
- Automated functional testing

## Advanced Development Roadmap

1. Foundation and initial deployment
2. Financial data engineering and incremental ETL
3. Exploratory analysis and fundamental valuation
4. Multifactor investing and statistical research
5. Quantitative risk and portfolio optimization
6. Econometrics and predictive machine learning
7. Walk-forward strategy backtesting
8. Financial NLP and sentiment intelligence
9. Multi-agent financial research system
10. MLOps, evaluation and final deployment

## Planned Quantitative Methods

- Historical and parametric VaR
- Conditional Value at Risk
- Monte Carlo simulations
- Markowitz portfolio optimization
- Risk parity and efficient frontier
- Factor exposure analysis
- DCF valuation
- ARIMA and GARCH
- Transaction-cost-aware backtesting

## Technology Stack

Current:
Python, Pandas, NumPy, DuckDB, SQL,
Plotly, Streamlit and yfinance.

Planned:
SciPy, Statsmodels, ARCH, CVXPY,
Scikit-learn, XGBoost, Optuna, SHAP,
FinBERT, LangGraph, LangChain and MLflow.

## Validation

Initial functional testing: 17/17 checks passed
in the development environment.

These checks are software validation assertions,
not predictive model accuracy metrics.

## Run Locally

pip install -r requirements.txt

streamlit run app.py

## Development Status

Phase 1: Initial dashboard and deployment preparation.

Advanced research modules are under development.

## Disclaimer

For educational and research purposes only.
Not intended for live trading or investment advice.
Public data usage permissions must be verified
before production deployment.



<!-- PHASE_2_START -->

## Phase 2: Financial Data Engineering

Implemented:

- Persistent DuckDB financial research database.
- Current Nifty 50 constituent universe.
- Historical market and benchmark data ingestion.
- Incremental ETL with transactional updates.
- Annual and quarterly fundamental data ingestion.
- Financial statement availability tracking.
- Canonical financial metric mapping.
- Data quality auditing and anomaly management.
- Reusable automated regression tests.
- Query performance benchmarking.
- Persistent backup and recovery validation.

### Development validation

- 52/52 automated regression tests passed.
- 28/28 additional validation checks passed.
- Nine database tables and six analytical views.
- Six representative SQL queries benchmarked.
- 120 timed query executions.
- All six query outputs preserved after optimization.
- Backup recovery successfully validated.

These are development and data engineering validation
results, not investment strategy performance metrics.

### Local database initialization

From the project root:

```python
from database.connection import initialize_database

initialize_database()
```

This creates the database schema and analytical views.
It does not automatically populate historical financial data.

### Running tests

After installing dependencies:

```bash
python -m unittest discover -s tests -p "test_market_etl.py"
python -m unittest discover -s tests -p "test_fundamental_etl.py"
```

The financial quality integration tests require a populated
local financial database:

```bash
python -m unittest discover -s tests -p "test_financial_quality.py"
```

### Research limitations

- Current index membership introduces survivorship bias.
- Historical financial publication dates are not verified.
- Fundamental availability is based on retrieval dates.
- Some financial metrics and statements are unavailable.
- Historical return anomalies require independent verification.
- Corporate actions and benchmark comparability require care.
- Missing financial values must not be replaced with zero.

Raw financial data, local databases and provider-derived
reports are excluded from GitHub pending verification of
redistribution permissions.

The application currently uses its initial dashboard
implementation. Advanced financial analytics and research
modules are under development.

<!-- PHASE_2_END -->

<!-- PHASE_3_START -->

## Phase 3: Financial Research and Valuation

Implemented modules:

- Market risk and return analytics
- Financial ratio and growth analysis
- Financial health screening
- Industry and peer comparisons
- Relative valuation proxies
- Constant-growth and multi-stage DCF
- Historical cash flow normalization
- Illustrative CAPM discount rates
- Reverse DCF
- Monte Carlo valuation scenarios
- Broad-group and industry-adjusted financial scoring
- Nine-module Streamlit research dashboard

### Verified development snapshot

- Research universe: 50 Nifty 50 companies
- Original DCF coverage: 30 companies
- Advanced DCF coverage: 27 companies
- Reverse DCF solutions: 22 companies
- Broad-group financial scores: 47 companies
- Industry-adjusted financial scores: 26 companies
- Monte Carlo attempted draws: 270,000
- Valid simulated valuations: 269,983
- Research visualization files: 33
- Automated regression and dashboard tests: 203

These are development-snapshot results, not live market
statistics or investment performance measures.

### Run the dashboard

```bash
pip install -r requirements.txt
streamlit run app.py
```

The company research pages require an authorized local
database and research reports. Without those files,
the dashboard displays data-availability warnings and
retains its hypothetical valuation calculators.

### Research limitations

Reported FCF is an exploratory equity cash flow proxy,
not verified FCFE or FCFF.

CAPM risk-free rates and equity risk premiums are
illustrative. Simulation distributions and financial
scoring weights are not empirically calibrated.

Current constituent membership introduces survivorship
limitations. Historical publication dates and point-in-time
financial snapshots are unavailable.

The valuation model has not demonstrated predictive
accuracy, portfolio alpha or benchmark outperformance.

Market prices are comparison references, not intrinsic
value ground truth.

Provider data, private reports, database files and
credentials are excluded from GitHub synchronization.

<!-- PHASE_3_END -->

<!-- PHASE_4_START -->

## Phase 4: Factor Investing and Statistical Research

Implemented:

- Momentum and low-volatility factors
- Current value and quality scoring
- Cross-sectional factor rankings
- Chronological research partitions
- Pearson and Spearman information coefficients
- HAC inference and block-bootstrap analysis
- False discovery rate correction
- Stationarity and cointegration diagnostics
- Cross-sectional regressions and VIF analysis
- Reversal, residual momentum and liquidity factors
- Expanding-window adaptive factor selection
- Frozen candidate research protocol
- Streamlit factor research dashboard

### Exploratory research results

| Metric | Result |
|---|---:|
| Best exploratory Rank IC | 0.13593 |
| Best exploratory ICIR | 0.82861 |
| Positive FDR-significant evaluations | 5 |
| Cumulative automated tests | 320 |

These results use reused validation data.
They are not independently confirmed predictive results
or executable portfolio returns.

The reserved holdout begins on 2025-12-15.
It remains excluded from predictive evaluation in Phase 4.

Private financial data and generated research reports
are not committed to the source repository.

<!-- PHASE_4_END -->


## V2 research update

[Verified source release, retrospective results, and daily paper-monitoring runbook](research_updates/quantresearch_v2/README.md). V1 remains the incumbent; V2 is shadow-only. Prospective performance is pending.
