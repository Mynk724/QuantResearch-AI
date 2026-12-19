# QuantResearch AI — V2 research release

Research platform for Indian equity cross-sectional ranking, portfolio risk optimization, historical backtesting and prospective simulated paper monitoring.
This package extends the existing V1 repository. V1 remains the incumbent; V2 is an experimental shadow, not a replacement.

## Verified work

- Financial NLP: 176,460 announcements; 95,238 unique FinBERT texts; 15 NLP features and 16 delivery features.
- Frozen comparison universe: 240 equities; 20-session prediction horizon.
- 60 matched portfolio backtests including original risk-optimized execution replay.
- Source reconciliation: 233/240 experimental reference coverage; 228 usable reference scores; 157 masked predictions reproduced with zero score error.
- Daily runner enforces observed completed session, 228-stock production coverage, frozen model hashes, and no retrospective paper fills.

## Retrospective predictive evidence

| Period | V1 Rank IC | V2 Rank IC | V1 ICIR | V2 ICIR |
|---|---:|---:|---:|---:|
| validation | 0.017630 | 0.029023 | 0.168516 | 0.283393 |
| recent_evaluation | 0.025881 | 0.029736 | 0.181896 | 0.203525 |

## Retrospective risk-optimized economic evidence (25 bps)

| Period | Model | Annual return | Sharpe | Max drawdown |
|---|---|---:|---:|---:|
| validation | v1_risk | 8.43% | 0.643 | 16.93% |
| validation | v2_risk | 9.83% | 0.738 | 16.90% |
| recent_evaluation | v1_risk | 19.37% | 1.159 | 13.23% |
| recent_evaluation | v2_risk | 16.54% | 1.033 | 13.84% |

## Limits and acceptance status

These are retrospective, already-examined samples, not independent proof of profitability. V2 promotion was not supported.
Production data coverage remains blocked at the last audited session (172/240). NSE-bridged prices are reference-only, not authorized for production or paper fills.
Survivorship bias, complete corporate actions, historical membership, total-return benchmark and calibrated market impact remain unresolved.
Prospective evaluation is frozen but has no registered forecasts or simulated fills at the release snapshot. Fixed windows require 252 sessions; predictive assessment additionally waits 21 sessions for labels to mature.
No real-money execution, no guarantee of return, no claim of production readiness. The 8.2/10 rating is a subjective project checkpoint, not a measured financial score.

## Operation

Read [RUNBOOK.md](RUNBOOK.md). The code depends on the already-restored private Colab/Drive project and verified input artifacts. This is a source-and-evidence release, not a standalone dataset or complete environment. No vendor raw data or model binaries are included.

See [research_evidence.json](research_evidence.json) for the retained metrics.
