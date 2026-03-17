# Architecture

Modules map directly to PRD sections:

- `sp500_rl/data/*`: canonical WRDS/CRSP extraction, schema validation, data versioning (PRD 1)
- `sp500_rl/calendar.py`: monthly decision/execution timing (PRD 2.1)
- `sp500_rl/features.py`: eligibility, liquidity ranking, feature snapshots, context features (PRD 2.2-3.4)
- `sp500_rl/projection.py`: locked hard-constraint projection loop (PRD 4.3)
- `sp500_rl/simulator.py`: deterministic monthly simulator with costs and delisting events (PRD 2, 5)
- `sp500_rl/model.py`: fixed actor-critic architecture (PRD 6)
- `sp500_rl/training/ppo.py`: PPO updates + early stopping (PRD 7)
- `sp500_rl/baselines.py`: fair baseline implementations (PRD 8.3)
- `sp500_rl/evaluation.py`: fold/test evaluation + robustness checks (PRD 8.1, 8.4)
- `sp500_rl/artifacts.py`: run artifacts contract writer (PRD 9)
- `dashboard/app.py`: required Streamlit pages (PRD 10)
- `sp500_rl/guardrails.py`: run validity checks (PRD 11)
