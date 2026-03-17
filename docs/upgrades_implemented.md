# Upgrades Implemented (U1-U13)

This maps the uploaded `upgrades_before_build.md` checklist to implemented code.

- U1 Checkpointing + validation selection
  - `src/sp500_rl/training/ppo.py`
  - `src/sp500_rl/main.py`
  - Artifacts: `checkpoints/checkpoint_best.pt`, `checkpoints/checkpoint_last.pt`, `validation_history.csv`

- U2 Leakage sentinel audit
  - `src/sp500_rl/features.py`
  - `src/sp500_rl/guardrails.py`
  - Artifact: `leakage_audit.csv`

- U3 Cost/slippage/delisting config parameterization
  - `src/sp500_rl/config.py`
  - `src/sp500_rl/simulator.py`
  - New config knobs: `cost_bps`, `slippage_bps`, `delist_penalty_bps`

- U4 Deterministic runner command
  - `run_experiment.py`
  - `src/sp500_rl/main.py` (`run_experiment` subcommand)

- U5 Attention pooling
  - `src/sp500_rl/model.py` (`pooling_type=attention`, masked multi-head pooling)

- U6 Separate actor/critic trunks
  - `src/sp500_rl/model.py` (`separate_actor_critic_trunks=true`)

- U7 Position-state features
  - `src/sp500_rl/simulator.py` (state tracking: `prev_prev_weights`, `holding_age_months`)
  - `src/sp500_rl/training/ppo.py` and `src/sp500_rl/evaluation.py` (input assembly)

- U8 Auxiliary supervised head
  - `src/sp500_rl/model.py` (`aux_head`)
  - `src/sp500_rl/training/ppo.py` (`aux_loss_alpha`)
  - `src/sp500_rl/features.py` (forward target percentile)

- U9 Regime embedding
  - `src/sp500_rl/features.py` (3-bin vol regime one-hot added to context)
  - `src/sp500_rl/config.py` (`use_regime_embedding`)

- U10 Realistic execution option
  - `src/sp500_rl/simulator.py` (`execution_price_mode=close|vwap_proxy`, slippage application)

- U11 Set Transformer encoder
  - `src/sp500_rl/model.py` (`set_transformer_layers`, `set_transformer_heads`)

- U12 Sequence model per asset
  - `src/sp500_rl/features.py` (sequence windows per asset)
  - `src/sp500_rl/model.py` (`sequence_model_type=none|lstm|tcn|transformer`)

- U13 GNN over stock relations
  - `src/sp500_rl/model.py` (`SectorGNNLayer`, `gnn_enabled`, `gnn_layers`)
  - Sector-based message passing relation implemented for V1.1.
