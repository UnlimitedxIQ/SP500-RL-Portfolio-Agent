# Model and PPO

Model (`sp500_rl/model.py`) follows PRD Section 6 exactly:

- Per-asset input: 13 dims (`8 features + prev weight + 4 context`)
- Shared encoder: `13->128->128` with ReLU
- Masked mean pooling to market embedding
- Actor head: `[h_i, m] -> 256->64->1` score
- Critic head: `128->128->64->1` value
- Dropout and LayerNorm disabled

Trainer (`sp500_rl/training/ppo.py`) uses PRD Section 7 defaults and early stopping:

- `Adam`, `lr=3e-4`, `gamma=1.0`, `gae_lambda=0.95`
- `clip_range=0.2`, `entropy_coef=0.01`, `value_coef=0.5`
- `rollout_steps=120`, `num_epochs=10`, `minibatch_size=256`
- Eval every 50 updates on validation IR, stop after 10 non-improving evals
