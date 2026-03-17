# Building a Machine Learning Trading System for Stocks: Deep Learning Best Practices, Paper Trading Integration, and Live-Operations Design

Prepared for Bryson Smith  
Generated in the `sp500-rl-portfolio-agent-dashboard-v1` workspace  
March 8, 2026

## Abstract

Machine learning for equities is attractive because markets produce large data sets, modern brokers expose programmable APIs, and deep learning has succeeded in vision, language, and sequential prediction. The difficulty is that stock-market prediction is a weak-signal, non-stationary, adversarial problem with frictions, regime shifts, hidden confounders, and strong feedback loops. Most projects fail for reasons that have little to do with model size: label leakage, unrealistic execution assumptions, poor risk controls, fragile data pipelines, and backtests that reward noise rather than durable edge. This paper explains what a serious stock-market machine-learning stack should look like, with emphasis on neural networks, deep learning, and the operational requirements needed to turn a research model into a paper-trading and eventually live-trading system. It also states a hard truth that should shape every design decision: no honest system can guarantee profitability. The goal is not to promise a magic model, but to define a defensible research and execution process that maximizes the chance of discovering real edge while minimizing blow-up risk.

The practical outcome of this paper is twofold. First, it provides a research framework for choosing data, labels, models, validation protocols, reward functions, and monitoring. Second, it maps those ideas into a deployable execution path using a paper-trading broker account. In this workspace, that path is implemented through a symbol-level target-weight exporter, an Alpaca rebalance script, and live-trading safety gates that keep the default mode in paper trading. The paper argues that profitability, if it ever arrives, is the byproduct of disciplined experimentation, robust risk management, and operational reliability. It is not something that can be asserted in advance by a neural network architecture.

## 1. Introduction

The phrase "use AI to trade stocks" hides several different problems. One problem is forecasting: estimating whether the next return, return rank, volatility state, or spread movement is favorable. A second problem is portfolio construction: translating forecasts into position sizes subject to diversification, turnover, and liquidity constraints. A third problem is execution: getting orders into the market in a way that reflects actual fill mechanics and market microstructure. A fourth problem is operations: handling bad data, broken jobs, delayed quotes, stale models, and abnormal PnL. A usable trading system must solve all four.

This distinction matters because many beginner projects collapse everything into a single neural network and then evaluate it with a simplistic backtest. That usually produces fragile results. A better design separates the system into layers. One layer engineers and validates features. Another layer predicts expected return, risk, or rank. A downstream optimizer or policy converts those predictions into weights. A separate broker bridge compares target weights against the current account and produces concrete orders. Risk controls wrap every layer. Monitoring sits outside the strategy and asks whether the system is healthy enough to trade at all.

The current project in this workspace already follows part of that philosophy. Its main architecture separates feature engineering, supervised alpha modeling, and portfolio reinforcement learning. That is a stronger starting point than a monolithic "let PPO learn the whole market" design because it acknowledges a key sample-efficiency problem: the model that chooses monthly portfolio weights receives far fewer labeled decisions than the model that predicts next-period cross-sectional returns. In other words, portfolio decision-making and security forecasting are related but not identical learning problems.

## 2. Why Stock-Market Machine Learning Is Hard

A stock model competes in a domain where other participants are also modeling the market. Even if one assumes no strict strong-form efficiency, the residual predictable signal in large-cap US equities is usually small relative to noise. The model is not predicting a stable natural law. It is predicting behavior in a system whose participants adapt, where transaction costs matter, and where the data-generating process changes after macro shocks, policy moves, structural industry shifts, or crowding.

Several recurring failure modes dominate ML trading projects:

- The model learns future information accidentally leaked through features, labels, survivorship bias, or accounting data that were not actually available at decision time.
- The backtest prices are easier than real execution prices because the simulation ignores spreads, queue position, market impact, borrow constraints, and overnight gap risk.
- Feature importance is unstable across regimes, so the strategy wins in one sample and dies when the regime changes.
- The model is tuned against too many hyperparameters on too little effective data, creating backtest overfitting.
- The signal exists but is too small to survive costs, taxes, slippage, and operational friction.
- The idea works in paper trading but fails in production because the infrastructure does not manage order state, stale data, or abnormal account conditions.

These difficulties imply a different definition of success. A credible ML trading system does not begin by asking, "Which neural net will make me rich?" It begins by asking, "Can I produce a process that is point-in-time correct, cost-aware, risk-limited, and operationally robust enough that any measured edge has a chance to be real?"

## 3. Data Foundations and Label Design

Data quality matters more than architecture choice. If the input data are wrong, stale, or misaligned, the model will learn fake signal regardless of how advanced the network looks. A robust equities pipeline usually needs at least the following:

- Price and volume history adjusted for splits and corporate actions.
- Index membership or investable-universe history that is point-in-time correct.
- Sector and industry classification history.
- Fundamental data with release timestamps or a conservative lag policy.
- Optional estimates, sentiment, news, or microstructure feeds if the strategy horizon requires them.
- Mapping tables that connect internal identifiers such as `permno` to live broker symbols.

For daily or monthly stock selection, the most useful labels are usually not raw next-day price direction. They are horizon-specific forward returns, residualized returns, return ranks, volatility-adjusted returns, downside-risk events, or multi-task labels that combine return with risk. If the strategy is cross-sectional, rank-based labels are often more stable than trying to predict exact return magnitudes. If the strategy is long-only, the model may only need to identify relative winners, not estimate a perfect absolute forecast.

Labeling must obey decision-time reality. If the portfolio is formed at the close on the last trading day of the month, every feature has to be available before that decision and every label must start after the decision. Accounting data are especially dangerous because financial statements arrive after quarter end. The correct practice is not "quarterly value from Q1 used for all of Q1." The correct practice is "Q1 value becomes eligible only after its filing date or after a conservative lag."

In this workspace, the feature pipeline already emphasizes no-lookahead behavior, leakage auditing, and membership point-in-time checks. That is the right habit. Every future model, including deep learning models, should inherit these constraints rather than bypass them for convenience.

## 4. Feature Engineering Best Practices

Machine learning does not remove the need for feature design. Even deep models benefit from carefully structured inputs. The main difference is that deep models can learn interactions and temporal transformations that would otherwise need to be engineered manually.

For medium-frequency stock selection, useful features fall into several families:

- Momentum and trend: 1-month, 3-month, 6-month, and 12-month returns, moving-average spreads, breakout distance, MACD-style signals.
- Volatility and risk: rolling volatility, downside deviation, drawdown, beta proxies, realized range.
- Volume and liquidity: dollar volume, turnover, abnormal volume, spread proxies.
- Mean reversion and stretch: RSI, Bollinger distance, z-scored residual return.
- Cross-sectional valuation and quality: earnings yield, profitability, margin stability, leverage, asset growth, share issuance.
- Regime and macro context: index volatility, term spread, credit spread, rate level, dollar strength, sector dispersion.
- Event-aware features: days since earnings, post-announcement drift windows, analyst revision changes.

Two best practices matter more than feature count. First, normalize within the right context. Some features should be standardized through time for each stock; others should be ranked or z-scored cross-sectionally on each rebalance date. Second, preserve a clear separation between raw inputs and derived model-ready tensors so the same feature logic can be audited independently of the training loop.

Deep learning changes the representation question. Instead of feeding only a flat tabular vector, you can represent each stock as a bundle of modalities:

- A tabular cross-sectional vector for static and slowly moving signals.
- A recent sequence of returns, volume, and volatility for temporal pattern extraction.
- A graph neighborhood for industry or correlation structure.
- Optional event embeddings for scheduled macro releases or earnings proximity.

This multimodal representation lets the model learn richer interactions without abandoning the structure that humans understand.

## 5. Neural Networks and Deep Learning for Stocks

Deep learning is not a single method. It is a family of architectures with different assumptions about data structure. Choosing the wrong family is a common mistake.

### 5.1 Multilayer Perceptrons for Tabular Factors

For factor-style monthly or weekly stock selection, a multilayer perceptron can model nonlinear interactions across engineered features. An MLP is simple, fast, and easy to regularize, but it has no built-in understanding of time order. It works best when the temporal dimension has already been summarized into features such as trailing returns, realized volatility, and event windows.

Best practices for MLPs in finance:

- Keep the network relatively small unless you have very large cross-sectional coverage and a long history.
- Use normalization layers carefully. Batch normalization can be unstable on small or regime-shifting batches; layer normalization is often easier to manage.
- Favor robust losses such as Huber or rank losses when raw-return outliers dominate.
- Use dropout and weight decay, but do not assume they fix leakage or non-stationarity.

### 5.2 LSTMs and GRUs for Sequential Inputs

Recurrent networks such as LSTMs and GRUs are useful when each stock is represented by a short sequence of observations, for example the last 20, 60, or 252 trading days of selected features. They can model persistence, reversal, and sequence order, but they are harder to train than MLPs and are not always superior to simpler temporal alternatives.

Best practices for recurrent models:

- Keep sequence windows aligned with the strategy horizon. A 5-day intraday model and a monthly rebalance model should not share the same sequence design.
- Limit feature count inside the recurrent stream. Stuffing dozens of noisy channels into a small LSTM often hurts generalization.
- Use masked batching and stable padding so the network handles newly added or temporarily missing securities consistently.
- Evaluate whether the recurrent encoder truly adds value beyond well-engineered summary features.

### 5.3 Temporal Convolutional Networks

Temporal convolutional networks are underused in trading projects. They often provide better parallelism and cleaner optimization than recurrent networks while still capturing local sequential structure. For medium-frequency features, a TCN can be a strong default when you want temporal context without the complexity of attention over long sequences.

### 5.4 Transformers

Transformers are attractive because they model long-range dependencies and flexible interactions. In finance, they are most useful when you genuinely need long context, multiple modalities, or set-wise attention across securities or events. They are not automatically better for factor-tabular data. Their data appetite is large, and over-parameterized transformers can memorize idiosyncratic historical noise instead of persistent market structure.

Useful transformer patterns in equities include:

- Time-series encoders over recent feature sequences.
- Set transformers across the eligible universe to let the model understand relative opportunity.
- Cross-attention between stock features and regime context.
- Multi-horizon forecasting where a single model predicts several horizons jointly.

### 5.5 CNNs and DeepLOB-Style Models

Convolutional architectures are more common in high-frequency or limit-order-book settings. The DeepLOB literature is relevant when the raw input is a structured microstructure tensor rather than end-of-day factors. That line of work shows that neural nets can extract local spatial and temporal patterns from order-book states, but it does not imply that the same architecture is ideal for monthly stock selection. The best architecture must match the data frequency and market microstructure regime.

### 5.6 Graph Neural Networks

Graph neural networks can encode relationships among securities through sector links, supply-chain relationships, correlation structure, or learned similarity. In practice, they are promising but easy to misuse. If the graph is static and crude, the network may mostly repackage sector exposure. If the graph leaks future correlation structure, the results are invalid. Graph layers are most credible when they encode a relationship the model cannot already infer from simpler inputs and when the graph is updated using only information available at the time.

### 5.7 Deep Learning Versus Tree Models

One uncomfortable but important best practice is to benchmark neural nets against strong non-neural baselines. On tabular financial features, gradient-boosted trees are often hard to beat. If a LightGBM or XGBoost baseline outperforms a deep model with less complexity and better stability, the correct response is not to force a neural net into the system. The correct response is to use the better model or reserve deep learning for the part of the problem where it provides real incremental value, such as temporal encoding or portfolio policy learning.

That is why the current project's three-layer framing is sensible. A tree model can handle cross-sectional alpha prediction, while a downstream neural policy or optimizer can handle allocation under constraints. Deep learning should be applied where its representational flexibility justifies its complexity.

## 6. Training Objectives and Loss Functions

Return prediction is only one objective. In trading, the choice of target and loss function determines what the model learns to care about.

Common supervised objectives include:

- Regression on forward return.
- Regression on volatility-adjusted or benchmark-relative return.
- Classification of top-quantile outperformers.
- Rank losses such as pairwise ranking or listwise ranking.
- Multi-task learning that predicts 1-month return, 3-month return, and future volatility simultaneously.

For many stock-selection strategies, rank-aware objectives are better aligned with downstream portfolio use than raw-MSE regression. The portfolio only needs a useful ordering or expected-score surface, not a perfectly calibrated penny-level price target.

If the downstream portfolio layer uses risk-adjusted objectives, the supervised model should often expose uncertainty or auxiliary risk predictions. Examples include predictive variance, downside probability, or volatility forecasts. This allows the allocator to size positions based on both expected edge and estimated fragility.

Reinforcement learning objectives add another layer. A portfolio policy may optimize differential Sharpe, active return relative to a benchmark, turnover-adjusted reward, or a constrained utility. The critical best practice is to make the reward reflect costs and risk. An RL policy rewarded only on raw return will overtrade and concentrate because the simulator told it that frictionless aggression is free.

## 7. Validation, Backtesting, and the War on Leakage

Validation is the center of the whole enterprise. A brilliant architecture evaluated badly is useless.

The minimum acceptable protocol for equities is walk-forward evaluation. The model must be trained on data that would have existed before the validation period, then rolled forward in time without peeking. Random cross-validation is generally invalid because it mixes regimes and future information. For cross-sectional stock selection, the right question is not whether the model can fit pooled history; it is whether it can survive unseen future windows with costs included.

Key validation rules:

- Use point-in-time index membership and delisted names. Survivorship bias is fatal.
- Use point-in-time fundamentals or impose conservative lags.
- Separate training, validation, and test periods chronologically.
- Retrain on a realistic schedule. Monthly retraining in the backtest should correspond to an operational retraining pipeline.
- Include transaction costs, slippage assumptions, and minimum trade thresholds.
- Measure stability across folds, regimes, sectors, and turnover buckets.
- Benchmark against passive, equal-weight, and simple factor baselines.

Metrics should include more than CAGR. A professional report should at least cover:

- Information coefficient or rank correlation between forecasts and realized returns.
- Active return relative to the benchmark.
- Information ratio or Sharpe ratio.
- Max drawdown and drawdown duration.
- Turnover and cost drag.
- Hit rate by bucket or decile spread.
- Performance by regime and crisis windows.

If one run produces extraordinary numbers while adjacent folds do not, assume overfitting until proven otherwise. Real equity edges are usually modest. Suspiciously high information ratios or implausibly smooth equity curves should be treated as a debugging signal, not a victory lap.

## 8. Reinforcement Learning in Trading

Reinforcement learning is compelling because portfolio management is sequential. Today's action affects tomorrow's state through holdings, cash, and transaction costs. However, RL in trading is regularly oversold. It is data-hungry, unstable, and highly sensitive to simulator design. If the environment is unrealistic, the policy learns unrealistic behavior with great confidence.

RL makes the most sense after you have already established a plausible signal layer. The alpha model estimates opportunity; the RL or optimizer layer decides how aggressively and smoothly to express it. This reduces the burden on the RL policy. Instead of discovering the entire market structure from sparse rewards, it only needs to solve the allocation problem.

Best practices for RL in equities:

- Feed the policy richer state than prices alone: current weights, scores, risk context, and turnover context.
- Use dense intermediate rewards when appropriate, but ensure they correspond to realizable outcomes.
- Penalize turnover explicitly.
- Compare against deterministic optimizers and heuristic baselines.
- Calibrate the simulator carefully. Reward hacking is rampant when the environment omits real frictions.
- Keep sample budgets and runtime budgets explicit. Expensive training runs without a measured ETA are a planning failure.

The current project already contains performance-minded RL design choices such as sequence encoders, auxiliary objectives, and configurable reward shaping. That is useful, but the same standard still applies: no PPO run should be believed unless the evaluation pipeline is stronger than the model's ability to exploit simulator shortcuts.

## 9. From Model Scores to Tradeable Portfolio Weights

A model output is not an order ticket. It becomes economically meaningful only after portfolio construction.

For a long-only equity strategy, portfolio construction usually includes:

- Signal normalization or temperature scaling.
- Security selection, such as top-k ranking.
- Position sizing based on score, volatility, liquidity, and correlation.
- Constraints on gross exposure, single-name concentration, sector concentration, and turnover.
- Optional benchmark-awareness if the goal is active return rather than absolute return.

Even a simple allocator can materially improve robustness. If the model produces scores for 500 stocks, the portfolio layer can zero out tiny allocations, cap any single name at 5 percent, constrain sector overweights, and smooth transitions from prior holdings. These controls will lower backtest fantasy returns in exchange for higher realism. That trade is healthy.

In a live system, portfolio construction should also emit machine-readable target weights so the execution layer has a clean contract. This workspace now includes a path for that. The `export_target_weights.py` script maps `permno`-level weights into symbol-level target weights, which is the format a broker bridge can actually use.

## 10. Broker Integration and Paper Trading

Paper trading is where research first encounters market plumbing. The objective is not just to see whether the model makes money in a sandbox. It is to verify that the entire system behaves correctly under broker constraints.

An execution bridge needs to do the following:

1. Read target weights produced by the portfolio layer.
2. Pull current account equity, cash, buying power, and current positions from the broker.
3. Fetch live or near-live reference prices for symbols that are not currently held.
4. Compute target notional by symbol.
5. Compare target notional against current notional.
6. Convert the delta into order intents with minimum-size thresholds.
7. Check turnover and concentration limits one more time before submit.
8. Preview the rebalance clearly.
9. Submit only when explicitly authorized.

That is the operational contract implemented in this workspace's new Alpaca tools. The `alpaca_rebalance.py` script defaults to preview mode and paper trading. It requires explicit `--submit` to place orders. It also refuses live trading unless the operator sets `SP500_RL_ALLOW_LIVE=1`. This is a deliberate control. A profitable backtest does not justify removing the human checkpoint.

Official Alpaca documentation provides dedicated paper-trading infrastructure, trading endpoints, positions endpoints, and latest-quote endpoints, which makes it a practical bridge for a personal research system [1][2][3][4]. From an engineering perspective, broker integration is not mainly about clever code. It is about predictable state transitions, clear audit logs, and safety defaults.

## 11. Risk Management Is Part of the Model

Risk management is not a post-processing layer that can be bolted on after the alpha is "good enough." It determines whether the strategy survives long enough to discover whether the alpha is real.

A minimally serious live-ops risk stack should include:

- Hard caps on single-name and sector exposure.
- Gross and net exposure limits.
- Maximum daily loss, maximum drawdown, and volatility circuit breakers.
- Trade-size minimums and maximum turnover limits.
- Data freshness checks.
- Broker-status checks, including blocked accounts and rejected orders.
- Kill switches that flatten or freeze trading on abnormal conditions.

The SEC's market access framework is aimed at broker-dealers, not hobby quants, but the underlying principle applies broadly: automated trading requires pre-trade and post-trade controls, not just a signal [5]. If a system can create orders automatically, it can also create bad orders automatically. The point of risk controls is not to reduce every loss. It is to keep one bad assumption, one bad feed, or one bad deploy from compounding into catastrophic damage.

A strong design separates three classes of protection:

- Strategy-level limits: exposure, leverage, turnover, benchmark deviation.
- Execution-level limits: reject if price missing, stale, or out of allowed range; reject if order delta too large; reject if account blocked.
- Operational-level limits: halt on stale model artifact, failed job, unexpected symbol mapping, or API errors above threshold.

## 12. Monitoring, Logging, and Incident Response

A live trading system without monitoring is unfinished. In fact, it is more accurate to say it is irresponsible.

At minimum, monitoring should answer these questions in real time:

- Did the data pipeline finish and are the inputs fresh?
- Which model version generated today's targets?
- What were the target weights and what changed from yesterday?
- Which orders were submitted, acknowledged, partially filled, rejected, or canceled?
- What is the account exposure now?
- How does realized PnL compare with expected behavior?
- Are any positions stuck because orders failed or symbols became untradeable?

The logs should allow a postmortem without guesswork. For every rebalance, preserve:

- Decision timestamp.
- Model artifact identifier and config hash.
- Input data version.
- Target-weight file.
- Order preview.
- Broker responses.
- Fill reports.
- Exposure snapshot after fills.

Incident response also deserves explicit design. Examples:

- If quotes are unavailable for more than a threshold, freeze submission and alert.
- If a symbol mapping is missing, drop the symbol and mark the rebalance incomplete.
- If too many orders are rejected, cancel the remainder and halt.
- If realized turnover exceeds the plan, investigate whether position state was stale.
- If drawdown breaches a hard stop, shift to cash or stop trading until reviewed.

These rules are unglamorous, but they are the difference between a research toy and a trading system.

## 13. What "Profitable" Really Means

The user's request explicitly asks for a system that can "manage live trading and be profitable." The correct answer is that the system can be designed to trade, manage risk, and evaluate performance, but no honest engineer can guarantee profitability in advance. Profitability is not a software feature flag.

There are several reasons for this:

- Market edge decays as it becomes crowded or as the regime changes.
- Slippage and fill quality differ between backtest, paper trading, and live trading.
- Taxes, fees, borrow costs, and constraints can erase gross alpha.
- Even a valid edge may experience long drawdowns.
- Model confidence is not calibrated certainty.

The right operational standard is therefore staged validation:

1. Research backtest with realistic assumptions.
2. Walk-forward out-of-sample testing.
3. Paper trading with full order and monitoring stack.
4. Tiny-capital live trading.
5. Slow scaling only after the live distribution resembles the paper distribution.

If the live paper-trading metrics diverge materially from the backtest, the system should be treated as unproven, not "temporarily unlucky." Professional trading teams survive because they are more skeptical of their own models than retail narratives usually are.

## 14. Recommended System Architecture

A robust architecture for this project should follow a layered design:

### Research Layer

- Canonical historical data store.
- Point-in-time feature generation.
- Label generation with conservative lags.
- Experiment tracking and artifact storage.
- Baseline models and deep-learning models.

### Modeling Layer

- Supervised alpha model for cross-sectional signal.
- Optional temporal encoder for recent sequences.
- Optional portfolio policy or optimizer.
- Calibration jobs that report throughput, memory use, and ETA before expensive runs.

### Portfolio Layer

- Weight normalization and selection.
- Risk caps and turnover management.
- Target-weight export.

### Execution Layer

- Broker state fetch.
- Delta computation from target weights.
- Order preview.
- Submit path guarded by paper-mode default.
- Reconciliation and logging.

### Control Layer

- Monitoring dashboards.
- Kill switches.
- Drawdown and data-freshness alerts.
- Model-version registry and rollback path.

This architecture avoids the common beginner mistake of letting research code talk directly to a broker. Instead, the broker only sees a validated, low-dimensional contract: target weights and explicit risk settings.

## 15. Best Practices by Project Stage

### Stage 1: Baselines Before Deep Learning

Begin with deterministic baselines and strong tabular models:

- Equal-weight benchmark.
- Momentum and mean-reversion heuristics.
- Sector-neutral or volatility-scaled variants.
- LightGBM or XGBoost alpha baseline.

If these are not beaten cleanly out-of-sample, a deep model is unlikely to rescue the project.

### Stage 2: Add Deep Learning Where It Has Structural Advantage

Add a deep model only when the data structure justifies it:

- Sequence encoders for daily feature histories.
- Transformers for multi-horizon or cross-asset attention.
- Graph layers for structured relationships.
- RL for allocation under path-dependent constraints.

### Stage 3: Raise the Validation Bar

Before trusting results:

- Run multiple chronological folds.
- Stress costs and slippage.
- Check behavior in crisis windows.
- Examine performance by sector and turnover bucket.
- Compare live paper orders against the model's expected targets.

### Stage 4: Operational Hardening

Before real money:

- Enforce environment-based live-trading gates.
- Add alerts and kill switches.
- Validate order reconciliation.
- Dry-run all scheduled jobs.
- Test failure cases, not just success cases.

## 16. Deep Learning Model Recommendations for This Workspace

Given the current project structure, the most defensible path is not "replace everything with a giant transformer." It is a staged hybrid design:

1. Keep or improve the supervised alpha layer as the primary security-selection signal.
2. Use a small temporal encoder for recent daily features per stock.
3. Fuse the temporal embedding with cross-sectional tabular features.
4. Feed the fused signal into either:
   1. A constrained deterministic allocator.
   2. The existing alpha-aware PPO policy if it continues to add value out of sample.
5. Export symbol-level target weights to the execution bridge.

This hybrid approach respects two empirical realities. First, tabular finance data often respond well to tree methods. Second, deep learning may still add value through sequence compression, representation learning, or allocation logic. The architecture should reflect where each method is strongest, not the desire to say the system is "fully neural."

Concretely, if I were prioritizing research for this project, I would use:

- A tree-based or modest MLP baseline for the cross-sectional alpha head.
- A 20-to-63 day temporal encoder using either a TCN or compact transformer.
- Multi-task targets: 1-month rank return, 3-month rank return, and forward volatility.
- Explicit temperature scaling or score normalization before allocation.
- A portfolio layer that caps names at 5 percent and enforces turnover constraints.
- Paper trading for at least several months before any live-capital escalation.

## 17. Operational Checklist for Real Deployment

The following checklist is what "everything you would need built" actually means in practice:

1. Data:
   1. Historical prices, volume, universe history, and mappings.
   2. Point-in-time fundamentals or conservative lag policy.
   3. Live quote source and health checks.
2. Research:
   1. Reproducible configs.
   2. Walk-forward evaluation.
   3. Baselines and ablation tests.
   4. Artifact versioning.
3. Modeling:
   1. Train script.
   2. Validation script.
   3. Calibration run for ETA and resource use.
4. Portfolio:
   1. Weight caps.
   2. Turnover control.
   3. Exportable target weights.
5. Execution:
   1. Broker API client.
   2. Position fetch.
   3. Quote fetch.
   4. Order preview.
   5. Submit gate.
   6. Reconciliation logs.
6. Risk:
   1. Kill switch.
   2. Max drawdown stop.
   3. Stale-data stop.
   4. Exposure and turnover limits.
7. Monitoring:
   1. Scheduler visibility.
   2. Alerts.
   3. Daily audit report.
8. Governance:
   1. Live-trading permissions separated from research.
   2. Small-capital rollout plan.
   3. Postmortem discipline.

This workspace now covers part of that list directly through the research system, the new target-weight exporter, the Alpaca paper-trading bridge, and the paper-trading setup guide. It does not honestly cover guaranteed profitability, because no system can.

## 18. Practical Next Steps for This Repository

The immediate next steps I would recommend are:

1. Use the existing backtest and evaluation tools to generate a current `weights_monthly.csv` artifact from the strategy variant you trust most.
2. Export the latest symbol-level target weights with `scripts/export_target_weights.py`.
3. Connect an Alpaca paper account using the provided environment example.
4. Run `scripts/alpaca_rebalance.py` in preview mode for several cycles and inspect differences between intended and resulting account state.
5. Add broker reconciliation logs and a daily summary report if you want a stronger operations loop.
6. Only after paper trading stabilizes should you consider tiny live deployment, and even then only with the live-trading gate deliberately enabled.

Separately, on the research side:

1. Benchmark the current LightGBM alpha layer against a compact temporal model.
2. Run ablations that remove or add sequence features to see whether the deep component adds stable information coefficient.
3. Compare deterministic constrained allocation against PPO under the same alpha inputs.
4. Record live paper-trading slippage and drift from target weights to improve the simulator.

## 19. Conclusion

Machine learning can be used in the stock market, but the path to a credible system is narrower and more operational than most people expect. The hard part is not merely choosing a neural network. The hard part is preserving point-in-time correctness, measuring edge honestly, paying costs, managing turnover, integrating with a broker safely, and surviving the operational reality of live trading. Deep learning belongs in that stack when it matches the structure of the problem, such as temporal encoding, multimodal feature fusion, or sequential allocation under constraints. It does not belong there as a branding exercise.

The correct way to connect research to execution is through staged, auditable components. This repository now supports that approach: the research stack produces target weights; the export script maps them to symbols; the broker bridge previews and optionally submits paper trades; and the live path remains intentionally gated. That is the right foundation. If the research edge proves real through disciplined walk-forward testing and paper trading, it may justify small live deployment. If it does not, the system should fail safely and visibly. In trading, that is not a disappointing outcome. It is what competent engineering looks like.

## References

[1] Alpaca Markets. Paper Trading. Official documentation. https://docs.alpaca.markets/docs/paper-trading

[2] Alpaca Markets. Working with Orders. Official documentation. https://docs.alpaca.markets/docs/working-with-orders

[3] Alpaca Markets. Get All Open Positions. Official API reference. https://docs.alpaca.markets/reference/getallopenpositions

[4] Alpaca Markets. Latest Stock Quotes Endpoint. Official API reference. https://docs.alpaca.markets/reference/stocklatestquotes-1

[5] U.S. Securities and Exchange Commission. Rule 15c3-5, Market Access Rule resources and related controls guidance. Official SEC materials. https://www.sec.gov

[6] Investor.gov. Investor alerts and education on artificial intelligence and investment fraud. Official U.S. investor education resources. https://www.investor.gov

[7] Kelly, B., Pruitt, S., and Su, Y. Machine Learning in Asset Pricing. National Bureau of Economic Research working paper. https://www.nber.org/papers/w28807

[8] Vaswani, A. et al. Attention Is All You Need. arXiv. https://arxiv.org/abs/1706.03762

[9] Lim, B. et al. Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting. arXiv. https://arxiv.org/abs/1912.09363

[10] Zhang, Z., Zohren, S., and Roberts, S. DeepLOB: Deep Convolutional Neural Networks for Limit Order Books. arXiv. https://arxiv.org/abs/1808.03668

[11] Liu, X.-Y. et al. FinRL: A Deep Reinforcement Learning Library for Automated Stock Trading in Quantitative Finance. arXiv. https://arxiv.org/abs/2011.09607

[12] Knight Capital Group case materials and subsequent regulatory summaries are a standing reminder that automated trading failures are operational failures as much as modeling failures. A starting summary is available via SEC and major exchange/regulatory reports.
