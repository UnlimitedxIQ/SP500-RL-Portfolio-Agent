# Acceptance Checklist

- [ ] Projection constraints hold in unit tests (`tests/unit/test_projection.py`)
- [ ] Monthly decision/execution timing test passes (`tests/unit/test_timing.py`)
- [ ] No-lookahead guard test passes (`tests/unit/test_no_lookahead.py`)
- [ ] Delisting liquidation + penalty + cash behavior test passes (`tests/unit/test_delisting.py`)
- [ ] Top-K mask safety test passes (`tests/unit/test_topk_mask.py`)
- [ ] Artifact schema integration test passes (`tests/integration/test_artifact_schema.py`)
- [ ] Guardrails report indicates pass for comparison-valid runs
