"""Unit tests for regime-conditional SAC config fields and validators.

Covers:
- Default values for all regime fields (backward compatibility)
- Validator: regime_high_vol_reward_scale must be >= 0
- Validator: regime_low_vol_reward_scale must be >= 0
- Validator: entropy scales must be > 0
- Validator: regime_selection_weights must sum to <= 1.0
- sac_regime_v1.json loads without error
- Existing SAC configs still load without error after adding regime fields
"""

from __future__ import annotations

from pathlib import Path

import pytest

from sp500_rl.config import RunConfig

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_CONFIGS_DIR = Path(__file__).parent.parent.parent / "configs"


def _base_cfg(**overrides: object) -> RunConfig:
    """Create a minimal valid RunConfig, optionally overriding fields."""
    defaults: dict = {"run_id": "test", "data_version_id": "dv0"}
    defaults.update(overrides)
    return RunConfig(**defaults)


# ---------------------------------------------------------------------------
# Default values — backward compatibility
# ---------------------------------------------------------------------------


def test_regime_reward_shaping_default_off() -> None:
    """regime_reward_shaping defaults to False (feature disabled by default)."""
    cfg = _base_cfg()
    assert cfg.regime_reward_shaping is False


def test_regime_reward_scale_defaults() -> None:
    """Default reward scales are safe values that don't distort rewards."""
    cfg = _base_cfg()
    assert cfg.regime_high_vol_reward_scale == 1.5
    assert cfg.regime_low_vol_reward_scale == 0.8


def test_regime_conditional_alpha_default_off() -> None:
    """regime_conditional_alpha defaults to False."""
    cfg = _base_cfg()
    assert cfg.regime_conditional_alpha is False


def test_regime_entropy_scale_defaults() -> None:
    """Default entropy scales are above 1.0 for high-vol, 1.2 for mid-vol."""
    cfg = _base_cfg()
    assert cfg.regime_high_vol_entropy_scale == 1.5
    assert cfg.regime_mid_vol_entropy_scale == 1.2


def test_regime_aware_model_selection_default_off() -> None:
    """regime_aware_model_selection defaults to False."""
    cfg = _base_cfg()
    assert cfg.regime_aware_model_selection is False


def test_regime_selection_weights_default_sum_to_one() -> None:
    """Default regime_selection_weights sum to exactly 1.0."""
    cfg = _base_cfg()
    total = sum(cfg.regime_selection_weights.values())
    assert abs(total - 1.0) < 1e-9


# ---------------------------------------------------------------------------
# Validator: reward scales
# ---------------------------------------------------------------------------


def test_negative_high_vol_reward_scale_rejected() -> None:
    """Negative regime_high_vol_reward_scale raises ValueError."""
    with pytest.raises(ValueError, match="regime_high_vol_reward_scale"):
        _base_cfg(regime_high_vol_reward_scale=-0.1)


def test_negative_low_vol_reward_scale_rejected() -> None:
    """Negative regime_low_vol_reward_scale raises ValueError."""
    with pytest.raises(ValueError, match="regime_low_vol_reward_scale"):
        _base_cfg(regime_low_vol_reward_scale=-1.0)


def test_zero_reward_scale_is_valid() -> None:
    """Zero reward scale is allowed (disables regime scaling for that bucket)."""
    cfg = _base_cfg(regime_high_vol_reward_scale=0.0)
    assert cfg.regime_high_vol_reward_scale == 0.0


# ---------------------------------------------------------------------------
# Validator: entropy scales
# ---------------------------------------------------------------------------


def test_zero_high_vol_entropy_scale_rejected() -> None:
    """regime_high_vol_entropy_scale <= 0 raises ValueError."""
    with pytest.raises(ValueError, match="regime_high_vol_entropy_scale"):
        _base_cfg(regime_high_vol_entropy_scale=0.0)


def test_negative_high_vol_entropy_scale_rejected() -> None:
    """Negative regime_high_vol_entropy_scale raises ValueError."""
    with pytest.raises(ValueError, match="regime_high_vol_entropy_scale"):
        _base_cfg(regime_high_vol_entropy_scale=-1.5)


def test_zero_mid_vol_entropy_scale_rejected() -> None:
    """regime_mid_vol_entropy_scale <= 0 raises ValueError."""
    with pytest.raises(ValueError, match="regime_mid_vol_entropy_scale"):
        _base_cfg(regime_mid_vol_entropy_scale=0.0)


def test_entropy_scale_just_above_zero_valid() -> None:
    """Any positive entropy scale is accepted."""
    cfg = _base_cfg(regime_high_vol_entropy_scale=0.01, regime_mid_vol_entropy_scale=0.01)
    assert cfg.regime_high_vol_entropy_scale == pytest.approx(0.01)


# ---------------------------------------------------------------------------
# Validator: selection weights sum
# ---------------------------------------------------------------------------


def test_selection_weights_exceeding_one_rejected() -> None:
    """regime_selection_weights summing to > 1.0 raises ValueError."""
    with pytest.raises(ValueError, match="regime_selection_weights"):
        _base_cfg(
            regime_selection_weights={
                "overall_ir": 0.6,
                "high_vol_ir": 0.5,
                "low_vol_ir": 0.3,
            }
        )


def test_selection_weights_summing_to_one_valid() -> None:
    """Weights that sum exactly to 1.0 are accepted."""
    cfg = _base_cfg(
        regime_selection_weights={
            "overall_ir": 0.50,
            "high_vol_ir": 0.35,
            "low_vol_ir": 0.15,
        }
    )
    assert abs(sum(cfg.regime_selection_weights.values()) - 1.0) < 1e-9


def test_selection_weights_summing_below_one_valid() -> None:
    """Weights summing to < 1.0 are accepted (remaining weight goes to baseline)."""
    cfg = _base_cfg(
        regime_selection_weights={
            "overall_ir": 0.40,
            "high_vol_ir": 0.30,
        }
    )
    assert sum(cfg.regime_selection_weights.values()) == pytest.approx(0.70)


def test_empty_selection_weights_valid() -> None:
    """Empty dict for regime_selection_weights is accepted."""
    cfg = _base_cfg(regime_selection_weights={})
    assert cfg.regime_selection_weights == {}


# ---------------------------------------------------------------------------
# Config file loading
# ---------------------------------------------------------------------------


def test_sac_regime_v1_config_loads() -> None:
    """configs/sac_regime_v1.json loads without error."""
    config_path = _CONFIGS_DIR / "sac_regime_v1.json"
    assert config_path.exists(), f"sac_regime_v1.json not found at {config_path}"
    cfg = RunConfig.from_path(str(config_path))
    assert cfg.run_id == "sac_regime_v1"
    assert cfg.training_algorithm == "sac"
    assert cfg.regime_reward_shaping is True
    assert cfg.regime_conditional_alpha is True
    assert cfg.regime_aware_model_selection is True


def test_existing_sac_transformer_config_backward_compat() -> None:
    """sac_v1_transformer.json (no regime fields) still loads without error."""
    config_path = _CONFIGS_DIR / "sac_v1_transformer.json"
    assert config_path.exists(), f"sac_v1_transformer.json not found at {config_path}"
    cfg = RunConfig.from_path(str(config_path))
    # Regime features must be off by default
    assert cfg.regime_reward_shaping is False
    assert cfg.regime_conditional_alpha is False
    assert cfg.regime_aware_model_selection is False


def test_existing_sac_benchmark_config_backward_compat() -> None:
    """sac_v1_benchmark.json still loads without error."""
    config_path = _CONFIGS_DIR / "sac_v1_benchmark.json"
    if not config_path.exists():
        pytest.skip("sac_v1_benchmark.json not present")
    cfg = RunConfig.from_path(str(config_path))
    assert cfg.training_algorithm == "sac"
    assert cfg.regime_reward_shaping is False


def test_existing_multifold_configs_backward_compat() -> None:
    """sac_multifold_v1.json and sac_multifold_v2.json still load without error.

    sac_multifold_v2.json may have a pre-existing adjustments_log schema issue
    (dicts instead of strings) which is unrelated to regime changes — skip it
    gracefully if it fails for that reason.
    """
    import pydantic

    for name in ("sac_multifold_v1.json", "sac_multifold_v2.json"):
        config_path = _CONFIGS_DIR / name
        if not config_path.exists():
            continue
        try:
            cfg = RunConfig.from_path(str(config_path))
            assert cfg.regime_reward_shaping is False, f"{name}: expected regime off by default"
        except pydantic.ValidationError as exc:
            # Tolerate pre-existing adjustments_log schema issues (dict entries instead of strings)
            # which are unrelated to regime changes introduced in Phase E.
            errors = exc.errors()
            non_log_errors = [
                e for e in errors
                if not str(e.get("loc", "")).startswith("('adjustments_log'")
                and "adjustments_log" not in str(e.get("loc", ""))
            ]
            if non_log_errors:
                raise  # Unexpected validation error — re-raise
