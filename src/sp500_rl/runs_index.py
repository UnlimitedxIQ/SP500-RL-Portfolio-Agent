from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def build_runs_index(runs_dir: str | Path, out_path: str | Path) -> pd.DataFrame:
    root = Path(runs_dir)
    rows: list[dict[str, object]] = []
    if not root.exists():
        df = pd.DataFrame()
        df.to_parquet(out_path, index=False)
        return df

    for run_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        cfg_p = run_dir / "config.json"
        met_p = run_dir / "summary_metrics.json"
        if not cfg_p.exists() or not met_p.exists():
            continue
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        metrics = json.loads(met_p.read_text(encoding="utf-8"))
        ppo = metrics.get("ppo_policy", {}) if isinstance(metrics, dict) else {}

        rows.append(
            {
                "run_id": cfg.get("run_id", run_dir.name),
                "fold_id": cfg.get("fold_id", ""),
                "seed": cfg.get("seed", None),
                "cost_rate": cfg.get("cost_rate", None),
                "cost_bps": cfg.get("cost_bps", None),
                "slippage_bps": cfg.get("slippage_bps", None),
                "delist_penalty_bps": cfg.get("delist_penalty_bps", None),
                "k_select": cfg.get("k_select", None),
                "n_eligible": cfg.get("n_eligible", None),
                "lambda_tc": cfg.get("lambda_tc", None),
                "lambda_te": cfg.get("lambda_te", None),
                "lambda_dd": cfg.get("lambda_dd", None),
                "pooling_type": cfg.get("pooling_type", None),
                "sequence_model_type": cfg.get("sequence_model_type", None),
                "gnn_enabled": cfg.get("gnn_enabled", None),
                "guardrails_pass_only": bool(cfg.get("guardrails_pass", False)),
                "ppo_cagr": ppo.get("cagr", None),
                "ppo_ir": ppo.get("ir", None),
                "ppo_max_drawdown": ppo.get("max_drawdown", None),
                "path": str(run_dir),
            }
        )

    df = pd.DataFrame(rows)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return df
