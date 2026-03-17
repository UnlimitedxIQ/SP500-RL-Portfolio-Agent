from __future__ import annotations

import argparse
import os
import sys
import time

from sp500_rl.config import RunConfig
from sp500_rl.main import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deterministic experiment runner")
    parser.add_argument("--config", required=True, help="Path to config JSON")
    parser.add_argument("--fold", default=None, help="Optional fold override")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed override")
    parser.add_argument("--run-id", default=None, help="Optional run_id override")
    return parser.parse_args()


def _should_retry(exc: Exception) -> bool:
    return not isinstance(exc, (FileNotFoundError, ValueError))


def main() -> None:
    args = parse_args()
    retry_count = int(os.environ.get("SP500_RL_RETRY_COUNT", "0"))
    max_retries = 0
    try:
        cfg = RunConfig.from_path(args.config)
        if cfg.auto_resume:
            max_retries = int(cfg.max_runtime_retries)
    except Exception:
        max_retries = 0

    try:
        run_pipeline(
            args.config,
            fold_override=args.fold,
            seed_override=args.seed,
            run_id_override=args.run_id,
        )
    except Exception as exc:
        if retry_count < max_retries and _should_retry(exc):
            next_retry = retry_count + 1
            print(f"runtime_failure_retrying attempt={next_retry}/{max_retries} error={type(exc).__name__}: {exc}")
            time.sleep(5)
            env = os.environ.copy()
            env["SP500_RL_RETRY_COUNT"] = str(next_retry)
            argv = [sys.executable, "-m", "run_experiment", *sys.argv[1:]]
            os.execvpe(sys.executable, argv, env)
        raise


if __name__ == "__main__":
    main()
