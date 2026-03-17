from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "runs"
RUNS_INDEX = ROOT / "runs_index.parquet"


@st.cache_data(show_spinner=False)
def load_runs_index() -> pd.DataFrame:
    if RUNS_INDEX.exists():
        return pd.read_parquet(RUNS_INDEX)
    return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_run_summary(run_id: str) -> dict:
    p = RUNS_DIR / run_id / "summary_metrics.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_run_config(run_id: str) -> dict:
    p = RUNS_DIR / run_id / "config.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False, ttl=2)
def load_live_progress() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    if not RUNS_DIR.exists():
        return pd.DataFrame()

    for run_dir in sorted(p for p in RUNS_DIR.iterdir() if p.is_dir()):
        progress_path = run_dir / "live_progress.json"
        if not progress_path.exists():
            continue
        try:
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        updates_run = int(progress.get("updates_run", progress.get("update", 0)))
        total_updates = int(progress.get("total_updates", 0))
        progress_pct = float(progress.get("progress_pct", 0.0))
        rows.append(
            {
                "run_id": str(progress.get("run_id", run_dir.name)),
                "fold_id": str(progress.get("fold_id", "")),
                "seed": progress.get("seed", None),
                "state": str(progress.get("state", "unknown")),
                "update": updates_run,
                "total_updates": total_updates,
                "progress_pct": progress_pct,
                "best_val_ir": progress.get("best_val_ir", None),
                "last_val_ir": progress.get("last_val_ir", None),
                "last_eval_update": progress.get("last_eval_update", None),
                "no_improve_count": progress.get("no_improve_count", None),
                "stop_reason": str(progress.get("stop_reason", "")),
                "started_at_utc": str(progress.get("started_at_utc", "")),
                "last_update_utc": str(progress.get("last_update_utc", "")),
                "completed_at_utc": str(progress.get("completed_at_utc", "")),
                "path": str(run_dir),
            }
        )

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("last_update_utc", ascending=False).reset_index(drop=True)


@st.cache_data(show_spinner=False)


def _run_control_state(run_id: str) -> dict[str, object]:
    run_root = RUNS_DIR / run_id
    control_dir = run_root / "control"
    pause_flag = control_dir / "pause.flag"
    pid_file = run_root / "pid.txt"
    return {
        "pause_flag": pause_flag.exists(),
        "pid": pid_file.read_text(encoding="utf-8").strip() if pid_file.exists() else "",
        "has_control_dir": control_dir.exists(),
    }


def _invoke_control_script(script_name: str, run_id: str) -> tuple[bool, str]:
    script = ROOT / "scripts" / script_name
    if not script.exists():
        return False, f"Missing script: {script}"
    try:
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(script),
                "-RunId",
                run_id,
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except Exception as exc:
        return False, str(exc)

    output = (proc.stdout or proc.stderr or "").strip()
    return proc.returncode == 0, output

def load_strategy_files(run_id: str, strategy: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = RUNS_DIR / run_id / strategy
    returns = pd.read_csv(base / "returns_monthly.csv") if (base / "returns_monthly.csv").exists() else pd.DataFrame()
    weights = pd.read_csv(base / "weights_monthly.csv") if (base / "weights_monthly.csv").exists() else pd.DataFrame()
    projection = pd.read_csv(base / "projection_log.csv") if (base / "projection_log.csv").exists() else pd.DataFrame()
    events = pd.read_csv(base / "events_log.csv") if (base / "events_log.csv").exists() else pd.DataFrame()
    return returns, weights, projection, events


def page_experiments_index() -> None:
    st.header("Experiments Index")
    idx = load_runs_index()
    if idx.empty:
        st.info("No runs index found. Run: python -m sp500_rl.main build-index --runs-dir runs --out runs_index.parquet")
        return

    fold_values = sorted([x for x in idx["fold_id"].dropna().unique().tolist()])
    seed_values = sorted([int(x) for x in idx["seed"].dropna().unique().tolist()])
    cost_col = "cost_bps" if "cost_bps" in idx.columns else "cost_rate"
    cost_values = sorted([float(x) for x in idx[cost_col].dropna().unique().tolist()])
    k_values = sorted([int(x) for x in idx["k_select"].dropna().unique().tolist()])
    n_values = sorted([int(x) for x in idx["n_eligible"].dropna().unique().tolist()])

    col1, col2, col3 = st.columns(3)
    fold = col1.multiselect("Fold", fold_values, default=fold_values)
    seed = col2.multiselect("Seed", seed_values, default=seed_values)
    cost = col3.multiselect("Cost", cost_values, default=cost_values)
    col4, col5 = st.columns(2)
    k_sel = col4.multiselect("K", k_values, default=k_values)
    n_sel = col5.multiselect("N", n_values, default=n_values)
    pass_only = st.checkbox("Guardrails Pass-Only", value=False)

    view = idx.copy()
    if fold:
        view = view[view["fold_id"].isin(fold)]
    if seed:
        view = view[view["seed"].isin(seed)]
    if cost:
        view = view[view[cost_col].isin(cost)]
    if k_sel:
        view = view[view["k_select"].isin(k_sel)]
    if n_sel:
        view = view[view["n_eligible"].isin(n_sel)]
    if pass_only and "guardrails_pass_only" in view.columns:
        view = view[view["guardrails_pass_only"] == True]  # noqa: E712

    st.dataframe(view.sort_values(["fold_id", "seed"], ascending=[True, True]), use_container_width=True)


def page_run_detail() -> None:
    st.header("Run Detail")
    idx = load_runs_index()
    run_ids = sorted(idx["run_id"].tolist()) if not idx.empty else []
    if not run_ids:
        st.info("No runs available.")
        return
    run_id = st.selectbox("Run", run_ids)
    strategy = st.selectbox(
        "Strategy",
        ["ppo_policy", "benchmark_spy", "equal_weight_eligible", "momentum_12_1_topk", "low_vol_topk", "momentum_plus_vol_filter"],
        index=0,
    )
    returns, weights, projection, _events = load_strategy_files(run_id, strategy)
    summary = load_run_summary(run_id)
    config = load_run_config(run_id)

    if returns.empty:
        st.warning("No returns data for selected run/strategy.")
        return

    kpi = st.columns(5)
    strat_metrics = summary.get(strategy, {})
    kpi[0].metric("CAGR", f"{100 * strat_metrics.get('cagr', 0):.2f}%")
    kpi[1].metric("IR", f"{strat_metrics.get('ir', 0):.3f}")
    kpi[2].metric("Max DD", f"{100 * strat_metrics.get('max_drawdown', 0):.2f}%")
    kpi[3].metric("Turnover", f"{strat_metrics.get('mean_turnover', 0):.3f}")
    kpi[4].metric("Total Cost", f"{strat_metrics.get('total_cost', 0):.4f}")

    plot_df = returns.copy()
    plot_df["date"] = pd.to_datetime(plot_df["date"])
    st.plotly_chart(
        px.line(plot_df, x="date", y=["equity_port", "equity_bench"], title="Equity Curve"),
        use_container_width=True,
    )
    st.plotly_chart(
        px.bar(plot_df, x="date", y="active_ret", title="Monthly Active Returns"),
        use_container_width=True,
    )
    dd = 1.0 - (plot_df["equity_port"] / plot_df["equity_port"].cummax())
    dd_df = pd.DataFrame({"date": plot_df["date"], "drawdown": dd})
    st.plotly_chart(px.area(dd_df, x="date", y="drawdown", title="Drawdown"), use_container_width=True)
    st.plotly_chart(
        px.line(plot_df, x="date", y=["turnover", "cost"], title="Turnover / Cost"),
        use_container_width=True,
    )

    # Sector exposure + top holdings (from rebalance detail parquet files).
    detail_dir = RUNS_DIR / run_id / strategy / "rebalance_detail"
    files = sorted(detail_dir.glob("*.parquet")) if detail_dir.exists() else []
    if files:
        rows = []
        for f in files:
            d = pd.read_parquet(f, columns=["sector", "w_final", "permno"])
            d["date"] = pd.Timestamp(f.stem)
            rows.append(d)
        all_detail = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
        if not all_detail.empty:
            sec = (
                all_detail.groupby(["date", "sector"], as_index=False)["w_final"]
                .sum()
                .sort_values(["date", "w_final"], ascending=[True, False])
            )
            st.plotly_chart(
                px.area(sec, x="date", y="w_final", color="sector", title="Sector Exposure"),
                use_container_width=True,
            )
            latest = all_detail[all_detail["date"] == all_detail["date"].max()].copy()
            top = latest.sort_values("w_final", ascending=False).head(20)
            st.subheader("Top Holdings (Latest Rebalance)")
            st.dataframe(top[["permno", "w_final", "sector"]], use_container_width=True)

    robustness = summary.get("robustness", {})
    cost_sens = robustness.get("cost_sensitivity", {})
    if cost_sens:
        st.subheader("Cost Sensitivity")
        cs_rows = [{"cost": k, **v} for k, v in cost_sens.items()]
        st.dataframe(pd.DataFrame(cs_rows), use_container_width=True)

    with st.expander("Config"):
        st.json(config)


def page_live_monitor() -> None:
    st.header("Live Monitor")
    cols = st.columns(3)
    auto_refresh = cols[0].checkbox("Auto-refresh", value=True)
    refresh_sec = cols[1].number_input("Refresh (sec)", min_value=2, max_value=60, value=5, step=1)
    show_completed = cols[2].checkbox("Show Completed", value=True)

    live = load_live_progress()
    if live.empty:
        st.info("No live progress files found yet. Start a run to populate live_progress.json.")
    else:
        view = live.copy()
        if not show_completed:
            view = view[view["state"] == "running"]
        st.dataframe(
            view[
                [
                    "run_id",
                    "state",
                    "update",
                    "total_updates",
                    "progress_pct",
                    "best_val_ir",
                    "last_val_ir",
                    "last_eval_update",
                    "no_improve_count",
                    "stop_reason",
                    "last_update_utc",
                ]
            ],
            use_container_width=True,
        )

        run_ids = view["run_id"].tolist() if not view.empty else []
        if run_ids:
            selected_run = st.selectbox("Run", run_ids, key="live_run_select")
            selected = view[view["run_id"] == selected_run].iloc[0]
            control = _run_control_state(selected_run)
            frac = 0.0
            if int(selected["total_updates"]) > 0:
                frac = float(selected["update"]) / float(selected["total_updates"])
            st.progress(min(max(frac, 0.0), 1.0), text=f"{int(selected['update'])}/{int(selected['total_updates'])} updates")
            st.write(
                f"State: {selected['state']} | "
                f"Best Val IR: {selected['best_val_ir']} | "
                f"Last Val IR: {selected['last_val_ir']} | "
                f"No-Improve Count: {selected['no_improve_count']}"
            )
            st.caption(
                f"PID: {control['pid'] or 'unknown'} | "
                f"Pause requested: {'yes' if control['pause_flag'] else 'no'} | "
                f"Pause-capable run: {'yes' if control['has_control_dir'] else 'no'}"
            )

            btn_cols = st.columns(3)
            pause_disabled = bool(control['pause_flag']) or str(selected['state']) in {'completed', 'failed'}
            resume_disabled = (not bool(control['pause_flag'])) or str(selected['state']) == 'completed'
            if btn_cols[0].button('Pause Run', key='pause_run_btn', disabled=pause_disabled, use_container_width=True):
                ok, msg = _invoke_control_script('pause_training.ps1', selected_run)
                if ok:
                    st.success(msg or f'Pause requested for {selected_run}')
                    st.rerun()
                st.error(msg or f'Failed to request pause for {selected_run}')
            if btn_cols[1].button('Resume Run', key='resume_run_btn', disabled=resume_disabled, use_container_width=True):
                ok, msg = _invoke_control_script('resume_training.ps1', selected_run)
                if ok:
                    st.success(msg or f'Resume requested for {selected_run}')
                    st.rerun()
                st.error(msg or f'Failed to request resume for {selected_run}')
            if not control['has_control_dir']:
                btn_cols[2].info('This run predates pause/resume support.')

    if auto_refresh:
        st.caption(f"Refreshing every {int(refresh_sec)}s")
        time.sleep(float(refresh_sec))
        st.rerun()


def page_rebalance_drilldown() -> None:
    st.header("Rebalance Drilldown")
    idx = load_runs_index()
    run_ids = sorted(idx["run_id"].tolist()) if not idx.empty else []
    if not run_ids:
        st.info("No runs available.")
        return
    run_id = st.selectbox("Run", run_ids, key="drill_run")
    strategy = st.selectbox("Strategy", ["ppo_policy"], key="drill_strategy")
    detail_dir = RUNS_DIR / run_id / strategy / "rebalance_detail"
    files = sorted(detail_dir.glob("*.parquet")) if detail_dir.exists() else []
    if not files:
        st.warning("No rebalance detail files found.")
        return
    date_strs = [f.stem for f in files]
    selected = st.selectbox("Month", date_strs, index=len(date_strs) - 1)
    df = pd.read_parquet(detail_dir / f"{selected}.parquet")
    if df.empty:
        st.warning("Selected rebalance detail is empty.")
        return

    ranked = df.sort_values("score", ascending=False)
    st.subheader("Ranked Scores and Selection")
    st.dataframe(ranked[["permno", "score", "selected", "w_raw", "w_final", "sector", "clip_reason", "delta_w"]], use_container_width=True)

    clipped = df[df["clip_reason"] != ""]
    st.subheader("Clipping")
    st.dataframe(clipped[["permno", "w_raw", "w_final", "clip_reason", "sector"]], use_container_width=True)

    contrib = df.copy()
    contrib["abs_delta_w"] = contrib["delta_w"].abs()
    contrib = contrib.sort_values("abs_delta_w", ascending=False).head(25)
    st.subheader("Turnover Contributors")
    st.dataframe(contrib[["permno", "delta_w", "abs_delta_w", "sector"]], use_container_width=True)


def page_guardrails() -> None:
    st.header("Guardrails")
    idx = load_runs_index()
    run_ids = sorted(idx["run_id"].tolist()) if not idx.empty else []
    if not run_ids:
        st.info("No runs available.")
        return
    run_id = st.selectbox("Run", run_ids, key="guard_run")
    summary = load_run_summary(run_id)
    guard = summary.get("guardrails", {})
    if not guard:
        st.warning("No guardrail report found in summary_metrics.json.")
        return

    cols = st.columns(4)
    cols[0].metric("Membership PIT", "PASS" if guard.get("membership_point_in_time") else "FAIL")
    cols[1].metric("No Lookahead", "PASS" if guard.get("no_lookahead") else "FAIL")
    cols[2].metric("Leakage Audit", "PASS" if guard.get("leakage_audit_pass", False) else "FAIL")
    cols[3].metric("Constraint Violations", str(guard.get("constraint_violations", 0)))

    st.metric("Overall", "PASS" if guard.get("pass_all") else "FAIL")
    st.write(f"Execution Timing: {'PASS' if guard.get('execution_timing_ok') else 'FAIL'}")
    st.write(f"Leakage Violations: {guard.get('leakage_violations', 0)}")
    st.write(f"Missing Price Events: {guard.get('missing_price_event_count', 0)}")
    st.write(f"Delisting Events: {guard.get('delisting_event_count', 0)}")
    st.json(guard)


def main() -> None:
    st.set_page_config(page_title="S&P 500 RL Dashboard", layout="wide")
    st.title("S&P 500 RL Portfolio Agent + Dashboard (V1)")
    page = st.sidebar.radio(
        "Page",
        ["Experiments Index", "Live Monitor", "Run Detail", "Rebalance Drilldown", "Guardrails"],
        index=0,
    )
    if page == "Experiments Index":
        page_experiments_index()
    elif page == "Live Monitor":
        page_live_monitor()
    elif page == "Run Detail":
        page_run_detail()
    elif page == "Rebalance Drilldown":
        page_rebalance_drilldown()
    else:
        page_guardrails()


if __name__ == "__main__":
    main()


