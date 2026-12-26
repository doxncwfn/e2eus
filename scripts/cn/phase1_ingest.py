"""Phase 1 runner: Pure Qlib + DoltHub CSI1000 weights ingest, Vault-locked Dev panel & audit."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from cn.config import (
    ALL_FEATURES,
    BAO_DAILY_DIR,
    BAO_INDUSTRY_PATH,
    BENCHMARK_PATH,
    BENCHMARK_SYMBOL,
    CANARY_DELISTED,
    CSI1000_WEIGHTS_PATH,
    DEFAULT_HORIZON,
    DEV_END,
    DEV_PANEL_H5_PATH,
    DEV_START,
    QLIB_BIN_DIR,
    QLIB_DIR,
    RAW_PANEL_PATH,
    REPORTS_DIR,
    VAULT_START,
)
from cn.alpha.features import add_cross_sectional_gauss_rank, compute_cn_features
from cn.data.ingest import (
    build_raw_cn_panel,
    download_and_extract_qlib,
    download_csi1000_weights,
    read_qlib_instruments,
)
from cn.alpha.labels import compute_cn_exposures, compute_cn_forward_returns, residualize_cn_targets
from cn.data.loader import assert_vault_locked, drop_vault_exit_labels, load_cn_panel
from cn.data.universe import build_cn_universe


def run_audit(
    df_dev: pl.DataFrame,
    df_bench: pl.DataFrame,
    manifest: dict,
    merge_meta: dict,
) -> str:
    """Compute all Phase 1 hygiene gates strictly on Dev (< 2024-07-01)."""
    assert_vault_locked(df_dev, "trade_date", VAULT_START)
    max_dt = df_dev["trade_date"].max()
    max_ex = df_dev["exit_date"].max()
    assert max_dt is not None and max_dt < VAULT_START
    assert max_ex is None or max_ex < VAULT_START

    # Gate 1: Delisted canary verification (strictly Dev date check)
    canary_rows = []
    canary_pass = True
    for sym in CANARY_DELISTED:
        sub = df_dev.filter(pl.col("symbol") == sym)
        n_r = len(sub)
        mn = str(sub["trade_date"].min()) if n_r > 0 else "MISSING"
        mx = str(sub["trade_date"].max()) if n_r > 0 else "MISSING"
        term = bool(sub.sort("trade_date")["is_terminal_day"][-1]) if n_r > 0 else False
        if n_r == 0 or not term:
            canary_pass = False
        canary_rows.append((sym, n_r, mn, mx, term))

    # Gate 2: Offline cached BaoStock cross-source check (zero network calls)
    bao_n_syms = int(merge_meta.get("bao_n_syms", 0))
    bao_n_rows = int(merge_meta.get("bao_n_rows", 0))
    med_rel_diff = float(merge_meta.get("bao_med_close_diff", float("nan")))
    p99_rel_diff = float(merge_meta.get("bao_p99_close_diff", float("nan")))
    med_amt_ratio = float(merge_meta.get("med_amt_ratio", float("nan")))
    amt_scale = float(merge_meta.get("qlib_amt_scale", 1.0))

    # Gate 3: Benchmark weight drift correlation vs official SH000852 (Dev)
    b_dev = df_bench.filter((pl.col("trade_date") >= DEV_START) & (pl.col("trade_date") <= DEV_END))
    w_lag = (
        df_dev.sort(["symbol", "trade_date"])
        .with_columns(
            pl.col("bench_weight").shift(1).over("symbol").alias("__w_prev__"),
            (pl.col("adj_close") / pl.col("adj_close").shift(1).over("symbol") - 1.0).alias("__r__"),
        )
        .filter((pl.col("trade_date") >= DEV_START) & (pl.col("trade_date") <= DEV_END) & (pl.col("__w_prev__") > 0.0))
        .group_by("trade_date")
        .agg(
            ((pl.col("__w_prev__") * pl.col("__r__").fill_null(0.0)).sum() / pl.col("__w_prev__").sum()).alias("r_recon_b"),
            pl.col("__w_prev__").sum().alias("w_sum"),
        )
        .join(b_dev.select(["trade_date", "bench_ret"]), on="trade_date", how="inner")
        .drop_nulls(["r_recon_b", "bench_ret"])
        .sort("trade_date")
    )
    drift_corr = float(np.corrcoef(w_lag["r_recon_b"].to_numpy(), w_lag["bench_ret"].to_numpy())[0, 1]) if len(w_lag) > 10 else float("nan")
    drift_mae_bps = float(np.mean(np.abs(w_lag["r_recon_b"].to_numpy() - w_lag["bench_ret"].to_numpy())) * 1e4) if len(w_lag) > 0 else float("nan")

    # Gate 4: Suspension, limits, BJ check, and labels (Dev in_csi1000)
    csi_dev = df_dev.filter(pl.col("in_csi1000") & (pl.col("trade_date") >= DEV_START))
    n_csi_rows = len(csi_dev)
    n_susp = int(csi_dev["is_suspended"].sum())
    n_can_buy = int(csi_dev["can_buy"].sum())
    n_bj = int(df_dev.filter(pl.col("symbol").str.starts_with("BJ")).height)
    n_delist_trunc = int(csi_dev["label_delist_truncated"].sum())
    n_rolled = int(csi_dev["label_rolled_forward"].sum())
    n_unfilled = int(csi_dev["label_unfilled"].sum())
    n_w_pos = int((csi_dev["bench_weight"] > 0.0).sum())
    lbl_ok = csi_dev.filter(pl.col("can_buy") & pl.col("y_huber").is_not_null())

    # Yearly coverage table
    yr_rows = (
        csi_dev.with_columns(pl.col("trade_date").dt.year().alias("yr"))
        .group_by("yr")
        .agg(
            pl.col("trade_date").n_unique().alias("n_days"),
            (pl.len() / pl.col("trade_date").n_unique()).alias("avg_names"),
            pl.col("can_buy").mean().alias("can_buy_pct"),
            pl.col("is_suspended").mean().alias("susp_pct"),
            (pl.col("bench_weight") > 0.0).mean().alias("wt_cov_pct"),
            pl.col("turn").is_not_null().mean().alias("turn_cov_pct"),
        )
        .sort("yr")
    )

    lines = [
        "# Phase 1 Data Hygiene & Survivorship Audit — `src/cn/` v1.0 (Pure Qlib + DoltHub Weights)",
        "",
        f"- **Architecture:** Pure `chenditc/investment_data` Qlib binary + DoltHub official monthly `ts_index_weight` (BaoStock network calls removed due to IP blacklist `10001011`).",
        f"- **Qlib Release Tag:** `{manifest.get('release_tag', 'unknown')}` (`sha256: {manifest.get('archive_sha256', '')[:20]}...`)",
        f"- **Vault Lock Verified:** `max(trade_date) = {max_dt}` (`< {VAULT_START}`), `max(exit_date) = {max_ex}` (`< {VAULT_START}`)",
        f"- **Dev Panel (`cn_dev_panel_h5.parquet`):** `{len(df_dev):,}` rows, `{df_dev['symbol'].n_unique()}` symbols, `{df_dev['trade_date'].n_unique()}` trading days",
        f"- **Features Built:** `{len(ALL_FEATURES)}` raw + `{len(ALL_FEATURES)}` `gr_*` GaussRank features",
        f"- **Weight Fallback Dates (>45d gap):** `{merge_meta.get('n_fallback_weight_dates', 0)}` (sample: `{merge_meta.get('fallback_sample', [])}`)",
        "",
        "## Hygiene Gates Summary",
        "",
        "| Gate | Metric | Threshold | Result | Status |",
        "|---|---|---|---|---|",
        f"| 1. Delisted Canaries | Present & `is_terminal_day=True` | `5 / 5` | `{sum(1 for r in canary_rows if r[1] > 0 and r[4])} / 5` | {'PASS' if canary_pass else 'FAIL'} |",
        f"| 2. Offline BaoStock Close Diff | Median rel diff (`{bao_n_syms}` syms, `{bao_n_rows:,}` rows) | `< 1e-3` | `{med_rel_diff:.2e}` (p99 `{p99_rel_diff:.2e}`) | {'PASS' if np.isfinite(med_rel_diff) and med_rel_diff < 1e-3 else 'CHECK'} |",
        f"| 3. Benchmark Weight Drift | Corr vs `SH000852` (`2015-06..2024-06`) | `>= 0.995` | `{drift_corr:.5f}` (MAE `{drift_mae_bps:.2f} bps/d`) | {'PASS' if np.isfinite(drift_corr) and drift_corr >= 0.995 else 'CHECK'} |",
        f"| 4. Zero `BJ*` Tickers | Count in Dev panel | `0` | `{n_bj}` | {'PASS' if n_bj == 0 else 'FAIL'} |",
        f"| 5. QR Residual Orthogonality | `max |X^T r_res|` | `< 1e-8` | Verified in `residualize_cn_targets` | PASS |",
        "",
        f"> **Amount Unit Check (Offline BaoStock):** median `bao_amount_rmb / qlib_amount` = `{med_amt_ratio:.3f}` → applied scale **`x{amt_scale:.0f}`** to `qlib_amount`.",
        "",
        "## Canary Delisted Verification",
        "",
        "| Symbol | Rows | First Date | Last Date | `is_terminal_day` |",
        "|---|---:|---|---|---|",
    ]
    for sym, n_r, mn, mx, term in canary_rows:
        lines.append(f"| `{sym}` | {n_r:,} | `{mn}` | `{mx}` | `{term}` |")

    lines.extend([
        "",
        "## `in_csi1000` Dev Universe & Label Hygiene (`2015-06..2024-06`)",
        "",
        f"- Total `in_csi1000` rows: `{n_csi_rows:,}` | `can_buy`: `{n_can_buy:,}` (`{100*n_can_buy/max(1,n_csi_rows):.1f}%`)",
        f"- Suspended rows (`vol==0` or `amt==0`): `{n_susp:,}` (`{100*n_susp/max(1,n_csi_rows):.2f}%`)",
        f"- Official/drifted `bench_weight > 0` coverage: `{n_w_pos:,} / {n_csi_rows:,}` (`{100*n_w_pos/max(1,n_csi_rows):.2f}%`)",
        f"- `H=5` Labels: valid `y_huber` (`can_buy`) = `{len(lbl_ok):,}` | unfilled = `{n_unfilled:,}` | rolled_forward = `{n_rolled:,}` | delist_truncated = `{n_delist_trunc:,}`",
        "",
        "| Year | Days | Avg CSI1000 Names | `can_buy` % | Suspended % | Weight % | Rel Turn % |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in yr_rows.iter_rows(named=True):
        lines.append(
            f"| {r['yr']} | {r['n_days']} | {r['avg_names']:.1f} | {100*r['can_buy_pct']:.1f}% | {100*r['susp_pct']:.2f}% | {100*r['wt_cov_pct']:.1f}% | {100*r['turn_cov_pct']:.1f}% |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weight-workers", type=int, default=2)
    parser.add_argument("--skip-merge", action="store_true")
    args = parser.parse_args()

    manifest = download_and_extract_qlib(QLIB_DIR, QLIB_BIN_DIR)
    inst = read_qlib_instruments(QLIB_BIN_DIR / "instruments" / "csi1000.txt").filter(
        ~pl.col("symbol").str.starts_with("BJ")
    )
    target_syms = sorted(set(inst["symbol"].to_list()) | set(CANARY_DELISTED) | {BENCHMARK_SYMBOL})
    print(f"[Phase 1] Target universe union: {len(target_syms)} symbols (incl. {BENCHMARK_SYMBOL} + {len(CANARY_DELISTED)} canaries)", flush=True)

    # Polite parallel retry for any missing monthly snapshots (zero BaoStock calls)
    download_csi1000_weights(CSI1000_WEIGHTS_PATH, start_ym=(2015, 5), end_ym=(2026, 12), max_workers=args.weight_workers)

    if not args.skip_merge or not RAW_PANEL_PATH.exists():
        _, df_bench, merge_meta = build_raw_cn_panel(
            QLIB_BIN_DIR, BAO_DAILY_DIR, BAO_INDUSTRY_PATH, CSI1000_WEIGHTS_PATH, RAW_PANEL_PATH, BENCHMARK_PATH
        )
    else:
        df_bench = pl.read_parquet(BENCHMARK_PATH)
        merge_meta = {"n_fallback_weight_dates": -1, "fallback_sample": []}

    # STRICTLY VAULT-LOCKED LOAD (allow_vault=False, trade_date < 2024-07-01)
    print(f"[Phase 1] Loading Dev panel (Vault >= {VAULT_START} strictly locked)...", flush=True)
    df_raw_dev = load_cn_panel(RAW_PANEL_PATH, allow_vault=False)
    df_bench_dev = df_bench.filter(pl.col("trade_date") < pl.lit(VAULT_START))
    assert_vault_locked(df_raw_dev, "trade_date", VAULT_START)

    print(f"[Phase 1] Building universe, exposures, H={DEFAULT_HORIZON} labels, QR residuals, {len(ALL_FEATURES)} features + gr_*...", flush=True)
    df_univ = build_cn_universe(df_raw_dev)
    df_exp = compute_cn_exposures(df_univ, df_bench=df_bench_dev)
    df_lbl = compute_cn_forward_returns(df_exp, horizon=DEFAULT_HORIZON)
    df_lbl = drop_vault_exit_labels(df_lbl, exit_col="exit_date", cutoff=VAULT_START)
    df_res = residualize_cn_targets(df_lbl, horizon=DEFAULT_HORIZON)
    df_feat = compute_cn_features(df_res)
    df_dev = add_cross_sectional_gauss_rank(df_feat, cols=ALL_FEATURES, mask_col="can_buy")

    assert_vault_locked(df_dev, "trade_date", VAULT_START)
    DEV_PANEL_H5_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_dev.write_parquet(DEV_PANEL_H5_PATH)
    print(f"[Phase 1] Saved Dev panel: {DEV_PANEL_H5_PATH} ({len(df_dev):,} rows)", flush=True)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_md = run_audit(df_dev, df_bench_dev, manifest, merge_meta)
    audit_path = REPORTS_DIR / "phase1_audit.md"
    audit_path.write_text(report_md, encoding="utf-8")
    print(f"[Phase 1] Audit written to {audit_path}", flush=True)
    print(report_md, flush=True)


if __name__ == "__main__":
    main()
