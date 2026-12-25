"""Phase 1: Bulk download Binance USD-M Futures (2020-2026) & run strict Dev (<= 2025-06-30) PIT audit."""

from __future__ import annotations

import asyncio
import time
from datetime import date
from pathlib import Path

import polars as pl

from crypto.config import DEV_END, DEV_START, RAW_PANEL_PATH, REPORTS_DIR, START_DATE
from crypto.ingest import run_bulk_ingest
from crypto.labels import compute_crypto_exposures, compute_crypto_forward_returns, residualize_crypto_targets
from crypto.loader import drop_vault_exit_labels, load_um_8h_panel
from crypto.universe import build_crypto_universe, mark_terminal_bars


def main() -> None:
    t0 = time.perf_counter()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if not RAW_PANEL_PATH.exists():
        print("=== Running Binance USD-M Bulk Ingest (2020-01..2026-12) ===", flush=True)
        asyncio.run(
            run_bulk_ingest(
                start_date=START_DATE,
                end_date=date(2026, 12, 23),
                metrics_adv_threshold=15_000_000.0,  # covers top ~150+ coins while keeping S3 pull fast
                max_concurrency=64,
            )
        )
    else:
        print(f"Reusing cached master archive: {RAW_PANEL_PATH}", flush=True)

    # Strict Dev audit (allow_vault=False HARD LOCKS >= 2025-07-01)
    df_raw = load_um_8h_panel(RAW_PANEL_PATH, allow_vault=False)
    df_term = mark_terminal_bars(df_raw)
    df_univ = build_crypto_universe(df_term)
    df_fwd = compute_crypto_forward_returns(df_univ, horizon=3)
    df_exp = compute_crypto_exposures(df_fwd, horizon=3)
    df_res, qr_stats = residualize_crypto_targets(df_exp)
    df_res = drop_vault_exit_labels(df_res)

    assert qr_stats["max_orth_err"] < 1e-8, f"QR orth failed: {qr_stats}"
    assert qr_stats["max_dollar_err"] < 1e-9, f"Dollar err failed: {qr_stats}"

    dev = df_res.filter((pl.col("bar_open_ts") >= DEV_START) & (pl.col("bar_open_ts") <= DEV_END))
    in_u = dev.filter(pl.col("in_universe"))

    has_luna = "LUNAUSDT" in set(df_raw["symbol"].unique().to_list())
    has_ftt = "FTTUSDT" in set(df_raw["symbol"].unique().to_list())
    luna_term = int(df_term.filter((pl.col("symbol") == "LUNAUSDT") & pl.col("is_terminal_bar")).height)
    ftt_term = int(df_term.filter((pl.col("symbol") == "FTTUSDT") & pl.col("is_terminal_bar")).height)
    delist_trunc = int(in_u["label_delist_truncated"].sum())

    bar_breadth = in_u.group_by("bar_open_ts").agg(pl.len().alias("n"))
    var_fund = int(df_raw.filter(pl.col("funding_count") > 1).height)
    oi_cov = float(in_u["oi_usd"].is_not_null().mean() * 100.0) if "oi_usd" in in_u.columns else 0.0
    prem_cov = float(in_u["premium_close"].is_not_null().mean() * 100.0)

    lines = [
        "# Crypto Phase 1 PIT & Survivorship Audit (`<= 2025-06-30`, Vault Locked)",
        "",
        f"- **Vault Guard:** `allow_vault=False` (`max(bar_open_ts) = {df_raw['bar_open_ts'].max()}` `< 2025-07-01`).",
        f"- **Dev Rows (`2020-01..2025-06`):** `{len(df_raw):,}` rows, `{df_raw['symbol'].n_unique()}` unique USDT perps.",
        f"- **Dev Universe (`2021-01..2025-06`, 60/80 hysteresis):** `{len(in_u):,}` rows, mean breadth `{bar_breadth['n'].mean():.1f}` (min `{bar_breadth['n'].min()}`, max `{bar_breadth['n'].max()}`).",
        f"- **Survivorship Check:** `LUNAUSDT` present=`{has_luna}` (terminal={luna_term}), `FTTUSDT` present=`{has_ftt}` (terminal={ftt_term}), delist-truncated universe labels=`{delist_trunc}`.",
        f"- **Variable Funding Bars (`funding_count > 1`):** `{var_fund:,}` bars.",
        f"- **Coverage inside Dev Universe:** `premium_close = {prem_cov:.2f}%`, `oi_usd (metrics) = {oi_cov:.2f}%`.",
        f"- **QR Residualization (`H=3`):** `max_orth_err = {qr_stats['max_orth_err']:.3e}`, `max_dollar_err = {qr_stats['max_dollar_err']:.3e}`.",
        f"- **Short-Squeeze Guard Triggered:** `{float(in_u['block_new_short'].mean()*100):.2f}%` of universe bar-symbols.",
        f"- **Elapsed:** `{time.perf_counter()-t0:.1f}s`.",
    ]
    out_md = REPORTS_DIR / "phase1_audit.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
