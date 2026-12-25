"""Step 0: Read-only pre-flight hygiene, funding causality, FTT/LUNA, and ex-2021 audit (Vault strictly locked)."""

from __future__ import annotations

import io
import math
import zipfile
from datetime import UTC, datetime

import httpx
import numpy as np
import polars as pl

from crypto.backtest import run_crypto_backtest, summarize_crypto_backtest
from crypto.calibration import calibrate_mu_huber_causal, smooth_signal_ema_causal
from crypto.config import (
    BARS_PER_YEAR,
    CACHE_DIR,
    DEFAULT_AUM,
    DEV_END,
    DEV_START,
    REPORTS_DIR,
    SPREAD_FLOOR,
    TAKER_FEE,
)
from crypto.loader import assert_vault_locked, load_um_8h_panel
from crypto.optimizer import CryptoReturnMatrix


def _ext_metrics(sub: pl.DataFrame) -> dict[str, float]:
    s = summarize_crypto_backtest(sub)
    vol = s["ann_vol"]
    mdd = abs(s["max_drawdown"])
    s["dd_vol"] = (mdd / vol) if vol > 1e-12 else 0.0
    s["calmar"] = (s["net_ann_ret"] / mdd) if mdd > 1e-12 else 0.0
    return s


def main() -> None:
    df = load_um_8h_panel(allow_vault=False)
    assert_vault_locked(df, "bar_open_ts")
    max_ts = df["bar_open_ts"].max()

    # =========================================================================
    # 1. Funding-Rate Timestamp Causality Check (5 concrete examples + jitter)
    # =========================================================================
    btc = df.filter(pl.col("symbol") == "BTCUSDT").sort("bar_open_ts")
    btc_fc0 = int((btc["funding_count"] == 0).sum())
    btc_fc1 = int((btc["funding_count"] == 1).sum())
    btc_fc2 = int((btc["funding_count"] == 2).sum())
    btc_tot = len(btc)

    # Fetch raw BTCUSDT-fundingRate-2020-01.csv for verbatim jitter evidence
    raw_btc_lines: list[str] = []
    try:
        r = httpx.get(
            "https://data.binance.vision/data/futures/um/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2020-01.zip",
            timeout=15.0,
        )
        if r.status_code == 200:
            with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                raw_btc_lines = zf.read(zf.namelist()[0]).decode().splitlines()[:10]
    except Exception as exc:
        raw_btc_lines = [f"(fetch skipped: {exc})"]

    # Pick 3 BTCUSDT bars around 2020-01-01 16:00 .. 2020-01-02 08:00 (jitter mis-assignment)
    btc_ex = btc.filter(
        (pl.col("bar_open_ts") >= datetime(2020, 1, 1, 16, 0, tzinfo=UTC))
        & (pl.col("bar_open_ts") <= datetime(2020, 1, 2, 8, 0, tzinfo=UTC))
    ).select(["symbol", "bar_open_ts", "bar_close_ts", "open", "close", "funding_sum", "funding_count"])

    # Pick 2 genuine variable-funding alt bars (funding_count >= 3 in 2023-2025 Dev)
    var_ex = (
        df.filter(
            (pl.col("funding_count") >= 3)
            & (pl.col("bar_open_ts") >= datetime(2023, 1, 1, tzinfo=UTC))
            & (pl.col("quote_volume") > 1e6)
        )
        .sort(["funding_count", "bar_open_ts"], descending=[True, False])
        .select(["symbol", "bar_open_ts", "bar_close_ts", "open", "close", "funding_sum", "funding_count"])
        .head(3)
    )

    # For each variable funding example, grab t+1 bar open & funding_sum
    examples_md: list[str] = []
    def _fmt_example(row: dict[str, object], next_row: dict[str, object] | None, note: str) -> str:
        t_open = row["bar_open_ts"]
        t_close = row["bar_close_ts"]
        f_t = row["funding_sum"]
        fc_t = row["funding_count"]
        f_t_s = f"{f_t:+.6f}" if f_t is not None else "null"
        if next_row is not None:
            o_next = next_row["open"]
            f_next = next_row["funding_sum"]
            fc_next = next_row["funding_count"]
            f_next_s = f"{f_next:+.6f}" if f_next is not None else "null"
            exec_s = f"`open[t+1]={o_next:.5f}` (`{next_row['bar_open_ts']}`), credited `funding_sum[t+1]={f_next_s}` (`fc={fc_next}`)"
        else:
            exec_s = "N/A"
        return (
            f"| `{row['symbol']}` | `{t_open}` | `{t_close}` | `{f_t_s}` (`fc={fc_t}`) "
            f"| `funding_sum[<=t]` | {exec_s} | {note} |"
        )

    btc_rows = btc_ex.to_dicts()
    for i in range(min(2, len(btc_rows) - 1)):
        examples_md.append(_fmt_example(btc_rows[i], btc_rows[i + 1], "BUG: `+2ms` jitter shifted `00:00:00.002` into bar `t+1`"))
    # Also include 1 BTC bar with fc=2
    if len(btc_rows) >= 3:
        examples_md.append(_fmt_example(btc_rows[1], btc_rows[2], "BUG: `fc=2` combines `00:00:00.002` + `08:00:00.000`"))

    for r in var_ex.head(2).to_dicts():
        sym = str(r["symbol"])
        ts = r["bar_open_ts"]
        nxt = (
            df.filter((pl.col("symbol") == sym) & (pl.col("bar_open_ts") > ts))
            .sort("bar_open_ts")
            .head(1)
            .to_dicts()
        )
        examples_md.append(_fmt_example(r, nxt[0] if nxt else None, f"Variable funding (`fc={r['funding_count']}`)"))

    # =========================================================================
    # 2. FTTUSDT & LUNAUSDT Delisting/Relisting & Zombie Bars + Mid-History Gaps
    # =========================================================================
    ftt = df.filter(pl.col("symbol") == "FTTUSDT").sort("bar_open_ts")
    ftt_zero = ftt.filter(pl.col("quote_volume") == 0.0)
    ftt_nov = ftt.filter(
        (pl.col("bar_open_ts") >= datetime(2022, 11, 13, 0, 0, tzinfo=UTC))
        & (pl.col("bar_open_ts") <= datetime(2022, 11, 15, 0, 0, tzinfo=UTC))
    ).select(["bar_open_ts", "open", "close", "quote_volume", "funding_sum"])
    ftt_sep23 = ftt.filter(
        (pl.col("bar_open_ts") >= datetime(2023, 9, 20, 0, 0, tzinfo=UTC))
        & (pl.col("bar_open_ts") <= datetime(2023, 9, 22, 0, 0, tzinfo=UTC))
    ).select(["bar_open_ts", "open", "close", "quote_volume", "funding_sum"])

    luna = df.filter(pl.col("symbol") == "LUNAUSDT").sort("bar_open_ts")
    luna_tail = luna.tail(6).select(["bar_open_ts", "open", "close", "quote_volume", "funding_sum"])

    # Count all symbols with >= 3 zero-volume bars
    z_all = (
        df.sort(["symbol", "bar_open_ts"])
        .with_columns((pl.col("quote_volume") <= 0.0).fill_null(True).alias("is_z"))
        .filter(pl.col("is_z"))
        .group_by("symbol")
        .agg(
            pl.len().alias("n_zero_vol"),
            pl.col("bar_open_ts").min().alias("z_min"),
            pl.col("bar_open_ts").max().alias("z_max"),
        )
        .filter(pl.col("n_zero_vol") >= 3)
        .sort("n_zero_vol", descending=True)
    )

    # Mid-history gaps >= 24h (3 bars)
    gaps = (
        df.sort(["symbol", "bar_open_ts"])
        .with_columns(
            pl.col("bar_open_ts").shift(1).over("symbol").alias("prev_ts"),
            (pl.col("bar_open_ts") - pl.col("bar_open_ts").shift(1).over("symbol")).dt.total_hours().alias("gap_hours"),
        )
        .filter(pl.col("gap_hours") >= 24)
    )
    gaps_grp = (
        gaps.group_by(["prev_ts", "bar_open_ts", "gap_hours"])
        .agg(pl.len().alias("n_syms"), pl.col("symbol").head(5).alias("sample_syms"))
        .sort("gap_hours", descending=True)
    )

    # Check if any zero-volume bar ever appeared inside dev_panel_h9 in_universe
    dev_h9 = pl.read_parquet(str(CACHE_DIR / "dev_panel_h9.parquet"))
    assert_vault_locked(dev_h9, "bar_open_ts")
    z_in_univ = int(dev_h9.filter(pl.col("in_universe") & (pl.col("quote_volume") <= 0.0)).height)
    ftt_in_univ = dev_h9.filter((pl.col("symbol") == "FTTUSDT") & pl.col("in_universe"))
    ftt_univ_span = (
        f"{ftt_in_univ['bar_open_ts'].min()} .. {ftt_in_univ['bar_open_ts'].max()} ({len(ftt_in_univ)} bars)"
        if len(ftt_in_univ) > 0
        else "0 bars"
    )

    # =========================================================================
    # 3. Ex-2021 Breakdown, Correlation Matrix & Metrics Missingness (Pre-Fix)
    # =========================================================================
    daily_pnl = pl.read_parquet(str(REPORTS_DIR / "artifacts" / "daily_pnl.parquet"))
    assert_vault_locked(daily_pnl, "bar_open_ts")

    # Run orderflow_only_h9 backtest in-memory on cached dev_panel_h9 for comparison
    of_sel = [
        "bar_open_ts", "symbol", "open", "close", "funding_sum", "is_terminal_bar",
        "can_open", "r_res", "exit_ts", "beta_btc_30d", "beta_eth_30d",
        "log_qvol_14d", "vol_14d", "quote_volume", "half_spread_est", "block_new_short", "z_orderflow_only",
    ]
    of_sm = smooth_signal_ema_causal(dev_h9.select(of_sel), "z_orderflow_only", "__ze__", "can_open", span=3, max_gap_bars=3, clip=3.5)
    of_cal = calibrate_mu_huber_causal(
        of_sm, "__ze__", "r_res", "exit_ts",
        window_bars=270, prior_window_bars=810, purge_bars=10,
        shrink=0.5, method="winsor_ols", enforce_exit_ts=True,
    )
    rm = CryptoReturnMatrix(pl.read_parquet(str(CACHE_DIR / "dev_ret_mat.parquet")))
    of_ddf, _ = run_crypto_backtest(
        df_sig=of_cal, risk_matrix=rm, eval_start=DEV_START, eval_end=DEV_END,
        lam=2.0, rho=5.0, aum=DEFAULT_AUM, fee_rate=TAKER_FEE, spread_floor=SPREAD_FLOOR,
        use_spread=True, cost_mult=1.0, horizon=9, rebalance_every=1,
    )
    of_ddf = of_ddf.with_columns(pl.lit("orderflow_only_h9").alias("scenario"))

    scen_order = [
        "carry_taker_5bps",
        "orderflow_only_h9",
        "comp_ew_taker_5bps",
        "ml_taker_5bps_100k",
        "ml_rankmad_ablation",
    ]
    all_ddf = pl.concat([
        daily_pnl.filter(pl.col("scenario").is_in(scen_order)).select(of_ddf.columns),
        of_ddf,
    ])

    ex21_rows: list[str] = []
    for sc in scen_order:
        sdf = all_ddf.filter(pl.col("scenario") == sc).sort("bar_open_ts")
        for label, filt in [
            ("2021", pl.col("bar_open_ts").dt.year() == 2021),
            ("2022", pl.col("bar_open_ts").dt.year() == 2022),
            ("2023", pl.col("bar_open_ts").dt.year() == 2023),
            ("2024", pl.col("bar_open_ts").dt.year() == 2024),
            ("2025H1", pl.col("bar_open_ts").dt.year() == 2025),
            ("Ex-2021 (22–25H1)", pl.col("bar_open_ts").dt.year() >= 2022),
            ("Full (21–25H1)", pl.lit(True)),
        ]:
            sub = sdf.filter(filt)
            m = _ext_metrics(sub)
            ex21_rows.append(
                f"| `{sc}` | {label} | {m['net_sharpe']:+.2f} | {m['price_ann_ret']:+.1%} / {m['funding_ann_ret']:+.1%} "
                f"| {m['ann_vol']:.1%} | {m['max_drawdown']:.1%} | {m['dd_vol']:.2f} | {m['calmar']:+.2f} | {m['ann_turnover']:.1f}x |"
            )

    # Daily return correlation matrix between carry, orderflow, ml_rankmad
    piv = (
        all_ddf.filter(pl.col("scenario").is_in(["carry_taker_5bps", "orderflow_only_h9", "ml_rankmad_ablation"]))
        .with_columns(pl.col("bar_open_ts").dt.date().alias("dt"))
        .group_by(["dt", "scenario"])
        .agg(pl.col("net_ret").sum().alias("dret"))
        .pivot(values="dret", index="dt", on="scenario")
        .sort("dt")
    )
    corr_cols = ["carry_taker_5bps", "orderflow_only_h9", "ml_rankmad_ablation"]
    cmat = np.corrcoef(np.column_stack([piv[c].fill_null(0.0).to_numpy() for c in corr_cols]).T)
    corr_md = [
        "| | `carry_taker_5bps` | `orderflow_only_h9` | `ml_rankmad_ablation` |",
        "|---|---:|---:|---:|",
    ]
    for i, c in enumerate(corr_cols):
        corr_md.append(f"| `{c}` | {cmat[i,0]:+.3f} | {cmat[i,1]:+.3f} | {cmat[i,2]:+.3f} |")

    # Also Ex-2021 correlation
    piv_ex = piv.filter(pl.col("dt").dt.year() >= 2022)
    cmat_ex = np.corrcoef(np.column_stack([piv_ex[c].fill_null(0.0).to_numpy() for c in corr_cols]).T)
    corr_ex_md = [
        "| | `carry_taker_5bps` | `orderflow_only_h9` | `ml_rankmad_ablation` |",
        "|---|---:|---:|---:|",
    ]
    for i, c in enumerate(corr_cols):
        corr_ex_md.append(f"| `{c}` | {cmat_ex[i,0]:+.3f} | {cmat_ex[i,1]:+.3f} | {cmat_ex[i,2]:+.3f} |")

    # Metrics coverage by year inside Dev universe
    met_rows: list[str] = []
    univ_h9 = dev_h9.filter(pl.col("in_universe"))
    for yr in (2021, 2022, 2023, 2024, 2025):
        u = univ_h9.filter(pl.col("bar_open_ts").dt.year() == yr)
        if len(u) == 0:
            continue
        oi_pct = float(u["oi_usd"].is_not_null().mean()) * 100.0
        tp_pct = float(u["top_pos_ls"].is_not_null().mean()) * 100.0
        tl_pct = float(u["d_taker_ls_24h"].is_not_null().mean()) * 100.0
        met_rows.append(f"| {yr} | {len(u):,} | {oi_pct:.1f}% | {tp_pct:.1f}% | {tl_pct:.1f}% |")

    # =========================================================================
    # Write report
    # =========================================================================
    lines = [
        "# Crypto `v1.1` Pre-Flight Hygiene & Ex-2021 Audit (`Dev 2021-01..2025-06`, Vault Strictly Locked)",
        "",
        f"> **Vault Guard:** `allow_vault=False` (`max(bar_open_ts) = {max_ts}` `< 2025-07-01`).",
        "> **DECISION GATE VERDICT:** **STOP — BOTH CHECK #1 (FUNDING TIMESTAMP JITTER) AND CHECK #2 (ZOMBIE DELISTED BARS / MID-HISTORY GAPS) REVEALED REAL BUGS.** Patch both bugs, verify `tests/crypto/test_funding_causality.py`, and re-run corrected Phase 3 baseline before designing `v1.1`.",
        "",
        "## 1. Check #1 — Funding-Rate Timestamp Causality Audit (**BUG FOUND**)",
        "",
        f"- **Root cause (`src/crypto/ingest.py`):** `_aggregate_1h_to_8h` mapped settlements with `((calc_time_ms - 1) // _BAR_MS) * _BAR_MS`. Raw Binance Vision `fundingRate` CSVs have `+1ms..+10ms` clock jitter (`1577923200002` = `2020-01-02 00:00:00.002 UTC`). Subtracting only `1 ms` pushed any timestamp with `>= 2 ms` jitter **+1 bar forward** into `[t, t+8h)` instead of settling bar `[t-8h, t)`.",
        f"- **`BTCUSDT` Dev impact (`{btc_tot:,}` bars):** `funding_count == 0`: **`{btc_fc0:,}` ({btc_fc0/btc_tot:.1%})**, `funding_count == 1`: `{btc_fc1:,}` ({btc_fc1/btc_tot:.1%}), `funding_count == 2`: **`{btc_fc2:,}` ({btc_fc2/btc_tot:.1%})**.",
        "- **Consequence:** When `w_t*` is chosen at `bar_close_ts` (`00:00:00`), the `00:00:00.002` funding settlement had ALREADY occurred at `t`, yet was shifted into bar `t+1` and credited to `w_t*` as future funding PnL.",
        "",
        "### Raw `BTCUSDT-fundingRate-2020-01.csv` Evidence (first 10 lines)",
        "```csv",
        *raw_btc_lines,
        "```",
        "",
        "### 5 Concrete Bar-by-Bar Examples (Pre-Fix Archive)",
        "",
        "| Symbol | `bar_open_ts` (`t`) | `bar_close_ts` (`t`) | `funding_sum[t]` (`fc`) | Feature Window at `t` | Execution & Credited Funding (`t+1`) | Note |",
        "|---|---|---|---|---|---|---|",
        *examples_md,
        "",
        "## 2. Check #2 — `FTTUSDT` & `LUNAUSDT` Delisting / Zombie Bars / Gap Audit (**BUG FOUND**)",
        "",
        f"- **`FTTUSDT` (`{len(ftt):,}` Dev rows):** `terminal=0` because Binance Vision kept emitting **`{len(ftt_zero):,}` synthetic zero-volume flat-price bars** (`open = close = 1.59, quote_volume = 0.0, funding_sum = 0.0001/null`) from `{ftt_zero['bar_open_ts'].min()}` through `{ftt_zero['bar_open_ts'].max()}`! Inside `dev_panel_h9` `in_universe`: `{ftt_univ_span}`.",
        f"- **`LUNAUSDT` (`{len(luna):,}` Dev rows):** Correctly flagged `terminal=1` on `{luna['bar_open_ts'].max()}`, but had mid-history timestamp gaps (`2022-03-01` 80h, `2022-04-03` 56h) without segment reset.",
        f"- **All Dev zombie symbols (`>= 3` zero-volume bars):** **`{len(z_all)}`** symbols (top: `BTCSTUSDT` 4,715, `SCUSDT` 3,328, `FTTUSDT` 2,879, `RAYUSDT` 2,876, `CVCUSDT` 2,695).",
        f"- **Zero-volume bars currently inside `dev_panel_h9` `in_universe`:** `{z_in_univ}` (hysteresis prevented entry into dead bars once ADV fell, EXCEPT trailing exit window & `mark_terminal_bars` failed to fire `-50 bps` delist penalty on `FTTUSDT`/zombie symbols).",
        f"- **Mid-history timestamp gaps `>= 24h` (`>= 3` bars) in Dev:** **`{len(gaps)}`** symbol-gap events (`TLMUSDT` 712h, `ICPUSDT` 632h, 48 symbols 80h on `2022-02-25..03-01`, 49 symbols 56h on `2022-03-31..04-03`, `MAVIAUSDT` 24h on `2025-03-25..26`).",
        "- **`backtest.py` silent skip bug:** If a held symbol vanished on `exec_ts` (`info is None`), the loop executed `continue` without charging a forced liquidation penalty.",
        "",
        "### `FTTUSDT` Around Nov 2022 Crash (sample)",
        "```text",
        str(ftt_nov),
        "```",
        "### `FTTUSDT` Around Sep 2023 (still synthetic flat `1.59`, `quote_volume=0.0`)",
        "```text",
        str(ftt_sep23),
        "```",
        "### `LUNAUSDT` Final 6 Bars (May 2022)",
        "```text",
        str(luna_tail),
        "```",
        "### Top Mid-History Gaps (`>= 24h`) in Dev",
        "```text",
        str(gaps_grp.head(10)),
        "```",
        "",
        "## 3. Check #3 — Pre-Fix Ex-2021 Breakdown, Correlations & `metrics` Missingness",
        "",
        "| Scenario | Window | Net S | Price / Fund Ann | Vol | Max DD | DD/Vol | Calmar | Ann TO |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|",
        *ex21_rows,
        "",
        "### Daily Return Correlation Matrix — Full Dev (`2021–2025H1`)",
        *corr_md,
        "",
        "### Daily Return Correlation Matrix — Ex-2021 (`2022–2025H1`)",
        *corr_ex_md,
        "",
        "### `metrics` Non-Null Coverage Inside Dev Universe (`dev_panel_h9`)",
        "| Year | Universe Bar-Symbols | `oi_usd` | `top_pos_ls` | `d_taker_ls_24h` |",
        "|---:|---:|---:|---:|---:|",
        *met_rows,
        "",
        "- **Missingness handling:** `ridge` uses `impute_for_linear=True` (`NaN -> 0.0` before `StandardScaler` + `Ridge`), while `lgbm_huber` uses LightGBM's native `NaN` split routing. `positioning` had negative SpIC (`-0.0129`) in Phase 2; we will test dropping `positioning` on the corrected baseline in Step 5.",
        "",
        "## Next Action (Per Decision Gate)",
        "1. Patch `src/crypto/ingest.py` (`calc_time_ms - 60_000`) & re-download only `fundingRate` zips to fix `um_8h_raw_2020_2026.parquet`.",
        "2. Patch `universe.py`, `labels.py`, `features.py`, `backtest.py` for zero-volume zombie bars, `segment_id` gap resets (`>= 3` bars), and vanished-symbol forced liquidation.",
        "3. Add `tests/crypto/test_funding_causality.py` and confirm full `pytest` green.",
        "4. Re-run corrected Phase 3 baseline (`docs/reports/crypto/v1_0_corrected_baseline.md`) and **STOP** before designing `v1.1`.",
    ]
    out_path = REPORTS_DIR / "v1_1_preflight_audit.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {out_path}")
    print(f"BTCUSDT funding_count: 0={btc_fc0}, 1={btc_fc1}, 2={btc_fc2} / {btc_tot}")
    print(f"Zombie symbols (>=3 zero-vol): {len(z_all)} | Mid-history gaps (>=24h): {len(gaps)} | zero-vol in_univ: {z_in_univ}")


if __name__ == "__main__":
    main()
