"""Generate publication-grade fig8_cn_v2_0a1_pnl_and_realism.{png,svg} (300 DPI) for README & docs."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from cn.config import CACHE_DIR, VAULT_START

OUT_DIR = Path("docs/figures")


def _cum_eq(df: pl.DataFrame) -> tuple[list[date], np.ndarray, np.ndarray]:
    s = df.sort("trade_date")
    dts = s["trade_date"].to_list()
    ex = s["excess_ret"].to_numpy().astype(np.float64)
    eq = np.cumprod(1.0 + ex)
    pk = np.maximum.accumulate(np.concatenate(([1.0], eq)))[1:]
    dd = eq / np.where(pk > 0.0, pk, 1.0) - 1.0
    return dts, (eq - 1.0) * 100.0, dd * 100.0


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "font.size": 9.5,
    })

    # Load daily series
    d_v11_dev = pl.read_parquet(CACHE_DIR / "v1_1_best_daily.parquet")
    d_v11_ctm = pl.read_parquet(CACHE_DIR / "v1_1_vault_daily.parquet")
    d_v11 = pl.concat([
        d_v11_dev.select(["trade_date", "excess_ret"]),
        d_v11_ctm.select(["trade_date", "excess_ret"]),
    ]).sort("trade_date")

    d_v20a = pl.read_parquet(CACHE_DIR / "v2_0a_daily_track1a_k20.parquet").select(["trade_date", "excess_ret"]).sort("trade_date")
    d_v20a1 = pl.read_parquet(CACHE_DIR / "v2_0a1_daily_track2_mh_eq_e5_l16.parquet").select(["trade_date", "excess_ret"]).sort("trade_date")

    dt11, eq11, dd11 = _cum_eq(d_v11)
    dt20, eq20, dd20 = _cum_eq(d_v20a)
    dt21, eq21, dd21 = _cum_eq(d_v20a1)

    # Load Phase 2.5 realism results
    realism = json.loads((CACHE_DIR / "v2_0a1_realism_results.json").read_text(encoding="utf-8"))
    fills = realism["fill_stress"]
    lots = {r["name"]: r for r in realism["indie_lots"]}

    bar_items = [
        ("open 10M\n(ref)", fills[0]["ctm_ir"], "#1f77b4"),
        ("open+5bps\n10M", fills[2]["ctm_ir"], "#2b8cbe"),
        ("VWAP\n10M", fills[1]["ctm_ir"], "#41b6c4"),
        ("3M RMB\nfull", lots["indie_3M_full"]["ctm_ir"], "#2ca02c"),
        ("3M RMB\nK=200", lots["indie_3M_k200"]["ctm_ir"], "#31a354"),
        ("1M RMB\nK=200", lots["indie_1M_k200"]["ctm_ir"], "#74c476"),
        ("500k RMB\nK=200", lots["indie_500k_k200"]["ctm_ir"], "#fd8d3c"),
    ]

    # Yearly excess comparison
    y11 = (
        d_v11.with_columns(pl.col("trade_date").dt.year().alias("yr"))
        .group_by("yr").agg(((1.0 + pl.col("excess_ret")).product() - 1.0).alias("ex"))
        .sort("yr")
    )
    y21 = (
        d_v20a1.with_columns(pl.col("trade_date").dt.year().alias("yr"))
        .group_by("yr").agg(((1.0 + pl.col("excess_ret")).product() - 1.0).alias("ex"))
        .sort("yr")
    )
    yrs = y21["yr"].to_list()
    y11_map = {r[0]: r[1] * 100.0 for r in y11.iter_rows()}
    y21_map = {r[0]: r[1] * 100.0 for r in y21.iter_rows()}

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=300)
    fig.suptitle(
        "China A-Shares CSI 1000 Index-Enhanced: Frozen v2.0a.1 (track2_mh_eq_e5_l16) vs v1.1 (2017–2026)",
        fontsize=13, fontweight="bold", y=0.98,
    )

    # Panel A: Cumulative Excess Return
    ax = axes[0, 0]
    ax.axvspan(VAULT_START, dt21[-1], color="#ffedd5", alpha=0.65, label="Contaminated Dev (2024H2–2026)")
    ax.axvline(VAULT_START, color="#d97706", linestyle="--", linewidth=1.1)
    ax.plot(dt11, eq11, color="#64748b", linewidth=1.4, label="v1.1 (36f, Dev IR +2.46 | CtDev +0.97)")
    ax.plot(dt20, eq20, color="#2563eb", linewidth=1.3, alpha=0.8, label="v2.0a track1a_k20 (+2.55 | +1.12)")
    ax.plot(dt21, eq21, color="#059669", linewidth=2.0, label="v2.0a.1 frozen (51f MH, +3.61 | +1.75)")
    ax.set_title("A. Cumulative Net Excess Return vs SH000852 (%)", fontweight="bold", loc="left")
    ax.set_ylabel("Cum. Excess (%)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.9)

    # Panel B: Active Drawdown
    ax = axes[0, 1]
    ax.axvspan(VAULT_START, dt21[-1], color="#ffedd5", alpha=0.65)
    ax.axvline(VAULT_START, color="#d97706", linestyle="--", linewidth=1.1)
    ax.plot(dt11, dd11, color="#64748b", linewidth=1.2, alpha=0.85, label="v1.1 (CtDev DD -7.97%)")
    ax.plot(dt21, dd21, color="#059669", linewidth=1.6, label="v2.0a.1 (CtDev DD -6.05%, Dev -3.78%)")
    ax.axhline(-5.5, color="#dc2626", linestyle=":", linewidth=1.0, label="Gate 3 (-5.50%)")
    ax.set_title("B. Active Drawdown vs SH000852 (%)", fontweight="bold", loc="left")
    ax.set_ylabel("Drawdown (%)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="lower left", fontsize=8.0, frameon=True, framealpha=0.9)

    # Panel C: Phase 2.5 Fill & Indie 100-Share Lot Realism
    ax = axes[1, 0]
    labels = [x[0] for x in bar_items]
    vals = [x[1] for x in bar_items]
    colors = [x[2] for x in bar_items]
    bars = ax.bar(np.arange(len(labels)), vals, color=colors, width=0.62, edgecolor="#1e293b", linewidth=0.5)
    ax.axhline(1.30, color="#dc2626", linestyle="--", linewidth=1.0, label="Tradable IR threshold (+1.30)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.04, f"+{v:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(0, max(vals) + 0.35)
    ax.set_title("C. Phase 2.5 Realism: Contaminated Dev Net IR", fontweight="bold", loc="left")
    ax.set_ylabel("Net IR (2024H2–2026)")
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.9)

    # Panel D: Per-Year Net Excess Return
    ax = axes[1, 1]
    x = np.arange(len(yrs))
    w = 0.38
    ax.bar(x - w / 2, [y11_map.get(y, 0.0) for y in yrs], width=w, color="#94a3b8", label="v1.1")
    ax.bar(x + w / 2, [y21_map.get(y, 0.0) for y in yrs], width=w, color="#059669", label="v2.0a.1 (frozen)")
    ax.axhline(0.0, color="#334155", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in yrs], fontsize=8.5)
    ax.set_title("D. Per-Year Net Excess Return vs SH000852 (%)", fontweight="bold", loc="left")
    ax.set_ylabel("Annual Excess (%)")
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.9)

    fig.text(
        0.5, 0.008,
        "Note: 2024-07-01..2026-12-21 was unsealed once in v1.1 and is permanently labeled Contaminated Dev for v2.0a+; "
        "true untouched OOS is forward paper trading (2027-01+, paper-ledger branch). opt_c=1.0, 0 Clarabel fails.",
        ha="center", fontsize=8.0, color="#475569", style="italic",
    )
    fig.tight_layout(rect=[0, 0.025, 1, 0.955])

    png_path = OUT_DIR / "fig8_cn_v2_0a1_pnl_and_realism.png"
    svg_path = OUT_DIR / "fig8_cn_v2_0a1_pnl_and_realism.svg"
    fig.savefig(png_path, dpi=300)
    fig.savefig(svg_path)
    plt.close(fig)
    print(f"Saved {png_path} ({png_path.stat().st_size/1e3:.1f} KB) and {svg_path} ({svg_path.stat().st_size/1e3:.1f} KB)")


if __name__ == "__main__":
    main()
