"""Generate fig7_cn_csi1000_pnl_and_vault (300 DPI PNG + SVG) in the repo's institutional style."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
DEV_P = ROOT / "data/cn/cache/v1_1_best_daily.parquet"
VAULT_P = ROOT / "data/cn/cache/v1_1_vault_daily.parquet"
FIG_DIR = ROOT / "docs/figures"

INK = "#111827"
NAVY = "#1E3A5F"
STEEL = "#64748B"
BURGUNDY = "#9B2C2C"
SHADE = "#F3F4F6"
VAULT_START = date(2024, 7, 1)

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": "#E5E7EB",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.85,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.titleweight": "semibold",
    "axes.titlecolor": INK,
    "axes.titlepad": 8,
    "axes.labelsize": 8.6,
    "axes.labelcolor": "#374151",
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "xtick.color": "#4B5563",
    "ytick.color": "#4B5563",
    "legend.fontsize": 8.0,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.18,
})


def main() -> None:
    df_dev = pl.read_parquet(DEV_P).sort("trade_date")
    df_vlt = pl.read_parquet(VAULT_P).sort("trade_date")
    df = pl.concat([df_dev, df_vlt]).sort("trade_date")

    dts = np.array(df["trade_date"].to_list(), dtype=object)
    net_r = df["net_ret"].to_numpy().astype(np.float64)
    bm_r = df["bench_ret"].to_numpy().astype(np.float64)
    ex_r = df["excess_ret"].to_numpy().astype(np.float64)

    eq_port = np.cumprod(1.0 + net_r)
    eq_bm = np.cumprod(1.0 + bm_r)
    eq_ex = np.cumprod(1.0 + ex_r)
    pk_ex = np.maximum.accumulate(np.concatenate(([1.0], eq_ex)))[1:]
    dd_ex = eq_ex / np.where(pk_ex > 0.0, pk_ex, 1.0) - 1.0

    # Split masks for title stats
    is_v = np.array([d >= VAULT_START for d in dts])
    ex_dev = ex_r[~is_v]
    ex_vlt = ex_r[is_v]
    ann_sq = np.sqrt(242.0)
    ir_dev = float(np.mean(ex_dev) / np.std(ex_dev, ddof=1) * ann_sq)
    ir_vlt = float(np.mean(ex_vlt) / np.std(ex_vlt, ddof=1) * ann_sq)
    ann_dev = float(np.mean(ex_dev) * 242.0)
    ann_vlt = float(np.mean(ex_vlt) * 242.0)
    mdd_dev = float(np.min(dd_ex[~is_v]))
    mdd_vlt = float(np.min(dd_ex[is_v]))

    fig = plt.figure(figsize=(11.5, 6.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.22)

    # Panel A: Total Return (Port vs CSI 1000)
    ax1 = fig.add_subplot(gs[0, :])
    ax1.axvspan(VAULT_START, dts[-1], color=SHADE, alpha=0.95, zorder=0, label="Untouched Vault (2024-07..2026-12)")
    ax1.axvline(VAULT_START, color=BURGUNDY, linestyle="--", linewidth=1.0, alpha=0.85, zorder=2)
    ax1.plot(dts, eq_port, color=NAVY, linewidth=1.6, label=f"v1.1 Net Portfolio ({eq_port[-1]:.2f}x)")
    ax1.plot(dts, eq_bm, color=STEEL, linewidth=1.2, alpha=0.9, label=f"SH000852 Benchmark ({eq_bm[-1]:.2f}x)")
    ax1.set_title("A. Cumulative Total Return — China A-Share CSI 1000 v1.1 (10M RMB, 1x PIT Costs)", loc="left")
    ax1.set_ylabel("Wealth Index (1.0 = 2017-01)")
    ax1.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.2fx"))
    ax1.xaxis.set_major_locator(mdates.YearLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.legend(loc="upper left", ncol=3)

    # Panel B: Cumulative Net Excess Return
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.axvspan(VAULT_START, dts[-1], color=SHADE, alpha=0.95, zorder=0)
    ax2.axvline(VAULT_START, color=BURGUNDY, linestyle="--", linewidth=1.0, alpha=0.85)
    ax2.plot(dts[~is_v], eq_ex[~is_v] - 1.0, color=NAVY, linewidth=1.5, label=f"Dev ({100*ann_dev:+.1f}%/yr, IR {ir_dev:+.2f})")
    ax2.plot(dts[is_v], eq_ex[is_v] - 1.0, color=BURGUNDY, linewidth=1.6, label=f"Vault ({100*ann_vlt:+.1f}%/yr, IR {ir_vlt:+.2f})")
    ax2.set_title("B. Cumulative Net Excess Return (v1.1 − SH000852)", loc="left")
    ax2.set_ylabel("Cumulative Excess")
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.legend(loc="upper left")

    # Panel C: Active Drawdown
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.axvspan(VAULT_START, dts[-1], color=SHADE, alpha=0.95, zorder=0)
    ax3.axvline(VAULT_START, color=BURGUNDY, linestyle="--", linewidth=1.0, alpha=0.85)
    ax3.fill_between(dts, dd_ex, 0.0, color=STEEL, alpha=0.22, zorder=1)
    ax3.plot(dts[~is_v], dd_ex[~is_v], color=NAVY, linewidth=1.1, label=f"Dev Max DD ({100*mdd_dev:.2f}%)")
    ax3.plot(dts[is_v], dd_ex[is_v], color=BURGUNDY, linewidth=1.2, label=f"Vault Max DD ({100*mdd_vlt:.2f}%)")
    ax3.set_title("C. Active Drawdown (Excess Equity Curve)", loc="left")
    ax3.set_ylabel("Drawdown")
    ax3.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax3.xaxis.set_major_locator(mdates.YearLocator(2))
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax3.legend(loc="lower left")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_p = FIG_DIR / "fig7_cn_csi1000_pnl_and_vault.png"
    svg_p = FIG_DIR / "fig7_cn_csi1000_pnl_and_vault.svg"
    fig.savefig(png_p)
    fig.savefig(svg_p)
    plt.close(fig)
    print(f"Saved {png_p} and {svg_p} | Total Port={eq_port[-1]:.2f}x, Bench={eq_bm[-1]:.2f}x, Excess={eq_ex[-1]-1.0:+.2%}")


if __name__ == "__main__":
    main()
