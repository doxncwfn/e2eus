"""Generate 6 clean institutional-grade figures (300 DPI PNG + SVG) and figure_manifest.json.

Design language: restrained Journal of Finance / AQR aesthetic — monochrome ink + deep navy +
muted steel + single burgundy accent for negative/Vault regimes; zero callout boxes, zero neon
palettes, frameless legends, generous whitespace.

Read-only on already-saved artifacts:
  - US Equities: max(date) <= 2023-12-31 hard-asserted (2024-2025 US Vault never read).
  - Crypto Perps: Dev (2021-01..2025-06) + One-Shot Vault (2025-07..2026-12).
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
US_ART = ROOT / "docs/reports/us/artifacts"
CR_DIR = ROOT / "docs/reports/crypto"
CR_CACHE = ROOT / "data/crypto/cache"
FIG_DIR = ROOT / "docs/figures"
US_MAX_ALLOWED = date(2023, 12, 31)

# Restrained institutional palette (monochrome + navy + single burgundy accent)
INK = "#111827"
NAVY = "#1E3A5F"
STEEL = "#64748B"
SILVER = "#CBD5E1"
BURGUNDY = "#9B2C2C"
SHADE = "#F3F4F6"
SHADE_WARN = "#FDF2F2"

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
    "axes.titlepad": 10,
    "axes.labelsize": 8.8,
    "axes.labelcolor": "#374151",
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "xtick.color": "#4B5563",
    "ytick.color": "#4B5563",
    "legend.fontsize": 8.0,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.18,
})

MANIFEST: list[dict[str, Any]] = []


def _read_us_parquet(path: Path) -> pl.DataFrame:
    df = pl.read_parquet(str(path))
    if "date" in df.columns:
        mx = df["date"].max()
        mx_d = mx.date() if isinstance(mx, datetime) else mx
        assert mx_d <= US_MAX_ALLOWED, f"US VAULT VIOLATION in {path}: max(date)={mx_d} > {US_MAX_ALLOWED}"
    return df


def _save_fig(fig: plt.Figure, stem: str, inputs: list[str], bounds: str, rows: int) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_p = FIG_DIR / f"{stem}.png"
    svg_p = FIG_DIR / f"{stem}.svg"
    fig.savefig(str(png_p), dpi=300)
    fig.savefig(str(svg_p))
    plt.close(fig)
    MANIFEST.append({
        "figure": stem,
        "png": str(png_p.relative_to(ROOT)),
        "svg": str(svg_p.relative_to(ROOT)),
        "inputs": inputs,
        "date_bounds": bounds,
        "row_count": rows,
    })
    print(f"  Saved {png_p.name}", flush=True)


def _ann_sharpe(rets: np.ndarray, periods_per_year: float) -> float:
    sd = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
    return float(np.mean(rets) / sd * np.sqrt(periods_per_year)) if sd > 1e-12 else 0.0


def _pct_fmt(ax: plt.Axes, axis: str = "y", decimals: int = 0) -> None:
    fmt = mtick.PercentFormatter(decimals=decimals)
    if axis == "y":
        ax.yaxis.set_major_formatter(fmt)
    else:
        ax.xaxis.set_major_formatter(fmt)


# =============================================================================
# Figure 1: US Equities (H=5) — Dev OOS (2005-2017) vs. Locked Test (2018-2023)
# =============================================================================
def make_fig1() -> None:
    p2_path = US_ART / "phase2_freeze/daily_pnl.parquet"
    p3_path = US_ART / "phase3_tcn/daily_pnl.parquet"
    p4_path = US_ART / "phase4_locked_test/daily_pnl.parquet"
    p4_yr_path = US_ART / "phase4_locked_test/yearly_summary.csv"

    df2 = _read_us_parquet(p2_path)
    df3 = _read_us_parquet(p3_path)
    df4 = _read_us_parquet(p4_path)
    yr4 = pl.read_csv(str(p4_yr_path))

    fig = plt.figure(figsize=(12.4, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.2, 1.0], hspace=0.16, wspace=0.26)

    # Panel A: 2005-2017 Dev OOS
    ax_a1 = fig.add_subplot(gs[0, 0])
    ax_a2 = fig.add_subplot(gs[1, 0], sharex=ax_a1)

    for df_src, sc, lbl, col, ls, lw in [
        (df2, "lgbm_all_is_htb", "LGBM Base (is_htb, 10.6x)", INK, "-", 1.6),
        (df2, "lgbm_all_to_ctrl_is_htb", "LGBM TO-Ctrl (is_htb, 8.3x)", NAVY, "-", 1.4),
        (df2, "lgbm_all_to_ctrl_htb_si", "LGBM TO-Ctrl (htb_si, 5.7x)", STEEL, "--", 1.2),
        (df3, "tcn_solo_is_htb", "TCN Solo (killed, ΔIC t=-3.56)", BURGUNDY, ":", 1.2),
    ]:
        s = df_src.filter(pl.col("scenario") == sc).sort("date")
        dt = s["date"].to_list()
        eq = (s["cum_net"].to_numpy() - 1.0) * 100.0
        dd = s["drawdown"].to_numpy() * 100.0
        sr = _ann_sharpe(s["net_ret"].to_numpy(), 252.0)
        ax_a1.plot(dt, eq, label=f"{lbl}  (S={sr:+.2f})", color=col, linestyle=ls, linewidth=lw)
        if sc in ("lgbm_all_to_ctrl_is_htb", "tcn_solo_is_htb"):
            ax_a2.plot(dt, dd, color=col, linestyle=ls, linewidth=1.0)
            if sc == "lgbm_all_to_ctrl_is_htb":
                ax_a2.fill_between(dt, dd, 0, color=NAVY, alpha=0.08)

    ax_a1.set_title("A. US Equities (H=5) Dev OOS (2005–2017)", loc="left")
    ax_a1.set_ylabel("Cumulative Net Return")
    _pct_fmt(ax_a1)
    ax_a1.legend(loc="upper left")
    plt.setp(ax_a1.get_xticklabels(), visible=False)

    ax_a2.set_ylabel("Drawdown")
    _pct_fmt(ax_a2)
    ax_a2.set_ylim(-14, 1)
    ax_a2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax_a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # Panel B: 2018-2023 Locked Test
    ax_b1 = fig.add_subplot(gs[0, 1])
    ax_b2 = fig.add_subplot(gs[1, 1])

    for sc, lbl, col, ls, lw in [
        ("lgbm_mlocked_is_htb", "Frozen M_locked=3.0x (is_htb)", INK, "-", 1.5),
        ("lgbm_mlocked_htb_si", "Frozen M_locked=3.0x (htb_si)", BURGUNDY, "-", 1.4),
        ("rev_mom", "Rev+Mom Baseline", STEEL, "--", 1.1),
    ]:
        s = df4.filter(pl.col("scenario") == sc).sort("date")
        dt = s["date"].to_list()
        eq = (s["cum_net"].to_numpy() - 1.0) * 100.0
        sr = _ann_sharpe(s["net_ret"].to_numpy(), 252.0)
        ax_b1.plot(dt, eq, label=f"{lbl}  (S={sr:+.2f})", color=col, linestyle=ls, linewidth=lw)
    ax_b1.axhline(0.0, color=SILVER, linewidth=0.8)
    ax_b1.set_title("B. Phase 4 Locked Test (2018–2023) — FAIL", loc="left")
    ax_b1.set_ylabel("Cumulative Net Return")
    _pct_fmt(ax_b1)
    ax_b1.legend(loc="lower left")
    ax_b1.xaxis.set_major_locator(mdates.YearLocator(1))
    ax_b1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    yr_ic = yr4.filter(pl.col("scenario") == "lgbm_mlocked_is_htb").sort("year")
    yrs = yr_ic["year"].to_numpy()
    ics = yr_ic["rank_ic"].to_numpy() * 100.0
    ax_b2.bar(yrs, ics, width=0.52, color=NAVY, alpha=0.82)
    ax_b2.set_ylabel("Rank IC (6/6 pos)")
    _pct_fmt(ax_b2, decimals=1)
    ax_b2.set_ylim(0, max(ics) * 1.25)
    ax_b2.set_xticks(yrs)

    _save_fig(
        fig, "fig1_us_h5_dev_tcn_and_locked_test",
        [str(p2_path.relative_to(ROOT)), str(p3_path.relative_to(ROOT)), str(p4_path.relative_to(ROOT)), str(p4_yr_path.relative_to(ROOT))],
        "2005-01-04..2023-12-29",
        len(df2) + len(df3) + len(df4),
    )


# =============================================================================
# Figure 2: US Equities (H=20) — OLS Freeze Fix, Tail Concentration & Equity
# =============================================================================
def make_fig2() -> None:
    cal_path = US_ART / "v4_h20/calibration_diagnostics.csv"
    tc_path = US_ART / "v4_1_fix/translation_comparison.json"
    v41_path = US_ART / "v4_1_fix/daily_pnl.parquet"
    v40_path = US_ART / "v4_h20/daily_pnl.parquet"

    df_cal = pl.read_csv(str(cal_path))
    tc = json.loads(tc_path.read_text(encoding="utf-8"))
    df41 = _read_us_parquet(v41_path)
    df40 = _read_us_parquet(v40_path)

    fig = plt.figure(figsize=(12.6, 6.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.3], hspace=0.36, wspace=0.25)

    # Panel A: % days cal_beta == 0
    ax_a = fig.add_subplot(gs[0, 0])
    yrs_s = ["2018", "2019", "2020", "2021", "2022", "2023"]
    c_map = {r["period"]: (r["ols_zero_pct"], r["robust_zero_pct"]) for r in df_cal.filter(pl.col("period").is_in(yrs_s)).to_dicts()}
    x = np.arange(len(yrs_s))
    w = 0.34
    ax_a.bar(x - w / 2, [c_map[y][0] for y in yrs_s], w, label="Legacy OLS (36.8% avg)", color=BURGUNDY, alpha=0.85)
    ax_a.bar(x + w / 2, [c_map[y][1] for y in yrs_s], w, label="Rank-IC × MAD (2.0% avg)", color=NAVY, alpha=0.88)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(yrs_s)
    ax_a.set_ylim(0, 105)
    _pct_fmt(ax_a)
    ax_a.set_ylabel("Days with cal_beta = 0")
    ax_a.set_title("A. OLS Outlier Freeze vs. Robust Calibration", loc="left")
    ax_a.legend(loc="upper right")

    # Panel B: 2019 & 2023 Top-10 Detractors
    ax_b = fig.add_subplot(gs[0, 1])
    def _det(key: str, yr: str) -> float:
        d = tc[key]["detractors"][yr]
        return abs(float(d["top10_sum_bps"]) if "top10_sum_bps" in d else float(sum(i["gross_bps"] for i in d["top10"])))
    xb = np.arange(2)
    wb = 0.24
    ax_b.bar(xb - wb, [_det("v4_0_ref", "2019"), _det("v4_0_ref", "2023")], wb, label="v4.0 (w_max=2.0%)", color=BURGUNDY, alpha=0.85)
    ax_b.bar(xb, [_det("v4_1_cap_lam", "2019"), _det("v4_1_cap_lam", "2023")], wb, label="v4.1 Cap+Lam (0.5%)", color=STEEL, alpha=0.85)
    ax_b.bar(xb + wb, [_det("v4_1_full", "2019"), _det("v4_1_full", "2023")], wb, label="v4.1 Full (+5d EMA)", color=NAVY, alpha=0.90)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(["2019 Top-10 Detractors", "2023 Top-10 Detractors"])
    ax_b.set_ylim(0, 1750)
    ax_b.set_ylabel("Gross Loss Magnitude (bps)")
    ax_b.set_title("B. Single-Name Tail Loss Cut by 64–70%", loc="left")
    ax_b.legend(loc="upper right")

    # Panel C: Full 2005-2023 Equity
    ax_c = fig.add_subplot(gs[1, :])
    ax_c.axvspan(date(2018, 1, 1), date(2023, 12, 31), color=SHADE, zorder=0)
    ax_c.axvline(date(2018, 1, 1), color=STEEL, linestyle="--", linewidth=0.9)

    for df_src, sc, lbl, col, ls, lw in [
        (df41, "v4_1_full", "v4.1 Full (w_max=0.5%, 5d EMA)", INK, "-", 1.6),
        (df41, "v4_1_cap_lam", "v4.1 Cap+Lam", NAVY, "--", 1.2),
        (df41, "v4_0_ref", "v4.0 Ref (w_max=2.0%)", BURGUNDY, "-", 1.1),
        (df40, "ridge_h20_primary", "Ridge H=20", SILVER, "-", 1.2),
    ]:
        s = df_src.filter(pl.col("scenario") == sc).sort("date")
        dt = s["date"].to_list()
        eq = (s["cum_net"].to_numpy() - 1.0) * 100.0
        sr_f = _ann_sharpe(s["net_ret"].to_numpy(), 252.0)
        sr_c = _ann_sharpe(s.filter(pl.col("date") >= date(2018, 1, 1))["net_ret"].to_numpy(), 252.0)
        ax_c.plot(dt, eq, label=f"{lbl}  (Full S={sr_f:+.2f} | 18–23 S={sr_c:+.2f})", color=col, linestyle=ls, linewidth=lw)

    ax_c.set_title("C. US Equities (H=20) Cumulative Net Return (2005–2023)  |  Shaded: Contaminated Dev (US 2024–2025 Vault Sealed)", loc="left")
    ax_c.set_ylabel("Cumulative Net Return")
    _pct_fmt(ax_c)
    ax_c.legend(loc="upper left")
    ax_c.xaxis.set_major_locator(mdates.YearLocator(2))
    ax_c.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    _save_fig(
        fig, "fig2_us_v4_calibration_and_tail_fix",
        [str(cal_path.relative_to(ROOT)), str(tc_path.relative_to(ROOT)), str(v41_path.relative_to(ROOT)), str(v40_path.relative_to(ROOT))],
        "2005-01-03..2023-12-29",
        len(df41) + len(df40),
    )


# =============================================================================
# Figure 3: Crypto Hygiene Audit (+2ms Jitter & 62 Zombies) & Ex-2021 Reality
# =============================================================================
def make_fig3() -> None:
    p3_old_p = CR_CACHE / "phase3_summary.json"
    p3_new_p = CR_CACHE / "v1_0_corrected_summary.json"
    v11_p = CR_CACHE / "v1_1_summary.json"
    v13_p = CR_CACHE / "v1_3_summary.json"

    p3_old = json.loads(p3_old_p.read_text(encoding="utf-8"))["summaries"]
    p3_new = json.loads(p3_new_p.read_text(encoding="utf-8"))
    v11 = json.loads(v11_p.read_text(encoding="utf-8"))
    v13 = json.loads(v13_p.read_text(encoding="utf-8"))

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.4, 4.6))
    fig.subplots_adjust(wspace=0.26)

    # Panel A: Pre-Fix vs Post-Fix
    keys_a = ["carry_taker_5bps", "comp_ew_taker_5bps", "ml_taker_5bps_100k", "ml_rankmad_ablation", "ml_2x_10bps_100k", "ml_maker_2bps_100k"]
    lbls_a = ["Carry", "Comp EW", "Ridge\nOLS", "Ridge\nRankMAD", "Ridge\n2x 10bps", "Ridge\nMaker"]
    pre_v = [p3_old[k]["net_sharpe"] for k in keys_a]
    post_v = [p3_new["summaries"][k]["net_sharpe"] for k in keys_a]
    xa = np.arange(len(keys_a))
    w = 0.34
    ax_a.bar(xa - w / 2, pre_v, w, label="Pre-fix (+2 ms jitter, 62 zombies)", color=SILVER)
    ax_a.bar(xa + w / 2, post_v, w, label="Post-fix (clean archive)", color=NAVY, alpha=0.90)
    for i, (pv, qv) in enumerate(zip(pre_v, post_v)):
        ax_a.text(xa[i], max(pv, qv) + 0.05, f"{qv - pv:+.2f}", ha="center", va="bottom", fontsize=7.6, color=BURGUNDY)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(lbls_a)
    ax_a.set_ylim(0, 2.15)
    ax_a.set_ylabel("Dev Net Sharpe (2021–2025H1)")
    ax_a.set_title("A. Sharpe Inflation Removed by Hygiene Audit", loc="left")
    ax_a.legend(loc="upper left")

    # Panel B: Full vs Ex-2021
    items_b = [
        ("Carry", p3_new["summaries"]["carry_taker_5bps"]["net_sharpe"], p3_new["ex21"]["carry_taker_5bps"]["net_sharpe"]),
        ("Ridge\nOLS", p3_new["summaries"]["ml_taker_5bps_100k"]["net_sharpe"], p3_new["ex21"]["ml_taker_5bps_100k"]["net_sharpe"]),
        ("Ridge\nTight", v11["summaries"]["ridge_h9_tight_5bps"]["net_sharpe"], v11["ex21"]["ridge_h9_tight_5bps"]["net_sharpe"]),
        ("Orderflow", p3_new["summaries"]["orderflow_taker_5bps"]["net_sharpe"], p3_new["ex21"]["orderflow_taker_5bps"]["net_sharpe"]),
        ("LGBM H3\n(v1.1)", v11["summaries"]["lgbm_h3_8h_5bps"]["net_sharpe"], v11["ex21"]["lgbm_h3_8h_5bps"]["net_sharpe"]),
        ("LGBM H3\n(v1.3)", v13["full"]["v1_3_lgbm_h3_wstd_5bps"]["net_sharpe"], v13["ex21"]["v1_3_lgbm_h3_wstd_5bps"]["net_sharpe"]),
    ]
    xb = np.arange(len(items_b))
    full_b = [x[1] for x in items_b]
    ex21_b = [x[2] for x in items_b]
    ax_b.bar(xb - w / 2, full_b, w, label="Full Dev (2021–2025H1)", color=SILVER)
    ax_b.bar(xb + w / 2, ex21_b, w, label="Ex-2021 (2022–2025H1)", color=[BURGUNDY if v < 0.5 else NAVY for v in ex21_b], alpha=0.90)
    ax_b.axhline(0.0, color=STEEL, linewidth=0.7)
    ax_b.axhline(1.0, color=STEEL, linewidth=0.7, linestyle="--")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([x[0] for x in items_b])
    ax_b.set_ylim(-0.85, 1.75)
    ax_b.set_ylabel("VIP0 Taker 5 bps Net Sharpe")
    ax_b.set_title("B. Ex-2021 Reality Check (Clean Archive)", loc="left")
    ax_b.legend(loc="upper left")

    _save_fig(
        fig, "fig3_crypto_hygiene_audit_and_ex2021",
        [str(p.relative_to(ROOT)) for p in (p3_old_p, p3_new_p, v11_p, v13_p)],
        "2021-01-01..2025-06-30",
        4925,
    )


# =============================================================================
# Figure 4: Crypto Translation Waterfall & v1.1 -> v1.3 Progression
# =============================================================================
def make_fig4() -> None:
    v11 = json.loads((CR_CACHE / "v1_1_summary.json").read_text(encoding="utf-8"))
    v12 = json.loads((CR_CACHE / "v1_2_summary.json").read_text(encoding="utf-8"))
    v13 = json.loads((CR_CACHE / "v1_3_summary.json").read_text(encoding="utf-8"))
    wf_md = (CR_DIR / "v1_1_lgbm_translation_audit.md").read_text(encoding="utf-8")
    wf_rows: list[tuple[str, float, float]] = []
    for line in wf_md.splitlines():
        if line.startswith("| Step ") and ":" in line:
            parts = [p.strip() for p in line.split("|")[1:-1]]
            name = parts[0]
            if name.startswith("Step A2") or name.startswith("Step E2"):
                continue
            short = {
                "Step A": "A. Q5–Q1\nEW",
                "Step B": "B. Cont z\nNeut",
                "Step C": "C. Vol-Scaled\nz/σ",
                "Step D": "D. Clarabel\nc=0",
                "Step E1": "E. Clarabel\n5 bps",
            }[name.split(":")[0]]
            wf_rows.append((short, float(parts[1]), float(parts[2])))

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.4, 4.6))
    fig.subplots_adjust(wspace=0.26)

    xa = np.arange(len(wf_rows))
    w = 0.34
    gs_v = [r[1] for r in wf_rows]
    ns_v = [r[2] for r in wf_rows]
    ax_a.bar(xa - w / 2, gs_v, w, label="Gross Sharpe", color=NAVY, alpha=0.88)
    ax_a.bar(xa + w / 2, ns_v, w, label="Net Sharpe (5 bps + sp)", color=[BURGUNDY if v < 0 else STEEL for v in ns_v], alpha=0.88)
    ax_a.axhline(0.0, color=STEEL, linewidth=0.7)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([r[0] for r in wf_rows])
    ax_a.set_ylim(-1.5, 4.7)
    ax_a.set_ylabel("Ex-2021 Annualized Sharpe")
    ax_a.set_title("A. Ex-2021 Translation Waterfall (LGBM H3)", loc="left")
    ax_a.legend(loc="upper right")

    stages = ["v1.1\n(MAD, opt_c=1.0)", "v1.2\n(MAD, opt_c=0.5)", "v1.3\n(WStd, opt_c=1.0)"]
    full_s = [v11["summaries"]["lgbm_h3_8h_5bps"]["net_sharpe"], v12["full"]["v1_2_optc_050"]["net_sharpe"], v13["full"]["v1_3_lgbm_h3_wstd_5bps"]["net_sharpe"]]
    ex21_s = [v11["ex21"]["lgbm_h3_8h_5bps"]["net_sharpe"], v12["ex21"]["v1_2_optc_050"]["net_sharpe"], v13["ex21"]["v1_3_lgbm_h3_wstd_5bps"]["net_sharpe"]]
    s2x_s = [v11["summaries"]["lgbm_h3_2x_10bps"]["net_sharpe"], v12["full"]["v1_2_winner_2x_10bps"]["net_sharpe"], v13["full"]["v1_3_winner_2x_10bps"]["net_sharpe"]]

    xb = np.arange(len(stages))
    wb = 0.24
    ax_b.bar(xb - wb, full_s, wb, label="Full Net S (5 bps)", color=INK, alpha=0.90)
    ax_b.bar(xb, ex21_s, wb, label="Ex-2021 Net S (5 bps)", color=NAVY, alpha=0.88)
    ax_b.bar(xb + wb, s2x_s, wb, label="2x Stress (10 bps)", color=SILVER)
    ax_b.axhline(1.50, color=STEEL, linestyle=":", linewidth=0.8)
    ax_b.axhline(0.75, color=STEEL, linestyle="--", linewidth=0.8)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(stages)
    ax_b.set_ylim(0, 1.85)
    ax_b.set_ylabel("Annualized Net Sharpe")
    ax_b.set_title("B. Dev Engine Progression (v1.1 → v1.3)", loc="left")
    ax_b.legend(loc="upper left")

    _save_fig(
        fig, "fig4_crypto_translation_waterfall_and_evolution",
        ["docs/reports/crypto/v1_1_lgbm_translation_audit.md", "data/crypto/cache/v1_1_summary.json", "data/crypto/cache/v1_2_summary.json", "data/crypto/cache/v1_3_summary.json"],
        "2021-01-01..2025-06-30",
        4925,
    )


# =============================================================================
# Figure 5: Crypto One-Shot Untouched Vault (2025-07..2026-12) — HARD KILL
# =============================================================================
def make_fig5() -> None:
    dev_p = CR_DIR / "artifacts_v1_3/daily_pnl.parquet"
    vlt_p = CR_DIR / "artifacts_vault_oneshot/daily_pnl.parquet"
    qtr_p = CR_DIR / "artifacts_vault_oneshot/quarterly_summary.csv"
    vsum_p = CR_CACHE / "v1_3_vault_summary.json"

    df_dev = pl.read_parquet(str(dev_p)).filter(pl.col("scenario") == "v1_3_lgbm_h3_wstd_5bps").sort("bar_open_ts")
    df_vlt = pl.read_parquet(str(vlt_p))
    df_qtr = pl.read_csv(str(qtr_p)).filter(pl.col("scenario") == "vault_primary_5bps_100k").sort("quarter")
    vsum = json.loads(vsum_p.read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(12.6, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1.0], hspace=0.36, wspace=0.28)

    # Panel A: Chained Dev -> Vault Equity
    ax_a = fig.add_subplot(gs[0, :])
    v_start = datetime(2025, 7, 1, 0, 0, tzinfo=UTC)
    v_end = df_vlt["bar_open_ts"].max()
    ax_a.axvspan(v_start, v_end, color=SHADE_WARN, zorder=0)
    ax_a.axvline(v_start, color=BURGUNDY, linestyle="--", linewidth=1.0)

    dev_eq = np.cumprod(1.0 + df_dev["net_ret"].to_numpy())
    ax_a.plot(df_dev["bar_open_ts"].to_list(), (dev_eq - 1.0) * 100.0, color=INK, linewidth=1.5, label="Dev v1.3 Primary (S=+1.45 | Ex-21 S=+1.32)")

    anchor = float(dev_eq[-1])
    for sc, lbl, col, ls, lw in [
        ("vault_primary_5bps_100k", "Vault Primary 5 bps (S=-1.95, DD=-58.9%)", BURGUNDY, "-", 1.7),
        ("vault_diag_fc0_100k", "Vault Diag fc_mult=0 (S=-1.56)", STEEL, "--", 1.2),
        ("vault_maker_2bps_100k", "Vault Maker 2 bps Upper Bound (S=-0.89)", SILVER, "-", 1.3),
    ]:
        s = df_vlt.filter(pl.col("scenario") == sc).sort("bar_open_ts")
        eq = anchor * np.cumprod(1.0 + s["net_ret"].to_numpy())
        ax_a.plot(s["bar_open_ts"].to_list(), (eq - 1.0) * 100.0, color=col, linestyle=ls, linewidth=lw, label=lbl)

    ax_a.set_title("A. Chained Equity: Dev (2021–2025H1) → One-Shot Vault (2025-07..2026-12) — HARD KILL", loc="left")
    ax_a.set_ylabel("Cumulative Net Return")
    _pct_fmt(ax_a)
    ax_a.legend(loc="upper left")
    ax_a.xaxis.set_major_locator(mdates.YearLocator(1))
    ax_a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # Panel B: Quarterly Price vs Funding PnL
    ax_b = fig.add_subplot(gs[1, 0])
    qtrs = df_qtr["quarter"].to_list()
    xb = np.arange(len(qtrs))
    w = 0.34
    ax_b.bar(xb - w / 2, df_qtr["price_ann_ret"].to_numpy() * 100.0, w, label="Price PnL", color=BURGUNDY, alpha=0.88)
    ax_b.bar(xb + w / 2, df_qtr["funding_ann_ret"].to_numpy() * 100.0, w, label="Funding PnL", color=NAVY, alpha=0.85)
    ax_b.axhline(0.0, color=STEEL, linewidth=0.7)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(qtrs)
    _pct_fmt(ax_b)
    ax_b.set_ylabel("Annualized Gross Return")
    ax_b.set_title("B. Vault Quarterly Decomposition: Carry vs. Squeezes", loc="left")
    ax_b.legend(loc="lower left")

    # Panel C: Top-10 Detractors
    ax_c = fig.add_subplot(gs[1, 1])
    dets = vsum["detractors"][::-1]
    syms = [d["symbol"].replace("USDT", "") for d in dets]
    yc = np.arange(len(syms))
    ax_c.barh(yc, [d["price"] * 100.0 for d in dets], height=0.58, color=BURGUNDY, alpha=0.88, label="Price")
    ax_c.barh(yc, [d["funding"] * 100.0 for d in dets], height=0.58, color=NAVY, alpha=0.85, label="Funding")
    ax_c.axvline(0.0, color=STEEL, linewidth=0.7)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(syms)
    _pct_fmt(ax_c, axis="x")
    ax_c.set_xlim(-17.5, 5.5)
    ax_c.set_xlabel("Vault Gross Contribution")
    ax_c.set_title("C. Top-10 Single-Symbol Vault Detractors", loc="left")
    ax_c.legend(loc="lower right")

    _save_fig(
        fig, "fig5_crypto_vault_hard_kill",
        [str(dev_p.relative_to(ROOT)), str(vlt_p.relative_to(ROOT)), str(qtr_p.relative_to(ROOT)), str(vsum_p.relative_to(ROOT))],
        "2021-01-01..2026-12-23",
        len(df_dev) + len(df_vlt),
    )


# =============================================================================
# Figure 6: Cross-Market Synthesis (Public Data Alpha Ceiling)
# =============================================================================
def make_fig6() -> None:
    p2_us = _read_us_parquet(US_ART / "phase2_freeze/daily_pnl.parquet")
    p4_us = _read_us_parquet(US_ART / "phase4_locked_test/daily_pnl.parquet")
    v41_us = _read_us_parquet(US_ART / "v4_1_fix/daily_pnl.parquet")
    v13_cr = json.loads((CR_CACHE / "v1_3_summary.json").read_text(encoding="utf-8"))
    vlt_cr = json.loads((CR_CACHE / "v1_3_vault_summary.json").read_text(encoding="utf-8"))
    ff5_p2 = json.loads((US_ART / "phase2_freeze/ff5_regression.json").read_text(encoding="utf-8"))
    ff5_p4 = json.loads((US_ART / "phase4_locked_test/ff5_regression.json").read_text(encoding="utf-8"))
    ff5_41 = json.loads((US_ART / "v4_1_fix/ff5_regression.json").read_text(encoding="utf-8"))

    s_us_p2 = p2_us.filter(pl.col("scenario") == "lgbm_all_to_ctrl_htb_si")
    s_us_p4 = p4_us.filter(pl.col("scenario") == "lgbm_mlocked_htb_si")
    s_us_41_dev = v41_us.filter((pl.col("scenario") == "v4_1_full") & (pl.col("date") <= date(2017, 12, 31)))
    s_us_41_18 = v41_us.filter((pl.col("scenario") == "v4_1_full") & (pl.col("date") >= date(2018, 1, 1)))
    s_us_41_2x = v41_us.filter((pl.col("scenario") == "v4_1_full_2x") & (pl.col("date") >= date(2018, 1, 1)))

    regimes = [
        ("US H=5\nDev 05–17", _ann_sharpe(s_us_p2["gross_ret"].to_numpy(), 252), _ann_sharpe(s_us_p2["net_ret"].to_numpy(), 252), np.nan),
        ("US H=5\nTest 18–23", _ann_sharpe(s_us_p4["gross_ret"].to_numpy(), 252), _ann_sharpe(s_us_p4["net_ret"].to_numpy(), 252), np.nan),
        ("US v4.1\nDev 05–17", _ann_sharpe(s_us_41_dev["gross_ret"].to_numpy(), 252), _ann_sharpe(s_us_41_dev["net_ret"].to_numpy(), 252), np.nan),
        ("US v4.1\n18–23*", _ann_sharpe(s_us_41_18["gross_ret"].to_numpy(), 252), _ann_sharpe(s_us_41_18["net_ret"].to_numpy(), 252), _ann_sharpe(s_us_41_2x["net_ret"].to_numpy(), 252)),
        ("Crypto v1.3\nDev Ex-21", v13_cr["ex21"]["v1_3_lgbm_h3_wstd_5bps"]["gross_sharpe"], v13_cr["ex21"]["v1_3_lgbm_h3_wstd_5bps"]["net_sharpe"], v13_cr["ex21"]["v1_3_winner_2x_10bps"]["net_sharpe"]),
        ("Crypto v1.3\nVault 25–26", vlt_cr["summaries"]["vault_primary_5bps_100k"]["gross_sharpe"], vlt_cr["summaries"]["vault_primary_5bps_100k"]["net_sharpe"], vlt_cr["summaries"]["vault_2x_10bps_100k"]["net_sharpe"]),
    ]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.6, 4.6), gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.subplots_adjust(wspace=0.28)

    xa = np.arange(len(regimes))
    w = 0.25
    ax_a.bar(xa - w, [r[1] for r in regimes], w, label="Gross Sharpe", color=SILVER)
    ax_a.bar(xa, [r[2] for r in regimes], w, label="Net Sharpe (1x)", color=[BURGUNDY if r[2] < 0 else NAVY for r in regimes], alpha=0.90)
    for i, r in enumerate(regimes):
        if np.isfinite(r[3]):
            ax_a.bar(xa[i] + w, r[3], w, color=STEEL if r[3] >= 0 else "#7F1D1D", alpha=0.85, label="Net Sharpe (2x)" if i == 3 else "")
    ax_a.axhline(0.0, color=STEEL, linewidth=0.7)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([r[0] for r in regimes], fontsize=8.0)
    ax_a.set_ylim(-2.3, 3.3)
    ax_a.set_ylabel("Annualized Sharpe Ratio")
    ax_a.set_title("A. Cross-Market Public-Data Decay (2005–2026)", loc="left")
    ax_a.legend(loc="upper right")

    r2_items = [
        ("US H=5 Dev", float(ff5_p2["lgbm_all_to_ctrl_htb_si"]["r2"]) * 100.0),
        ("US H=5 Test", float(ff5_p4["lgbm_mlocked_htb_si"]["r2"]) * 100.0),
        ("US v4.1 Full", float(ff5_41["v4_1_full"]["full_2005_2023"]["r2"]) * 100.0),
        ("Crypto v1.3 Dev", float(v13_cr["regs"]["v1_3_lgbm_h3_wstd_5bps"]["r2"]) * 100.0),
        ("Crypto Vault", float(vlt_cr["regs"]["vault_primary_5bps_100k"]["r2"]) * 100.0),
    ]
    yb = np.arange(len(r2_items))
    ax_b.barh(yb, [x[1] for x in r2_items], height=0.50, color=NAVY, alpha=0.85)
    ax_b.axvline(5.0, color=BURGUNDY, linestyle="--", linewidth=0.9, label="5% R² ceiling")
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([x[0] for x in r2_items])
    ax_b.set_xlim(0, 7.0)
    _pct_fmt(ax_b, axis="x")
    ax_b.set_xlabel("Factor Regression R² (FF5+UMD / BTC+ETH)")
    ax_b.set_title("B. Realized Factor Neutrality", loc="left")
    ax_b.legend(loc="lower right")

    _save_fig(
        fig, "fig6_cross_market_synthesis",
        ["docs/reports/us/artifacts/phase2_freeze/daily_pnl.parquet", "docs/reports/us/artifacts/phase4_locked_test/daily_pnl.parquet", "docs/reports/us/artifacts/v4_1_fix/daily_pnl.parquet", "data/crypto/cache/v1_3_summary.json", "data/crypto/cache/v1_3_vault_summary.json"],
        "US 2005..2023 | Crypto 2021..2026",
        len(p2_us) + len(p4_us) + len(v41_us),
    )


def main() -> None:
    print("Regenerating 6 institutional figures (300 DPI PNG + SVG)...", flush=True)
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    manifest_p = FIG_DIR / "figure_manifest.json"
    manifest_p.write_text(json.dumps({"generated_at_utc": datetime.now(UTC).isoformat(), "us_max_date_enforced": str(US_MAX_ALLOWED), "figures": MANIFEST}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {manifest_p} ({len(MANIFEST)} figures).", flush=True)


if __name__ == "__main__":
    main()
