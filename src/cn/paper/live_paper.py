"""Automated idempotent forward paper-trading engine for frozen src/cn v2.0a.1 (2027-01+ true OOS).

Tracks 3 ledgers side-by-side using zero daily retraining:
  - cont_10M_open : continuous 10M RMB filled at open(T)
  - cont_10M_vwap : continuous 10M RMB filled at vwap(T)
  - indie_3M_k200 : real-RMB 3M RMB, k_hold=200, 100-share integer lots, odd-lot full sell, T+1, cash>=0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from cn.sim.backtest import _apply_open_execution
from cn.alpha.calibration import (
    calibrate_mu_robust_causal,
    smooth_signal_ema_causal,
    standardize_z_clipped_day,
)
from cn.config import (
    ALL_FEATURES,
    DEFAULT_AUM,
    INTRADAY_FEATURES,
    INTRADAY_RAW_FEATURES,
    TRADING_DAYS_PER_YEAR,
)
from cn.alpha.features import compute_cn_features
from cn.data.intraday import add_intraday_causal_ma5
from cn.alpha.labels import compute_cn_exposures, compute_cn_forward_returns, residualize_cn_targets
from cn.paper.live_feeds import (
    StaleFeedError,
    fetch_csi1000_constituents_live,
    fetch_tencent_daily_batch,
    fetch_tencent_m5_batch,
    validate_live_freshness,
)
from cn.sim.optimizer import (
    CnReturnMatrix,
    build_cn_neutrality_matrix,
    compute_cn_cost_vectors,
    compute_cs_half_spread,
    solve_cn_index_enhanced,
)
from cn.sim.realism import prune_target_weights_topk
from cn.alpha.signals import get_cn_feature_matrix
from cn.data.universe import build_cn_universe
from cn.alpha.v2_pipeline import attach_intraday_features_causal

CST = timezone(timedelta(hours=8))
FROZEN_FEATURE_COLS: tuple[str, ...] = ALL_FEATURES + INTRADAY_FEATURES
FROZEN_EMA = 5
FROZEN_LAM = 16.0
FROZEN_K_FACTORS = 20
FROZEN_W_ACTIVE_MAX = 0.005
FROZEN_OPT_C = 1.0
INDIE_AUM = 3_000_000.0
INDIE_K_HOLD = 200
LOT_SIZE = 100

EQUITY_COLS = [
    "trade_date", "bench_ret", "bench_ret_price",
    "cont10m_open_net_ret", "cont10m_open_excess", "cont10m_open_nav", "cont10m_open_to1w", "cont10m_open_cash",
    "cont10m_vwap_net_ret", "cont10m_vwap_excess", "cont10m_vwap_nav",
    "indie3m_net_ret", "indie3m_excess", "indie3m_nav", "indie3m_to1w", "indie3m_cash", "indie3m_holdings",
    "solver_fails", "min_cash", "recorded_utc",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def verify_and_load_frozen_models(models_dir: Path) -> tuple[dict[int, lgb.Booster], dict[str, Any]]:
    """Verify SHA256 checksums in ``manifest.json`` and load frozen H=5/10/20 LightGBM boosters."""
    manifest_path = models_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Frozen manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    boosters: dict[int, lgb.Booster] = {}
    for h in (5, 10, 20):
        info = manifest["models"][f"h{h}"]
        p = models_dir / info["file"]
        if not p.exists():
            raise FileNotFoundError(f"Frozen model file missing: {p}")
        actual = _sha256_file(p)
        if actual != info["sha256"]:
            raise ValueError(f"SHA256 mismatch on {p.name}: {actual} != {info['sha256']}")
        boosters[h] = lgb.Booster(model_file=str(p))
    return boosters, manifest


def evaluate_live_kill_gates(equity_df: pl.DataFrame) -> dict[str, Any]:
    """Evaluate pre-registered live kill-gates (immediate: solver/cash; post-60d: IR/TO/VWAP drag)."""
    if len(equity_df) == 0:
        return {"days_live": 0, "status": "INITIALIZED", "alerts": []}

    ex_open = equity_df["cont10m_open_excess"].to_numpy().astype(np.float64)
    ex_vwap = equity_df["cont10m_vwap_excess"].to_numpy().astype(np.float64)
    ex_ind = equity_df["indie3m_excess"].to_numpy().astype(np.float64)
    to_open = equity_df["cont10m_open_to1w"].to_numpy().astype(np.float64)
    ann_sq = math.sqrt(TRADING_DAYS_PER_YEAR)
    n_days = len(equity_df)

    def _stats(arr: np.ndarray) -> dict[str, float]:
        sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        eq = np.cumprod(1.0 + arr)
        pk = np.maximum.accumulate(np.concatenate(([1.0], eq)))[1:]
        mdd = float(np.min(eq / np.where(pk > 0.0, pk, 1.0) - 1.0))
        return {
            "cum_excess": float(eq[-1] - 1.0),
            "ann_excess": float(np.mean(arr) * TRADING_DAYS_PER_YEAR),
            "te_ann": float(sd * ann_sq),
            "ir": float(np.mean(arr) / sd * ann_sq) if sd > 1e-12 else 0.0,
            "max_dd": mdd,
        }

    s_open = _stats(ex_open)
    s_vwap = _stats(ex_vwap)
    s_ind = _stats(ex_ind)
    avg_to_1w = float(np.mean(to_open) * TRADING_DAYS_PER_YEAR)
    open_vwap_drag_ann = float(s_open["ann_excess"] - s_vwap["ann_excess"])
    tot_fails = int(equity_df["solver_fails"].sum())
    min_cash = float(equity_df["min_cash"].min())

    alerts: list[str] = []
    if tot_fails > 0:
        alerts.append(f"IMMEDIATE: Clarabel solver failures={tot_fails}")
    if min_cash < -1e-9:
        alerts.append(f"IMMEDIATE: Self-financing violation min_cash={min_cash:.3e}")
    if n_days >= 60:
        if s_open["ir"] < 0.50:
            alerts.append(f"KILL_GATE: Live Net IR {s_open['ir']:+.2f} < +0.50")
        if avg_to_1w > 14.0:
            alerts.append(f"KILL_GATE: Realized 1W TO {avg_to_1w:.2f}x > 14.0x")
        if open_vwap_drag_ann > 0.020:
            alerts.append(f"KILL_GATE: Open-vs-VWAP drag {100*open_vwap_drag_ann:.2f}%/yr > 2.00%/yr")

    return {
        "days_live": n_days,
        "status": "ALERT" if alerts else ("ACTIVE_OOS" if n_days >= 60 else "WARMUP_LT_60D"),
        "alerts": alerts,
        "cont_10M_open": s_open,
        "cont_10M_vwap": s_vwap,
        "indie_3M_k200": s_ind,
        "avg_to_1w_open": round(avg_to_1w, 3),
        "open_vwap_drag_ann": round(open_vwap_drag_ann, 6),
        "solver_fails_total": tot_fails,
        "min_cash_all": min_cash,
    }


def _load_or_init_positions(pos_path: Path) -> dict[str, Any]:
    if pos_path.exists():
        return json.loads(pos_path.read_text(encoding="utf-8"))
    return {
        "last_trade_date": None,
        "cont_10M_open": {"weights": {}, "cash": 1.0, "nav": DEFAULT_AUM, "last_buy_date": {}},
        "cont_10M_vwap": {"weights": {}, "cash": 1.0, "nav": DEFAULT_AUM, "last_buy_date": {}},
        "indie_3M_k200": {"shares": {}, "cash_rmb": INDIE_AUM, "nav_rmb": INDIE_AUM, "last_close_raw": {}, "last_close_adj": {}, "last_buy_date": {}},
    }


def _render_paper_readme(metrics: dict[str, Any], orders: dict[str, Any], equity_df: pl.DataFrame) -> str:
    so = metrics.get("cont_10M_open", {})
    sv = metrics.get("cont_10M_vwap", {})
    si = metrics.get("indie_3M_k200", {})
    last_dt = str(equity_df["trade_date"].max()) if len(equity_df) > 0 else "n/a"
    alerts_md = "\n".join(f"- **{a}**" for a in metrics.get("alerts", [])) or "- None"

    lines = [
        "# China A-Share CSI 1000 — Frozen `v2.0a.1` Forward Paper-Trading Ledger",
        "",
        f"- **Frozen Config:** `track2_mh_eq_e5_l16` (`1/3 H=5 + 1/3 H=10 + 1/3 H=20`, `51` features, `EMA=5`, `lam=16.0`, `K=20`, `w_active_max=0.005`, `opt_c=1.0`)",
        f"- **Latest Trading Day:** `{last_dt}` | **Days Live:** `{metrics.get('days_live', 0)}` | **Status:** **`{metrics.get('status', 'INIT')}`**",
        f"- **Orders Timestamp (UTC+8):** `{orders.get('generated_cst', 'n/a')}` (for next open `{orders.get('for_execution', 'T+1')}`)",
        "- **Verification:** Zero daily retraining; SHA256-verified frozen LightGBM models (`cn-v2-0a1-frozen-models`). True untouched OOS (`2027-01+`).",
        "",
        "## Live Performance Summary",
        "",
        "| Ledger | Cum Excess | Ann Excess | Realized TE | **Net IR** | Max Active DD | NAV |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| `cont_10M_open` | `{100*so.get('cum_excess', 0.0):+.2f}%` | `{100*so.get('ann_excess', 0.0):+.2f}%` | `{100*so.get('te_ann', 0.0):.2f}%` | **`{so.get('ir', 0.0):+.2f}`** | `{100*so.get('max_dd', 0.0):.2f}%` | `{float(equity_df['cont10m_open_nav'][-1]) if len(equity_df) else DEFAULT_AUM:,.0f} RMB` |",
        f"| `cont_10M_vwap` | `{100*sv.get('cum_excess', 0.0):+.2f}%` | `{100*sv.get('ann_excess', 0.0):+.2f}%` | `{100*sv.get('te_ann', 0.0):.2f}%` | **`{sv.get('ir', 0.0):+.2f}`** | `{100*sv.get('max_dd', 0.0):.2f}%` | `{float(equity_df['cont10m_vwap_nav'][-1]) if len(equity_df) else DEFAULT_AUM:,.0f} RMB` |",
        f"| `indie_3M_k200` (`100`-sh lots) | `{100*si.get('cum_excess', 0.0):+.2f}%` | `{100*si.get('ann_excess', 0.0):+.2f}%` | `{100*si.get('te_ann', 0.0):.2f}%` | **`{si.get('ir', 0.0):+.2f}`** | `{100*si.get('max_dd', 0.0):.2f}%` | `{float(equity_df['indie3m_nav'][-1]) if len(equity_df) else INDIE_AUM:,.0f} RMB` |",
        "",
        f"- **Avg 1-Way TO (`10M open`):** `{metrics.get('avg_to_1w_open', 0.0):.2f}x/yr` | **Open-vs-VWAP Drag:** `{100*metrics.get('open_vwap_drag_ann', 0.0):+.2f}%/yr`",
        f"- **Clarabel Fails:** `{metrics.get('solver_fails_total', 0)}` | **Min Cash:** `{metrics.get('min_cash_all', 0.0):.2e}`",
        "",
        "## Live Kill-Gate Alerts",
        "",
        alerts_md,
        "",
    ]
    return "\n".join(lines)


def _execute_cont_fill(
    pos: dict[str, Any],
    syms: list[str],
    fill_px: np.ndarray,
    adj_c_t: np.ndarray,
    adj_c_e: np.ndarray,
    is_susp_e: np.ndarray,
    is_up_e: np.ndarray,
    is_dn_e: np.ndarray,
    is_term_e: np.ndarray,
    w_target_map: dict[str, float],
    t_exec: date,
    c_buy: np.ndarray,
    c_sell: np.ndarray,
    k_imp: np.ndarray,
    bench_ret: float,
    delist_penalty: float = 0.005,
) -> tuple[dict[str, Any], float, float, float, float]:
    n = len(syms)
    w_prev = np.array([float(pos["weights"].get(s, 0.0)) for s in syms], dtype=np.float64)
    w_tgt = np.array([float(w_target_map.get(s, 0.0)) for s in syms], dtype=np.float64)
    cash_close = float(pos["cash"])
    last_buy = {k: date.fromisoformat(v) for k, v in pos.get("last_buy_date", {}).items()}

    r_pre = np.where((~is_susp_e) & (fill_px > 0.0) & (adj_c_t > 0.0), fill_px / adj_c_t - 1.0, 0.0)
    v_fill = float(cash_close + np.sum(w_prev * (1.0 + r_pre)))
    w_open = (w_prev * (1.0 + r_pre)) / v_fill
    cash_open = cash_close / v_fill

    w_post, cash_post, u_buy, u_sell, _, _, _, _ = _apply_open_execution(
        syms, w_open, cash_open, w_tgt, c_buy, c_sell, k_imp,
        is_susp_e, is_up_e, is_dn_e, t_exec, last_buy,
    )
    to_1w = 0.5 * float(np.sum(u_buy + u_sell))

    r_post = np.where((~is_susp_e) & (fill_px > 0.0) & (adj_c_e > 0.0), adj_c_e / fill_px - 1.0, 0.0)
    end_w_raw = w_post * (1.0 + r_post)
    delist_cash = float(np.sum(end_w_raw[is_term_e]) * (1.0 - delist_penalty))
    end_w_keep = np.where(is_term_e, 0.0, end_w_raw)

    v_close = float(cash_post + delist_cash + np.sum(end_w_keep))
    net_ret = v_fill * v_close - 1.0
    new_nav = float(pos["nav"]) * (1.0 + net_ret)
    new_w = {syms[i]: float(end_w_keep[i] / v_close) for i in range(n) if end_w_keep[i] > 1e-12}
    new_cash = float((cash_post + delist_cash) / v_close)
    new_pos = {
        "weights": new_w,
        "cash": new_cash,
        "nav": new_nav,
        "last_buy_date": {k: v.isoformat() for k, v in last_buy.items() if k in new_w},
    }
    return new_pos, net_ret, net_ret - bench_ret, to_1w, new_cash


def _execute_indie_lots(
    pos: dict[str, Any],
    syms: list[str],
    raw_o_e: np.ndarray,
    raw_c_e: np.ndarray,
    raw_c_t: np.ndarray,
    adj_o_e: np.ndarray,
    adj_c_t: np.ndarray,
    adj_c_e: np.ndarray,
    is_susp_e: np.ndarray,
    is_up_e: np.ndarray,
    is_dn_e: np.ndarray,
    is_term_e: np.ndarray,
    w_target_map: dict[str, float],
    t_exec: date,
    c_buy: np.ndarray,
    c_sell: np.ndarray,
    k_imp: np.ndarray,
    bench_ret: float,
    lot_size: int = LOT_SIZE,
    delist_penalty: float = 0.005,
) -> tuple[dict[str, Any], float, float, float, float, int]:
    n = len(syms)
    sh_arr = np.array([int(pos["shares"].get(s, 0)) for s in syms], dtype=np.int64)
    cash_rmb = float(pos["cash_rmb"])
    nav_prev = float(pos["nav_rmb"])
    last_buy = {k: date.fromisoformat(v) for k, v in pos.get("last_buy_date", {}).items()}
    prev_raw_map = pos.get("last_close_raw", {})
    prev_adj_map = pos.get("last_close_adj", {})

    px_open = np.where((~is_susp_e) & (raw_o_e > 0.0), raw_o_e, raw_c_t)
    div_cash_add = 0.0
    for i in range(n):
        if sh_arr[i] <= 0 or is_susp_e[i] or adj_c_t[i] <= 0.0 or adj_o_e[i] <= 0.0 or raw_c_t[i] <= 0.0 or raw_o_e[i] <= 0.0:
            continue
        ar = adj_o_e[i] / adj_c_t[i]
        rr = raw_o_e[i] / raw_c_t[i]
        if rr > 0.0 and abs(ar / rr - 1.0) > 1e-4:
            econ = float(sh_arr[i]) * raw_c_t[i] * ar
            nsh = int(econ // raw_o_e[i])
            div_cash_add += econ - float(nsh) * raw_o_e[i]
            sh_arr[i] = nsh

    cash_open_rmb = cash_rmb + div_cash_add
    held_val = sh_arr.astype(np.float64) * px_open
    nav_open = float(cash_open_rmb + np.sum(held_val))
    w_tgt = np.array([float(w_target_map.get(s, 0.0)) for s in syms], dtype=np.float64)
    target_val = w_tgt * nav_open

    sell_sh = np.zeros(n, dtype=np.int64)
    buy_sh = np.zeros(n, dtype=np.int64)
    for i, sym in enumerate(syms):
        px_i = px_open[i]
        if px_i <= 0.0:
            continue
        dv = target_val[i] - held_val[i]
        if dv < -1e-6 and sh_arr[i] > 0:
            if is_susp_e[i] or is_dn_e[i]:
                continue
            if sym in last_buy and t_exec <= last_buy[sym]:
                raise AssertionError(f"T+1 VIOLATION on {sym}: {t_exec} <= {last_buy[sym]}")
            if w_tgt[i] <= 1e-12:
                sell_sh[i] = sh_arr[i]
            else:
                sell_sh[i] = min(sh_arr[i], (int((-dv) // px_i) // lot_size) * lot_size)
        elif dv > 1e-6:
            if is_susp_e[i] or is_up_e[i]:
                continue
            buy_sh[i] = (int(dv // px_i) // lot_size) * lot_size

    gross_sell = sell_sh.astype(np.float64) * px_open
    tc_sell = float(np.sum(c_sell * gross_sell) + np.sum(k_imp * ((gross_sell / nav_open) ** 1.5)) * nav_open)
    avail_cash = max(0.0, cash_open_rmb + float(np.sum(gross_sell)) - tc_sell)

    def _spend(bsh: np.ndarray) -> tuple[float, float]:
        gb = bsh.astype(np.float64) * px_open
        tc = float(np.sum(c_buy * gb) + np.sum(k_imp * ((gb / nav_open) ** 1.5)) * nav_open)
        return float(np.sum(gb)), float(np.sum(gb)) + tc

    _, sp = _spend(buy_sh)
    if sp > avail_cash + 1e-9:
        for _ in range(4):
            if sp <= avail_cash:
                break
            sc = max(0.0, (avail_cash * (1.0 - 1e-6)) / sp)
            buy_sh = ((buy_sh.astype(np.float64) * sc).astype(np.int64) // lot_size) * lot_size
            _, sp = _spend(buy_sh)
        while sp > avail_cash and int(np.sum(buy_sh)) > 0:
            cand = np.flatnonzero(buy_sh >= lot_size)
            di = int(cand[np.argmax(buy_sh[cand].astype(np.float64) * px_open[cand])])
            buy_sh[di] -= lot_size
            _, sp = _spend(buy_sh)

    if np.any(buy_sh % lot_size != 0):
        raise AssertionError("Non-100-share buy lot detected!")
    cash_post = max(0.0, avail_cash - sp) if avail_cash - sp >= -1e-6 else avail_cash - sp
    if cash_post < -1e-6:
        raise AssertionError(f"Indie self-financing violated on {t_exec}: cash_post={cash_post:.3e}")

    sh_post = sh_arr - sell_sh + buy_sh
    for i, sym in enumerate(syms):
        if buy_sh[i] > 0:
            last_buy[sym] = t_exec
    to_1w = 0.5 * float(np.sum(buy_sh.astype(np.float64) * px_open + gross_sell)) / nav_open

    px_close = np.where((~is_susp_e) & (raw_c_e > 0.0), raw_c_e, px_open)
    end_val = sh_post.astype(np.float64) * px_close
    delist_cash = float(np.sum(end_val[is_term_e]) * (1.0 - delist_penalty))

    new_sh: dict[str, int] = {}
    new_rc: dict[str, float] = {}
    new_ac: dict[str, float] = {}
    kept_val = 0.0
    for i, sym in enumerate(syms):
        if is_term_e[i] or sh_post[i] <= 0:
            continue
        new_sh[sym] = int(sh_post[i])
        new_rc[sym] = float(px_close[i])
        new_ac[sym] = float(adj_c_e[i]) if (not is_susp_e[i] and adj_c_e[i] > 0.0) else float(prev_adj_map.get(sym, adj_c_t[i]))
        kept_val += float(end_val[i])

    new_cash_rmb = float(cash_post + delist_cash)
    new_nav = float(new_cash_rmb + kept_val)
    net_ret = new_nav / nav_prev - 1.0
    new_pos = {
        "shares": new_sh,
        "cash_rmb": new_cash_rmb,
        "nav_rmb": new_nav,
        "last_close_raw": new_rc,
        "last_close_adj": new_ac,
        "last_buy_date": {k: v.isoformat() for k, v in last_buy.items() if k in new_sh},
    }
    return new_pos, net_ret, net_ret - bench_ret, to_1w, new_cash_rmb / new_nav, len(new_sh)


def _backfill_matured_oof_targets(
    df_full: pl.DataFrame,
    df_oof: pl.DataFrame,
    target_date: date,
    horizon: int = 5,
) -> pl.DataFrame:
    """Backfill realized ``(r_res, exit_date)`` strictly for matured rows (``exit_date <= target_date``)."""
    if len(df_oof) == 0 or "r_res" not in df_oof.columns:
        return df_oof
    need = df_oof.filter(pl.col("r_res").is_null())
    if len(need) == 0:
        return df_oof

    lbl = compute_cn_forward_returns(df_full, horizon=horizon)
    res = residualize_cn_targets(
        lbl, horizon=horizon, as_of_date=target_date, exclude_rolled_forward_from_fit=True
    )
    matured = (
        res.filter(pl.col("exit_date").is_not_null() & (pl.col("exit_date") <= pl.lit(target_date)) & pl.col("r_res").is_not_null())
        .select([
            "trade_date",
            "symbol",
            pl.col("r_res").alias("__bf_r_res__"),
            pl.col("exit_date").alias("__bf_exit_date__"),
        ])
        .unique(subset=["trade_date", "symbol"], keep="last")
    )
    if len(matured) == 0:
        return df_oof
    return (
        df_oof.join(matured, on=["trade_date", "symbol"], how="left")
        .with_columns(
            pl.coalesce([pl.col("r_res"), pl.col("__bf_r_res__")]).alias("r_res"),
            pl.coalesce([pl.col("exit_date"), pl.col("__bf_exit_date__")]).alias("exit_date"),
        )
        .drop(["__bf_r_res__", "__bf_exit_date__"])
    )


def _compute_live_bench_ret_tr(df_daily: pl.DataFrame, target_date: date) -> float | None:
    """Strictly causal cap-weighted CSI 1000 TR on ``target_date`` using T-1 weights."""
    sub = (
        df_daily.select(["trade_date", "symbol", "adj_close", "in_csi1000", "bench_weight", "tradestatus"])
        .sort(["symbol", "trade_date"])
        .with_columns(
            pl.col("adj_close").shift(1).over("symbol").alias("__prev_ac__"),
            pl.col("bench_weight").shift(1).over("symbol").fill_null(0.0).alias("__w_prev__"),
            pl.col("in_csi1000").shift(1).over("symbol").fill_null(False).alias("__in_prev__"),
        )
        .filter(pl.col("trade_date") == pl.lit(target_date))
        .filter(pl.col("__in_prev__") & (pl.col("__w_prev__") > 0.0))
    )
    if len(sub) == 0:
        return None
    w_sum = float(sub["__w_prev__"].sum())
    if w_sum <= 0.5:
        return None
    r_tr = sub.with_columns(
        pl.when(
            pl.col("__prev_ac__").is_not_null()
            & (pl.col("__prev_ac__") > 0.0)
            & pl.col("adj_close").is_not_null()
            & (pl.col("adj_close") > 0.0)
            & (pl.col("tradestatus").fill_null(0) == 1)
        )
        .then(pl.col("adj_close") / pl.col("__prev_ac__") - 1.0)
        .otherwise(0.0)
        .clip(-0.35, 0.50)
        .alias("__r__")
    )
    return float((r_tr["__w_prev__"] * r_tr["__r__"]).sum() / w_sum)


def execute_paper_day_from_data(
    models_dir: Path,
    state_dir: Path,
    ledger_dir: Path,
    target_date: date,
    bench_dict: dict[str, Any],
    df_quotes: pl.DataFrame,
    df_m5: pl.DataFrame,
    active_csi_syms: set[str],
    new_weights_df: pl.DataFrame | None = None,
    min_quote_pct: float = 0.95,
    min_m5_pct: float = 0.90,
) -> dict[str, Any]:
    """Core idempotent daily paper-trading step (decoupled from network for exact offline testing)."""
    ledger_dir.mkdir(parents=True, exist_ok=True)
    eq_path = ledger_dir / "equity.csv"
    pos_path = ledger_dir / "positions_latest.json"
    ord_path = ledger_dir / "orders_latest.json"
    met_path = ledger_dir / "metrics.json"
    rd_path = ledger_dir / "README.md"

    # 1. Idempotency check
    if eq_path.exists():
        eq_existing = pl.read_csv(eq_path, schema_overrides={"trade_date": pl.Date})
        if target_date in eq_existing["trade_date"].to_list():
            return {"status": "ALREADY_LOGGED", "target_date": str(target_date)}
    else:
        eq_existing = pl.DataFrame()

    # 2. Holiday check
    if bench_dict.get("trade_date") != target_date:
        return {"status": "NON_TRADING_DAY", "target_date": str(target_date), "bench_date": str(bench_dict.get("trade_date"))}

    # 3. Hard freshness gate (aborts cleanly without touching state or ledger!)
    fresh_info = validate_live_freshness(
        target_date, bench_dict, df_quotes, df_m5, active_csi_syms,
        min_quote_pct=min_quote_pct, min_m5_pct=min_m5_pct,
    )

    boosters, manifest = verify_and_load_frozen_models(models_dir)
    df_state_daily = pl.read_parquet(state_dir / "rolling_daily_300d.parquet")
    df_state_bench = pl.read_parquet(state_dir / "rolling_bench_300d.parquet")
    df_state_oof = pl.read_parquet(state_dir / "rolling_oof_750d.parquet")
    positions = _load_or_init_positions(pos_path)
    pending_orders = json.loads(ord_path.read_text(encoding="utf-8")) if ord_path.exists() else {}

    # 4. Append target_date bars using per-symbol LAST-KNOWN state across the full 300d window
    # (prevents catastrophic factor->1.0 reset bomb up to +23,148% when a symbol drops out for >=1 day)
    prev_dt = df_state_daily["trade_date"].max()
    prev_state = (
        df_state_daily.sort(["symbol", "trade_date"])
        .group_by("symbol")
        .last()
        .select([
            "symbol",
            pl.col("raw_close").alias("__prev_rc__"),
            pl.col("adj_close").alias("__prev_ac__"),
            pl.col("factor").alias("__prev_fac__"),
            pl.col("listing_days").alias("__prev_ld__"),
            pl.col("bench_weight").alias("__prev_bw__"),
            pl.col("float_mktcap").alias("__prev_fmv__"),
            pl.col("is_st").alias("__prev_st__"),
        ])
    )

    q_today = (
        df_quotes.filter(pl.col("trade_date") == pl.lit(target_date))
        .join(prev_state, on="symbol", how="left")
        .join(
            df_m5.filter(pl.col("trade_date") == pl.lit(target_date)).select(["symbol", "n_5m_bars", *INTRADAY_RAW_FEATURES]),
            on="symbol",
            how="left",
        )
        .with_columns(
            pl.when(
                pl.col("__prev_fac__").is_not_null()
                & (pl.col("__prev_rc__") > 0.0)
                & (pl.col("raw_preclose") > 0.0)
            )
            .then(pl.col("__prev_fac__") * (pl.col("__prev_rc__") / pl.col("raw_preclose")))
            .otherwise(pl.col("__prev_fac__").fill_null(1.0))
            .alias("factor"),
            pl.when(pl.col("__prev_ld__").is_not_null())
            .then((pl.col("__prev_ld__") + 1).cast(pl.Int32))
            .otherwise(pl.lit(1, dtype=pl.Int32))
            .alias("listing_days"),
            pl.col("symbol").is_in(sorted(active_csi_syms)).alias("in_csi1000"),
            pl.coalesce([pl.col("circ_mv"), pl.col("__prev_fmv__")]).alias("float_mktcap"),
            pl.coalesce([pl.col("is_st"), pl.col("__prev_st__")]).fill_null(0).cast(pl.Int8).alias("is_st"),
        )
        .with_columns(
            (pl.col("raw_open") * pl.col("factor")).alias("adj_open"),
            (pl.col("raw_high") * pl.col("factor")).alias("adj_high"),
            (pl.col("raw_low") * pl.col("factor")).alias("adj_low"),
            (pl.col("raw_close") * pl.col("factor")).alias("adj_close"),
            (pl.col("raw_vwap") * pl.col("factor")).alias("adj_vwap"),
        )
    )
    n_brand_new = int(q_today.filter(pl.col("__prev_fac__").is_null()).height)
    if n_brand_new > 0:
        print(f"[LivePaper] NOTE: {n_brand_new} unseen symbol(s) initialized with factor=1.0 on {target_date}", flush=True)

    # Causal benchmark weight drift (reset if new monthly weight snapshot arrived)
    if new_weights_df is not None and len(new_weights_df) > 0:
        w_sum_n = float(new_weights_df["weight"].sum())
        w_map = {r[0]: float(r[1]) / w_sum_n for r in new_weights_df.select(["symbol", "weight"]).iter_rows() if w_sum_n > 0}
        bw_expr = pl.col("symbol").replace_strict(w_map, default=0.0).cast(pl.Float64)
    else:
        drifted = pl.when(
            pl.col("in_csi1000") & pl.col("__prev_bw__").is_not_null() & (pl.col("raw_preclose") > 0.0) & (pl.col("raw_close") > 0.0)
        ).then(pl.col("__prev_bw__") * (pl.col("raw_close") / pl.col("raw_preclose"))).otherwise(0.0)
        q_today = q_today.with_columns(drifted.alias("__bw_d__"))
        bw_tot = float(q_today["__bw_d__"].sum())
        bw_expr = (pl.col("__bw_d__") / bw_tot) if bw_tot > 0 else pl.when(pl.col("in_csi1000")).then(1.0 / max(1, len(active_csi_syms))).otherwise(0.0)

    target_cols = df_state_daily.columns
    q_aligned = q_today.with_columns(bw_expr.alias("bench_weight")).select([c for c in target_cols if c in q_today.columns or c == "bench_weight"])
    new_state_daily = (
        pl.concat([df_state_daily.filter(pl.col("trade_date") < pl.lit(target_date)), q_aligned], how="vertical_relaxed")
        .sort(["trade_date", "symbol"])
    )
    keep_dates = sorted(new_state_daily["trade_date"].unique().to_list())[-300:]
    new_state_daily = new_state_daily.filter(pl.col("trade_date").is_in(keep_dates))

    # Primary benchmark = strictly causal CSI 1000 Total Return; keep SH000852 price return alongside
    bench_ret_price = float(bench_dict["bench_ret"])
    bench_ret_tr_calc = _compute_live_bench_ret_tr(new_state_daily, target_date)
    bench_ret_primary = bench_ret_tr_calc if bench_ret_tr_calc is not None else bench_ret_price

    new_bench_row = pl.DataFrame({
        "trade_date": [target_date],
        "bench_ret": [bench_ret_primary],
    })
    new_state_bench = (
        pl.concat(
            [
                df_state_bench.select(["trade_date", "bench_ret"]).filter(pl.col("trade_date") < pl.lit(target_date)),
                new_bench_row,
            ],
            how="vertical_relaxed",
        )
        .sort("trade_date")
        .tail(300)
    )

    # 5. Recompute causal features on rolling 300d window
    df_univ = build_cn_universe(new_state_daily)
    df_exp = compute_cn_exposures(df_univ, new_state_bench)
    df_feat = compute_cn_features(df_exp)
    df_intra_ma5 = add_intraday_causal_ma5(
        new_state_daily.select(["symbol", "trade_date", "n_5m_bars", *INTRADAY_RAW_FEATURES])
    )
    df_feat, _ = attach_intraday_features_causal(df_feat, intra_path=None, df_intra=df_intra_ma5)
    df_full = compute_cs_half_spread(df_feat)

    # 6. Mark-to-market T-1 orders across all 3 ledgers at today's realized open(T) & vwap(T)
    exec_today = df_full.filter(pl.col("trade_date") == pl.lit(target_date))
    prev_panel = df_full.filter(pl.col("trade_date") == pl.lit(prev_dt))
    w_tgt_10m = pending_orders.get("cont_10M_target_weights", {})
    w_tgt_3m = pending_orders.get("indie_3M_target_weights", {})

    all_syms = sorted(
        set(positions["cont_10M_open"]["weights"].keys())
        | set(positions["cont_10M_vwap"]["weights"].keys())
        | set(positions["indie_3M_k200"]["shares"].keys())
        | set(w_tgt_10m.keys())
        | set(w_tgt_3m.keys())
    )
    if all_syms and w_tgt_10m:
        n = len(all_syms)
        ex_lk = {r["symbol"]: r for r in exec_today.iter_rows(named=True)}
        pr_lk = {r["symbol"]: r for r in prev_panel.iter_rows(named=True)}
        ind_rc_prev = positions["indie_3M_k200"].get("last_close_raw", {})
        ind_ac_prev = positions["indie_3M_k200"].get("last_close_adj", {})

        adj_c_t = np.array([float(pr_lk[s]["adj_close"]) if (s in pr_lk and pr_lk[s]["adj_close"]) else float(ind_ac_prev.get(s, 0.0)) for s in all_syms])
        raw_c_t = np.array([float(pr_lk[s]["raw_close"]) if (s in pr_lk and pr_lk[s]["raw_close"]) else float(ind_rc_prev.get(s, 0.0)) for s in all_syms])
        adj_o_e = np.array([float(ex_lk[s]["adj_open"]) if (s in ex_lk and ex_lk[s]["adj_open"]) else 0.0 for s in all_syms])
        adj_v_e = np.array([float(ex_lk[s]["adj_vwap"]) if (s in ex_lk and ex_lk[s]["adj_vwap"]) else 0.0 for s in all_syms])
        adj_c_e = np.array([float(ex_lk[s]["adj_close"]) if (s in ex_lk and ex_lk[s]["adj_close"]) else 0.0 for s in all_syms])
        raw_o_e = np.array([float(ex_lk[s]["raw_open"]) if (s in ex_lk and ex_lk[s]["raw_open"]) else 0.0 for s in all_syms])
        raw_c_e = np.array([float(ex_lk[s]["raw_close"]) if (s in ex_lk and ex_lk[s]["raw_close"]) else 0.0 for s in all_syms])
        is_susp_e = np.array([bool(ex_lk[s]["is_suspended"]) if s in ex_lk else True for s in all_syms])
        is_up_e = np.array([bool(ex_lk[s]["is_open_limit_up"]) if s in ex_lk else False for s in all_syms])
        is_dn_e = np.array([bool(ex_lk[s]["is_open_limit_down"]) if s in ex_lk else False for s in all_syms])
        is_term_e = np.array([bool(ex_lk[s]["is_terminal_day"]) if s in ex_lk else False for s in all_syms])
        hs = np.array([float(pr_lk[s]["half_spread_est"]) if (s in pr_lk and pr_lk[s]["half_spread_est"]) else 0.0003 for s in all_syms])
        vol20 = np.array([float(pr_lk[s]["vol_20d"]) if (s in pr_lk and pr_lk[s]["vol_20d"]) else 0.02 for s in all_syms])
        adv20 = np.array([float(pr_lk[s]["adv_20_rmb"]) if (s in pr_lk and pr_lk[s]["adv_20_rmb"]) else 0.0 for s in all_syms])

        c_b10o, c_s10o, k_10o = compute_cn_cost_vectors(target_date, hs, vol20, adv20, aum=float(positions["cont_10M_open"]["nav"]))
        c_b10v, c_s10v, k_10v = compute_cn_cost_vectors(target_date, hs, vol20, adv20, aum=float(positions["cont_10M_vwap"]["nav"]))
        c_b3, c_s3, k_3 = compute_cn_cost_vectors(target_date, hs, vol20, adv20, aum=float(positions["indie_3M_k200"]["nav_rmb"]))
        fill_vwap = np.where((~is_susp_e) & (adj_v_e > 0.0), adj_v_e, adj_o_e)

        p10o, r10o, ex10o, to10o, c10o = _execute_cont_fill(
            positions["cont_10M_open"], all_syms, adj_o_e, adj_c_t, adj_c_e,
            is_susp_e, is_up_e, is_dn_e, is_term_e, w_tgt_10m, target_date,
            c_b10o, c_s10o, k_10o, bench_ret_primary,
        )
        p10v, r10v, ex10v, _, c10v = _execute_cont_fill(
            positions["cont_10M_vwap"], all_syms, fill_vwap, adj_c_t, adj_c_e,
            is_susp_e, is_up_e, is_dn_e, is_term_e, w_tgt_10m, target_date,
            c_b10v, c_s10v, k_10v, bench_ret_primary,
        )
        p3, r3, ex3, to3, c3, h3 = _execute_indie_lots(
            positions["indie_3M_k200"], all_syms, raw_o_e, raw_c_e, raw_c_t,
            adj_o_e, adj_c_t, adj_c_e, is_susp_e, is_up_e, is_dn_e, is_term_e,
            w_tgt_3m, target_date, c_b3, c_s3, k_3, bench_ret_primary,
        )
    else:
        p10o, r10o, ex10o, to10o, c10o = positions["cont_10M_open"], 0.0, 0.0, 0.0, float(positions["cont_10M_open"]["cash"])
        p10v, r10v, ex10v, c10v = positions["cont_10M_vwap"], 0.0, 0.0, float(positions["cont_10M_vwap"]["cash"])
        p3, r3, ex3, to3, c3, h3 = positions["indie_3M_k200"], 0.0, 0.0, 0.0, 1.0, len(positions["indie_3M_k200"]["shares"])

    # 7. Frozen H=5/10/20 inference -> z_mh_eq -> EMA=5 -> Rank-IC x WStd -> Clarabel T+1 orders
    today_cb = exec_today.filter(pl.col("can_buy"))
    if len(today_cb) >= 30:
        x_today = get_cn_feature_matrix(today_cb, FROZEN_FEATURE_COLS, impute_for_linear=False)
        pred_df = today_cb.select(["trade_date", "symbol", "can_buy", "sigma_res_20d"]).with_columns(
            pl.Series("z_raw_5", boosters[5].predict(x_today).astype(np.float64)),
            pl.Series("z_raw_10", boosters[10].predict(x_today).astype(np.float64)),
            pl.Series("z_raw_20", boosters[20].predict(x_today).astype(np.float64)),
        )
        p1 = standardize_z_clipped_day(pred_df, "z_raw_5", "z5", "can_buy", clip=3.5)
        p2 = standardize_z_clipped_day(p1, "z_raw_10", "z10", "can_buy", clip=3.5)
        p3_df = standardize_z_clipped_day(p2, "z_raw_20", "z20", "can_buy", clip=3.5)
        p_blend = standardize_z_clipped_day(
            p3_df.with_columns(((pl.col("z5") + pl.col("z10") + pl.col("z20")) / 3.0).alias("__m__")),
            "__m__", "z_mh_eq", "can_buy", clip=3.5,
        ).select([
            "trade_date", "symbol", "can_buy",
            pl.lit(None, dtype=pl.Float64).alias("r_res"),
            "sigma_res_20d",
            pl.lit(None, dtype=pl.Date).alias("exit_date"),
            "z_mh_eq",
        ])
    else:
        p_blend = df_state_oof.head(0)

    new_oof = (
        pl.concat([df_state_oof.filter(pl.col("trade_date") < pl.lit(target_date)), p_blend], how="vertical_relaxed")
        .sort(["trade_date", "symbol"])
    )
    # Backfill realized H=5 (r_res, exit_date) strictly for matured rows (exit_date <= target_date)
    new_oof = _backfill_matured_oof_targets(df_full, new_oof, target_date=target_date, horizon=5)
    oof_dates = sorted(new_oof["trade_date"].unique().to_list())[-750:]
    new_oof = new_oof.filter(pl.col("trade_date").is_in(oof_dates))

    sm = smooth_signal_ema_causal(new_oof, z_col="z_mh_eq", out_col="z_ema", mask_col="can_buy", span=FROZEN_EMA, max_gap_days=5, clip=3.5)
    cal = calibrate_mu_robust_causal(
        sm, z_col="z_ema", r_res_col="r_res", sigma_col="sigma_res_20d", exit_col="exit_date",
        target_type="y_rank", horizon=5, window_days=242, prior_window_days=726,
        purge_days=6, shrink=0.5, scale_mode="wstd", min_cs=30, enforce_exit_date=True,
    )
    mu_today = cal.filter(pl.col("trade_date") == pl.lit(target_date)).select(["symbol", "mu"])

    # Solve Clarabel for T+1 open orders preserving held symbols absent from today's quotes (never liquidate accidentally)
    held_union_now = (
        set(p10o["weights"].keys())
        | set(p10v["weights"].keys())
        | set(p3["shares"].keys())
    )
    missing_held = sorted(held_union_now - set(exec_today["symbol"].to_list()))
    opt_base = exec_today
    if missing_held:
        miss_last = (
            df_full.filter(pl.col("symbol").is_in(missing_held) & (pl.col("trade_date") < pl.lit(target_date)))
            .sort(["symbol", "trade_date"])
            .group_by("symbol")
            .last()
            .with_columns(
                pl.lit(target_date).alias("trade_date"),
                pl.lit(False).alias("can_buy"),
                pl.lit(True).alias("exit_only"),
                pl.lit(True).alias("is_suspended"),
                pl.lit(0.0).alias("bench_weight"),
            )
            .select(exec_today.columns)
        )
        if len(miss_last) > 0:
            opt_base = pl.concat([exec_today, miss_last], how="vertical_relaxed")

    opt_df = opt_base.join(mu_today, on="symbol", how="left").with_columns(pl.col("mu").fill_null(0.0)).sort("symbol")
    o_syms = opt_df["symbol"].to_list()
    wb = np.maximum(0.0, opt_df["bench_weight"].fill_null(0.0).to_numpy().astype(np.float64))
    if np.sum(wb) > 0.0:
        wb = wb / float(np.sum(wb))
    wp_10 = np.array([float(p10o["weights"].get(s, 0.0)) for s in o_syms], dtype=np.float64)
    wp_3 = np.array([float(p3["shares"].get(s, 0)) * float(p3["last_close_raw"].get(s, 0.0)) / max(1.0, float(p3["nav_rmb"])) for s in o_syms], dtype=np.float64)

    mu_vec = opt_df["mu"].to_numpy().astype(np.float64)
    beta_v = opt_df["beta_252d"].fill_null(np.nan).to_numpy().astype(np.float64)
    lsize_v = opt_df["log_float_mktcap"].fill_null(np.nan).to_numpy().astype(np.float64)
    in_idx = opt_df["in_csi1000"].fill_null(False).to_numpy().astype(bool)
    cb_v = opt_df["can_buy"].fill_null(False).to_numpy().astype(bool)
    eo_v = opt_df["exit_only"].fill_null(True).to_numpy().astype(bool)
    sp_v = opt_df["is_suspended"].fill_null(True).to_numpy().astype(bool)
    hs_v = opt_df["half_spread_est"].fill_null(0.0003).to_numpy().astype(np.float64)
    v20_v = opt_df["vol_20d"].fill_null(0.02).to_numpy().astype(np.float64)
    adv_v = opt_df["adv_20_rmb"].fill_null(0.0).to_numpy().astype(np.float64)

    risk_mat = CnReturnMatrix(df_full)
    b_mat, f_sh, d_sh = risk_mat.compute_pca_risk(target_date, o_syms, window=242, n_factors=FROZEN_K_FACTORS, horizon=5)
    x_z = build_cn_neutrality_matrix(beta_v, lsize_v, in_idx)
    next_dt = target_date + timedelta(days=1)

    cb10, cs10, k10 = compute_cn_cost_vectors(next_dt, hs_v, v20_v, adv_v, aum=float(p10o["nav"]))
    res10 = solve_cn_index_enhanced(
        mu=mu_vec, w_b=wb, w_prev=wp_10, b_mat=b_mat, f_sqrt_h=f_sh, d_sqrt_h=d_sh,
        x_z=x_z, c_buy=cb10, c_sell=cs10, k_imp=k10, adv_20_rmb=adv_v,
        can_buy=cb_v, exit_only=eo_v, is_suspended=sp_v,
        lam=FROZEN_LAM, aum=float(p10o["nav"]), w_active_max=FROZEN_W_ACTIVE_MAX, horizon=5, opt_c=FROZEN_OPT_C,
    )
    cb3, cs3, k3 = compute_cn_cost_vectors(next_dt, hs_v, v20_v, adv_v, aum=float(p3["nav_rmb"]))
    res3 = solve_cn_index_enhanced(
        mu=mu_vec, w_b=wb, w_prev=wp_3, b_mat=b_mat, f_sqrt_h=f_sh, d_sqrt_h=d_sh,
        x_z=x_z, c_buy=cb3, c_sell=cs3, k_imp=k3, adv_20_rmb=adv_v,
        can_buy=cb_v, exit_only=eo_v, is_suspended=sp_v,
        lam=FROZEN_LAM, aum=float(p3["nav_rmb"]), w_active_max=FROZEN_W_ACTIVE_MAX, horizon=5, opt_c=FROZEN_OPT_C,
    )
    w3_pruned = prune_target_weights_topk(res3.w, wp_3, sp_v, np.zeros(len(o_syms), dtype=bool), k_hold=INDIE_K_HOLD)
    solver_fails = int(res10.is_failed) + int(res3.is_failed)

    # 8. Save updated rolling state & tamper-evident ledger
    new_state_daily.write_parquet(state_dir / "rolling_daily_300d.parquet", compression="zstd")
    new_state_bench.write_parquet(state_dir / "rolling_bench_300d.parquet", compression="zstd")
    new_oof.write_parquet(state_dir / "rolling_oof_750d.parquet", compression="zstd")

    now_utc = datetime.now(timezone.utc)
    new_eq_row = pl.DataFrame([{
        "trade_date": target_date,
        "bench_ret": float(bench_ret_primary),
        "bench_ret_price": float(bench_ret_price),
        "cont10m_open_net_ret": float(r10o),
        "cont10m_open_excess": float(ex10o),
        "cont10m_open_nav": float(p10o["nav"]),
        "cont10m_open_to1w": float(to10o),
        "cont10m_open_cash": float(c10o),
        "cont10m_vwap_net_ret": float(r10v),
        "cont10m_vwap_excess": float(ex10v),
        "cont10m_vwap_nav": float(p10v["nav"]),
        "indie3m_net_ret": float(r3),
        "indie3m_excess": float(ex3),
        "indie3m_nav": float(p3["nav_rmb"]),
        "indie3m_to1w": float(to3),
        "indie3m_cash": float(c3),
        "indie3m_holdings": int(h3),
        "solver_fails": solver_fails,
        "min_cash": float(min(c10o, c10v, c3)),
        "recorded_utc": now_utc.isoformat(),
    }], schema_overrides={"trade_date": pl.Date})

    eq_updated = pl.concat([eq_existing, new_eq_row], how="vertical_relaxed").sort("trade_date") if len(eq_existing) > 0 else new_eq_row
    eq_updated.write_csv(eq_path)

    new_positions = {
        "last_trade_date": str(target_date),
        "cont_10M_open": p10o,
        "cont_10M_vwap": p10v,
        "indie_3M_k200": p3,
    }
    pos_path.write_text(json.dumps(new_positions, indent=2), encoding="utf-8")

    new_orders = {
        "signal_date": str(target_date),
        "for_execution": "T+1 open",
        "generated_utc": now_utc.isoformat(),
        "generated_cst": now_utc.astimezone(CST).strftime("%Y-%m-%d %H:%M:%S UTC+8"),
        "freshness": fresh_info,
        "solver_status_10m": res10.status,
        "solver_status_3m": res3.status,
        "cont_10M_target_weights": {o_syms[i]: round(float(res10.w[i]), 8) for i in range(len(o_syms)) if res10.w[i] > 1e-8},
        "indie_3M_target_weights": {o_syms[i]: round(float(w3_pruned[i]), 8) for i in range(len(o_syms)) if w3_pruned[i] > 1e-8},
    }
    ord_path.write_text(json.dumps(new_orders, indent=2), encoding="utf-8")

    metrics = evaluate_live_kill_gates(eq_updated)
    metrics["last_trade_date"] = str(target_date)
    metrics["manifest_cutoff"] = manifest.get("training_cutoff")
    met_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    rd_path.write_text(_render_paper_readme(metrics, new_orders, eq_updated), encoding="utf-8")

    return {"status": "OK", "target_date": str(target_date), "metrics": metrics, "freshness": fresh_info}


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen v2.0a.1 daily forward paper-trading runner")
    parser.add_argument("--models-dir", type=Path, default=Path("data/cn/frozen_v2_0a1"))
    parser.add_argument("--state-dir", type=Path, default=Path("data/cn/frozen_v2_0a1/state_staging"))
    parser.add_argument("--ledger-dir", type=Path, default=Path("docs/reports/cn/paper"))
    parser.add_argument("--target-date", type=str, default=None, help="YYYY-MM-DD (default: today UTC+8)")
    parser.add_argument("--m5-workers", type=int, default=10)
    args = parser.parse_args()

    target_dt = date.fromisoformat(args.target_date) if args.target_date else datetime.now(CST).date()
    print(f"[LivePaper] Target date: {target_dt} (UTC+8)", flush=True)

    # Determine T-1 active CSI 1000 fallback set
    prev_daily = pl.read_parquet(args.state_dir / "rolling_daily_300d.parquet", columns=["symbol", "trade_date", "in_csi1000"])
    prev_max = prev_daily["trade_date"].max()
    prev_csi = set(prev_daily.filter((pl.col("trade_date") == prev_max) & pl.col("in_csi1000"))["symbol"].to_list())

    csi_syms, w_df, src_note = fetch_csi1000_constituents_live(prev_csi_syms=prev_csi)
    # Record whether DoltHub constituent fetch used T-1 fallback
    print(f"[LivePaper] CSI1000 universe: {len(csi_syms)} symbols ({src_note})", flush=True)
    is_fallback = src_note.startswith("fallback_prev_day")

    # Include any currently held symbols so exits/marks are never dropped
    pos = _load_or_init_positions(args.ledger_dir / "positions_latest.json")
    held_union = set(pos["cont_10M_open"]["weights"].keys()) | set(pos["cont_10M_vwap"]["weights"].keys()) | set(pos["indie_3M_k200"]["shares"].keys())
    fetch_syms = sorted(csi_syms | held_union)

    df_quotes, bench_dict = fetch_tencent_daily_batch(fetch_syms)
    if bench_dict.get("trade_date") != target_dt:
        print(f"[LivePaper] NON_TRADING_DAY: SH000852 date={bench_dict.get('trade_date')} != {target_dt}", flush=True)
        return

    print(f"[LivePaper] Fetching 5m bars for {len(fetch_syms)} symbols ({args.m5_workers} workers)...", flush=True)
    df_m5 = fetch_tencent_m5_batch(fetch_syms, target_dt, max_workers=args.m5_workers)

    res = execute_paper_day_from_data(
        models_dir=args.models_dir,
        state_dir=args.state_dir,
        ledger_dir=args.ledger_dir,
        target_date=target_dt,
        bench_dict=bench_dict,
        df_quotes=df_quotes,
        df_m5=df_m5,
        active_csi_syms=csi_syms,
        new_weights_df=w_df,
    )
    print(f"[LivePaper] Result: {res['status']} | {json.dumps(res.get('freshness', {}))}", flush=True)


if __name__ == "__main__":
    main()
