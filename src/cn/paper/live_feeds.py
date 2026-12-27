"""Live T+0 post-close free feeds for src/cn v2.0a.1 forward paper trading.

Primary sources (verified accessible from non-CN GitHub Actions IPs):
  - Daily OHLCV, SH000852, ex-div preclose, is_st (name), circ_mv, turn: Tencent qt.gtimg.cn
  - Intraday 5m 48-bar klines: Tencent ifzq.gtimg.cn
  - CSI 1000 PIT constituents & monthly weights: DoltHub chenditc/investment_data
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from typing import Any

import httpx
import numpy as np
import polars as pl
from scipy.stats import skew

from cn.config import BENCHMARK_INDEX_CODE, DOLTHUB_SQL_URL, INTRADAY_RAW_FEATURES

TENCENT_QT_URL = "https://qt.gtimg.cn/q="
TENCENT_M5_URL = "https://ifzq.gtimg.cn/appstock/app/kline/mkline"


class StaleFeedError(RuntimeError):
    """Raised when live T+0 feed fails freshness/coverage gates (zero silent stale fills)."""


def _to_tencent_sym(sym: str) -> str:
    """``SH600004`` -> ``sh600004``."""
    return sym.lower()


def _parse_float(val: str) -> float | None:
    try:
        x = float(val)
        return x if np.isfinite(x) else None
    except Exception:
        return None


def _parse_qt_line(line: str) -> dict[str, Any] | None:
    if '="' not in line or "~" not in line:
        return None
    left, right = line.split('="', 1)
    key = left.strip().replace("v_", "").upper()
    parts = right.rstrip('";').split("~")
    if len(parts) < 46:
        return None
    ts_str = parts[30].strip()
    if len(ts_str) < 8 or not ts_str[:8].isdigit():
        return None
    try:
        td = date(int(ts_str[:4]), int(ts_str[4:6]), int(ts_str[6:8]))
    except ValueError:
        return None

    name = parts[1].strip()
    raw_close = _parse_float(parts[3])
    raw_pre = _parse_float(parts[4])
    raw_open = _parse_float(parts[5])
    vol_lots = _parse_float(parts[6]) or 0.0
    raw_high = _parse_float(parts[33])
    raw_low = _parse_float(parts[34])
    amt_wan = _parse_float(parts[37]) or 0.0
    turn_pct = _parse_float(parts[38])
    circ_mv_yi = _parse_float(parts[44])

    volume = vol_lots * 100.0
    amount_rmb = amt_wan * 10_000.0
    # Sanity guard for STAR Market (SH688*) where some endpoints report volume in shares rather than 100-sh lots
    vol_unit_warning: str | None = None
    if volume > 0.0 and amount_rmb > 0.0 and raw_low is not None and raw_high is not None and raw_low > 0.0 and raw_high >= raw_low:
        vwap_lots = amount_rmb / volume
        vwap_shares = amount_rmb / vol_lots if vol_lots > 0.0 else 0.0
        if (vwap_lots < raw_low * 0.1 or vwap_lots > raw_high * 10.0) and (raw_low * 0.8 <= vwap_shares <= raw_high * 1.2):
            volume = vol_lots
            vol_unit_warning = f"auto_shares:{key}"
    raw_vwap = (amount_rmb / volume) if (volume > 0.0 and amount_rmb > 0.0) else (raw_close or 0.0)
    is_st = 1 if "ST" in name.upper() else 0

    out = {
        "symbol": key,
        "trade_date": td,
        "name": name,
        "is_st": is_st,
        "raw_open": raw_open,
        "raw_high": raw_high,
        "raw_low": raw_low,
        "raw_close": raw_close,
        "raw_preclose": raw_pre,
        "raw_vwap": raw_vwap,
        "volume": volume,
        "amount_rmb": amount_rmb,
        "tradestatus": 1 if (volume > 0.0 and amount_rmb > 0.0) else 0,
        "turn": (turn_pct / 100.0) if turn_pct is not None else None,
        "circ_mv": (circ_mv_yi * 1e8) if (circ_mv_yi is not None and circ_mv_yi > 0.0) else None,
    }
    if vol_unit_warning is not None:
        print(f"[LiveFeeds] WARNING: Tencent volume reported in shares, adjusted ({vol_unit_warning})", flush=True)
    return out


def fetch_tencent_daily_batch(
    symbols: list[str],
    batch_size: int = 60,
    timeout: float = 15.0,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Fetch T+0 daily quotes for ``SH000852`` + ``symbols`` via Tencent ``qt.gtimg.cn``."""
    uniq = sorted({s.upper() for s in symbols if not s.upper().startswith("BJ")})
    all_req = ["SH000852"] + [s for s in uniq if s != "SH000852"]
    parsed: list[dict[str, Any]] = []

    with httpx.Client(timeout=timeout, follow_redirects=True, headers={"User-Agent": "e2eus-paper/1.0"}) as client:
        for i in range(0, len(all_req), batch_size):
            chunk = all_req[i : i + batch_size]
            q_str = ",".join(_to_tencent_sym(s) for s in chunk)
            last_err: Exception | None = None
            text = ""
            for attempt in range(3):
                try:
                    r = client.get(f"{TENCENT_QT_URL}{q_str}")
                    r.raise_for_status()
                    text = r.text
                    break
                except Exception as exc:
                    last_err = exc
                    time.sleep(0.6 * (attempt + 1))
            if not text:
                raise RuntimeError(f"Tencent qt batch failed (offset={i}): {last_err}")
            for ln in text.strip().splitlines():
                rec = _parse_qt_line(ln)
                if rec is not None:
                    parsed.append(rec)

    bench_rec = next((r for r in parsed if r["symbol"] == "SH000852"), None)
    if bench_rec is None or bench_rec["raw_close"] is None or bench_rec["raw_preclose"] is None:
        raise StaleFeedError("Missing SH000852 quote from Tencent qt.gtimg.cn")
    bench_dict = {
        "symbol": "SH000852",
        "trade_date": bench_rec["trade_date"],
        "bench_close": float(bench_rec["raw_close"]),
        "bench_preclose": float(bench_rec["raw_preclose"]),
        "bench_ret": float(bench_rec["raw_close"] / bench_rec["raw_preclose"] - 1.0)
        if bench_rec["raw_preclose"] > 0.0
        else 0.0,
    }

    eq_rows = [r for r in parsed if r["symbol"] != "SH000852"]
    if not eq_rows:
        return pl.DataFrame(), bench_dict

    df = pl.DataFrame(eq_rows).drop("name").with_columns(
        pl.col("is_st").cast(pl.Int8),
        pl.col("tradestatus").cast(pl.Int8),
    ).unique(subset=["symbol"], keep="last").sort("symbol")
    return df, bench_dict


def compute_5m_features_from_tencent_bars(
    symbol: str,
    target_date: date,
    bars: list[list[Any]],
    open_0930: float | None = None,
) -> dict[str, Any]:
    """Compute exact 10 raw intraday features from Tencent ``m5`` bars for ``target_date``."""
    prefix = target_date.strftime("%Y%m%d")
    day_bars: list[tuple[int, float, float, float, float, float]] = []
    for b in bars:
        if len(b) < 6:
            continue
        ts = str(b[0])
        if not ts.startswith(prefix) or len(ts) < 12:
            continue
        hh, mm = int(ts[8:10]), int(ts[10:12])
        mins = hh * 60 + mm
        op = _parse_float(str(b[1]))
        cl = _parse_float(str(b[2]))
        hi = _parse_float(str(b[3]))
        lo = _parse_float(str(b[4]))
        vl = _parse_float(str(b[5])) or 0.0
        if op is None or cl is None or hi is None or lo is None or op <= 0.0 or cl <= 0.0:
            continue
        if vl <= 0.0:
            continue
        # Map end timestamp (09:35..11:30 -> 1..24; 13:05..15:00 -> 25..48)
        if 571 <= mins <= 690:
            bucket = ((mins - 571) // 5) + 1
        elif 781 <= mins <= 900:
            bucket = ((mins - 781) // 5) + 25
        else:
            continue
        day_bars.append((bucket, op, hi, lo, cl, vl * 100.0))

    empty: dict[str, Any] = {
        "symbol": symbol,
        "trade_date": target_date,
        "n_5m_bars": len(day_bars),
        **{c: None for c in INTRADAY_RAW_FEATURES},
    }
    if len(day_bars) < 12:
        return empty

    day_bars.sort(key=lambda x: x[0])
    bk = np.array([x[0] for x in day_bars], dtype=np.int32)
    op_a = np.array([x[1] for x in day_bars], dtype=np.float64)
    hi_a = np.array([x[2] for x in day_bars], dtype=np.float64)
    lo_a = np.array([x[3] for x in day_bars], dtype=np.float64)
    cl_a = np.array([x[4] for x in day_bars], dtype=np.float64)
    sh_a = np.array([x[5] for x in day_bars], dtype=np.float64)

    s_day = float(np.sum(sh_a))
    if s_day <= 0.0:
        return empty

    # Consecutive 5m log returns within the same day
    r_5m = np.log(cl_a[1:] / cl_a[:-1])
    r_sq = r_5m * r_5m
    rv_sum = float(np.sum(r_sq))
    rv_max = float(np.max(r_sq))

    m_first30 = bk <= 6
    m_mid = (bk >= 7) & (bk <= 42)
    m_pre42 = bk <= 42
    m_pm = bk >= 25
    m_last30 = bk >= 43

    open_ref = float(open_0930) if (open_0930 is not None and open_0930 > 0.0) else float(op_a[0])
    close_b6 = float(cl_a[m_first30][-1]) if np.any(m_first30) else None
    close_b42 = float(cl_a[m_pre42][-1]) if np.any(m_pre42) else None
    close_mid = float(cl_a[m_mid][-1]) if np.any(m_mid) else None
    close_end = float(cl_a[m_last30][-1]) if np.any(m_last30) else None

    if np.any(m_last30):
        s_l30 = float(np.sum(sh_a[m_last30]))
        typ_l30 = float(np.sum(((hi_a[m_last30] + lo_a[m_last30] + cl_a[m_last30]) / 3.0) * sh_a[m_last30]))
        vwap_l30 = typ_l30 / s_l30 if s_l30 > 0.0 else None
    else:
        vwap_l30 = None

    sgn = np.sign(cl_a - op_a)
    r_std = float(np.std(r_5m, ddof=1)) if len(r_5m) >= 3 else 0.0
    sk = float(skew(r_5m, bias=False)) if (len(r_5m) >= 3 and r_std >= 1e-12) else 0.0

    def _fin(v: float | None) -> float | None:
        return float(v) if (v is not None and np.isfinite(v)) else None

    return {
        "symbol": symbol,
        "trade_date": target_date,
        "n_5m_bars": len(day_bars),
        "open_30m_ret": _fin(close_b6 / open_ref - 1.0) if (close_b6 is not None and open_ref > 0.0) else None,
        "close_30m_ret": _fin(close_end / close_b42 - 1.0) if (close_end is not None and close_b42 is not None and close_b42 > 0.0) else None,
        "midday_ret": _fin(close_mid / close_b6 - 1.0) if (close_mid is not None and close_b6 is not None and close_b6 > 0.0) else None,
        "intraday_rv_5m": _fin(float(np.sqrt(rv_sum))),
        "intraday_rv_jump": _fin(rv_max / (rv_sum + 1e-12)),
        "first_30m_vol_share": _fin(float(np.sum(sh_a[m_first30])) / (s_day + 1e-12)),
        "afternoon_vol_share": _fin(float(np.sum(sh_a[m_pm])) / (s_day + 1e-12)),
        "vwap_skew_5m": _fin(sk),
        "signed_vol_imb_5m": _fin(float(np.sum(sgn * sh_a)) / (s_day + 1e-12)),
        "close_to_vwap_last30m": _fin(close_end / vwap_l30 - 1.0) if (close_end is not None and vwap_l30 is not None and vwap_l30 > 0.0) else None,
    }


def fetch_tencent_m5_batch(
    symbols: list[str],
    target_date: date,
    max_workers: int = 10,
    timeout: float = 15.0,
) -> pl.DataFrame:
    """Fetch 48 5m bars/symbol from Tencent ``ifzq.gtimg.cn`` and aggregate 10 raw intraday features."""
    uniq = sorted({s.upper() for s in symbols if not s.upper().startswith("BJ")})

    def _one(sym: str) -> dict[str, Any]:
        tsym = _to_tencent_sym(sym)
        last_bars: list[list[Any]] = []
        for attempt in range(2):
            try:
                r = httpx.get(
                    TENCENT_M5_URL,
                    params={"param": f"{tsym},m5,,48"},
                    timeout=timeout,
                    follow_redirects=True,
                    headers={"User-Agent": "e2eus-paper/1.0"},
                )
                r.raise_for_status()
                j = r.json()
                last_bars = j.get("data", {}).get(tsym, {}).get("m5", []) or []
                break
            except Exception:
                time.sleep(0.3 * (attempt + 1))
        return compute_5m_features_from_tencent_bars(sym, target_date, last_bars)

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_one, sym) for sym in uniq]
        for fut in as_completed(futs):
            rows.append(fut.result())

    if not rows:
        return pl.DataFrame(schema={"symbol": pl.String, "trade_date": pl.Date, "n_5m_bars": pl.Int16, **{c: pl.Float64 for c in INTRADAY_RAW_FEATURES}})
    return pl.DataFrame(rows).with_columns(
        pl.col("n_5m_bars").cast(pl.Int16),
        *[pl.col(c).cast(pl.Float64) for c in INTRADAY_RAW_FEATURES],
    ).sort("symbol")


def _dolthub_query_paginated(client: httpx.Client, sql_base: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    while True:
        r = client.get(DOLTHUB_SQL_URL, params={"q": f"{sql_base} LIMIT 500 OFFSET {offset}"}, timeout=20.0)
        r.raise_for_status()
        data = r.json()
        if data.get("query_execution_status") != "Success":
            raise RuntimeError(f"DoltHub query failed: {data}")
        batch = data.get("rows", [])
        rows.extend(batch)
        if len(batch) < 500:
            break
        offset += 500
    return rows


def fetch_csi1000_constituents_live(
    prev_csi_syms: set[str] | None = None,
    strict: bool = False,
) -> tuple[set[str], pl.DataFrame | None, str]:
    """Fetch latest CSI 1000 constituents & monthly weights from DoltHub (fallback to T-1 membership unless strict)."""
    from cn.data.ingest import from_tushare_code

    last_err: Exception | None = None
    try:
        with httpx.Client(follow_redirects=True, timeout=60.0) as client:
            rm_w = client.get(
                DOLTHUB_SQL_URL,
                params={"q": f"SELECT MAX(trade_date) AS mx FROM ts_index_weight WHERE index_code='{BENCHMARK_INDEX_CODE}'"},
                timeout=60.0,
            ).json()
            if rm_w.get("query_execution_status") not in (None, "Success"):
                raise RuntimeError(f"DoltHub weight max_date error: {rm_w.get('query_execution_message')}")
            max_w_dt = rm_w["rows"][0]["mx"] if rm_w.get("rows") else None
            w_df: pl.DataFrame | None = None
            if max_w_dt:
                w_rows = _dolthub_query_paginated(
                    client,
                    f"SELECT trade_date, stock_code, weight FROM ts_index_weight "
                    f"WHERE index_code='{BENCHMARK_INDEX_CODE}' AND trade_date='{max_w_dt}' ORDER BY stock_code",
                )
                if w_rows:
                    parsed_w = []
                    for rw in w_rows:
                        sym = from_tushare_code(str(rw["stock_code"]))
                        if sym.startswith("BJ"):
                            continue
                        parsed_w.append((date.fromisoformat(str(rw["trade_date"])[:10]), sym, float(rw["weight"])))
                    w_df = pl.DataFrame(parsed_w, schema=["trade_date", "symbol", "weight"], orient="row")
                    if len(parsed_w) >= 900:
                        syms = {row[1] for row in parsed_w}
                        return syms, w_df, f"dolthub_weight:{max_w_dt}"
            raise RuntimeError(f"Insufficient ts_index_weight rows for {BENCHMARK_INDEX_CODE} at {max_w_dt}")
    except Exception as exc:
        last_err = exc
        if strict:
            raise StaleFeedError(f"DoltHub CSI 1000 query failed in strict mode: {exc}") from exc
        print(f"[LiveFeeds] WARNING: DoltHub unavailable ({exc}); falling back to T-1 membership.", flush=True)

    if prev_csi_syms and len(prev_csi_syms) >= 900:
        return set(prev_csi_syms), None, f"fallback_prev_day:{last_err}"
    raise StaleFeedError(f"Unable to obtain CSI 1000 constituents from DoltHub or T-1 fallback: {last_err}")


def validate_live_freshness(
    target_date: date,
    bench_dict: dict[str, Any],
    df_quotes: pl.DataFrame,
    df_m5: pl.DataFrame,
    active_csi_syms: set[str],
    min_quote_pct: float = 0.95,
    min_m5_pct: float = 0.90,
) -> dict[str, Any]:
    """Hard freshness gate: abort with StaleFeedError instead of emitting silent stale fills."""
    if bench_dict.get("trade_date") != target_date:
        raise StaleFeedError(
            f"Benchmark SH000852 date {bench_dict.get('trade_date')} != target_date {target_date}"
        )
    n_target = max(1, len(active_csi_syms))
    fresh_q = df_quotes.filter(
        (pl.col("trade_date") == pl.lit(target_date))
        & pl.col("symbol").is_in(sorted(active_csi_syms))
        & pl.col("raw_close").is_not_null()
        & (pl.col("raw_close") > 0.0)
    )
    q_pct = len(fresh_q) / float(n_target)
    if q_pct < min_quote_pct:
        raise StaleFeedError(f"Fresh quote coverage {100*q_pct:.1f}% < {100*min_quote_pct:.1f}% for {target_date}")

    fresh_m5 = df_m5.filter(
        (pl.col("trade_date") == pl.lit(target_date))
        & pl.col("symbol").is_in(sorted(active_csi_syms))
        & (pl.col("n_5m_bars") >= 12)
    )
    m5_pct = len(fresh_m5) / float(n_target)
    if m5_pct < min_m5_pct:
        raise StaleFeedError(f"Fresh 5m bar coverage {100*m5_pct:.1f}% < {100*min_m5_pct:.1f}% for {target_date}")

    return {
        "target_date": str(target_date),
        "n_csi": n_target,
        "fresh_quotes": int(len(fresh_q)),
        "quote_pct": round(100.0 * q_pct, 2),
        "fresh_m5": int(len(fresh_m5)),
        "m5_pct": round(100.0 * m5_pct, 2),
    }
