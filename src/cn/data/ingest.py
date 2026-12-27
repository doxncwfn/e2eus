"""Survivorship-free 3-layer ingestion for China A-shares (Qlib + DoltHub weights + BaoStock)."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import signal
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import polars as pl

from cn.config import (
    BAO_DAILY_DIR,
    BAO_INDUSTRY_PATH,
    BENCHMARK_INDEX_CODE,
    BENCHMARK_PATH,
    BENCHMARK_SYMBOL,
    CANARY_DELISTED,
    CSI1000_LAUNCH,
    CSI1000_WEIGHTS_PATH,
    DOLTHUB_SQL_URL,
    FETCH_END_DATE,
    QLIB_BIN_DIR,
    QLIB_DIR,
    QLIB_RELEASE_BASE,
    RAW_PANEL_PATH,
    WARMUP_START,
    WEIGHT_FALLBACK_GAP_DAYS,
)


# ---------------------------------------------------------------------------
# Symbol format helpers
# ---------------------------------------------------------------------------
def to_baostock_code(qlib_sym: str) -> str:
    """``SH600000`` -> ``sh.600000``."""
    return f"{qlib_sym[:2].lower()}.{qlib_sym[2:]}"


def from_baostock_code(bao_code: str) -> str:
    """``sh.600000`` -> ``SH600000``."""
    ex, num = bao_code.split(".")
    return f"{ex.upper()}{num}"


def from_tushare_code(ts_code: str) -> str:
    """``000001.SZ`` -> ``SZ000001``."""
    num, ex = ts_code.split(".")
    return f"{ex.upper()}{num}"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def _download_file(url: str, dest: Path, timeout: int = 120) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "e2eus-cn/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)


def _alarm_handler(signum: int, frame: Any) -> None:
    raise TimeoutError("BaoStock socket alarm timeout")


# ---------------------------------------------------------------------------
# Layer 1: chenditc/investment_data Qlib binary archive (pure numpy reader)
# ---------------------------------------------------------------------------
def download_and_extract_qlib(
    qlib_dir: Path = QLIB_DIR,
    bin_dir: Path = QLIB_BIN_DIR,
) -> dict[str, Any]:
    """Download latest Qlib binary archive + manifest, verify SHA256, and extract."""
    qlib_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = qlib_dir / "qlib_bin.manifest.json"
    archive_path = qlib_dir / "qlib_bin.tar.gz"

    if not manifest_path.exists():
        _download_file(f"{QLIB_RELEASE_BASE}/qlib_bin.manifest.json", manifest_path, timeout=30)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_sha = manifest["archive_sha256"]

    need_dl = True
    if archive_path.exists():
        actual_sha = _sha256_file(archive_path)
        if actual_sha == expected_sha:
            need_dl = False
    if need_dl:
        print(f"[Qlib] Downloading qlib_bin.tar.gz ({manifest['archive_size_bytes'] / 1e6:.1f} MB)...", flush=True)
        _download_file(f"{QLIB_RELEASE_BASE}/qlib_bin.tar.gz", archive_path, timeout=600)
        actual_sha = _sha256_file(archive_path)
        if actual_sha != expected_sha:
            raise ValueError(f"Qlib archive SHA256 mismatch: {actual_sha} != {expected_sha}")
    else:
        print(f"[Qlib] Using verified cached archive {manifest['release_tag']}", flush=True)

    sentinel = bin_dir / "calendars" / "day.txt"
    if not sentinel.exists():
        print(f"[Qlib] Extracting to {qlib_dir}...", flush=True)
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(path=qlib_dir, filter="data")
    return manifest


def read_qlib_calendar(bin_dir: Path = QLIB_BIN_DIR) -> list[date]:
    cal_path = bin_dir / "calendars" / "day.txt"
    lines = [ln.strip() for ln in cal_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [date.fromisoformat(ln) for ln in lines]


def read_qlib_instruments(path: Path) -> pl.DataFrame:
    rows: list[tuple[str, date, date]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split("\t")
        if len(parts) != 3:
            continue
        sym, s, e = parts
        rows.append((sym.upper(), date.fromisoformat(s), date.fromisoformat(e)))
    return pl.DataFrame(rows, schema=["symbol", "start_date", "end_date"], orient="row")


def _read_bin_field(path: Path, cal_len: int) -> tuple[int, np.ndarray] | None:
    if not path.exists():
        return None
    raw = np.fromfile(str(path), dtype="<f4")
    if raw.size < 2:
        return None
    start_idx = int(raw[0])
    if start_idx < 0 or start_idx >= cal_len:
        return None
    vals = raw[1:].astype(np.float64, copy=False)
    return start_idx, vals


def read_qlib_symbol_bars(
    symbol: str,
    cal_dates: list[date],
    bin_dir: Path = QLIB_BIN_DIR,
    start_date: date = WARMUP_START,
    end_date: date = FETCH_END_DATE,
) -> pl.DataFrame | None:
    """Read pure-numpy `<f4` Qlib binary fields for one symbol, including full history ``listing_days``."""
    feat_dir = bin_dir / "features" / symbol.lower()
    if not feat_dir.is_dir():
        return None
    cal_len = len(cal_dates)
    fields = ("open", "high", "low", "close", "vwap", "volume", "amount", "factor")
    loaded: dict[str, tuple[int, np.ndarray]] = {}
    for f in fields:
        res = _read_bin_field(feat_dir / f"{f}.day.bin", cal_len)
        if res is not None:
            loaded[f] = res
    if "close" not in loaded or "open" not in loaded:
        return None

    c_start, c_vals = loaded["close"]
    end_idx = min(cal_len, c_start + len(c_vals))
    if end_idx <= c_start:
        return None
    n_tot = end_idx - c_start
    cal_np = np.array(cal_dates[c_start:end_idx], dtype=object)

    # Full-history cumulative trading day count (so listing_days is accurate in 2014-2015)
    listing_all = np.arange(1, n_tot + 1, dtype=np.int32)

    data: dict[str, np.ndarray] = {"trade_date": cal_np, "listing_days": listing_all}
    for f in fields:
        arr = np.full(n_tot, np.nan, dtype=np.float64)
        if f in loaded:
            fs, fv = loaded[f]
            ov_s = max(fs, c_start)
            ov_e = min(fs + len(fv), end_idx)
            if ov_e > ov_s:
                arr[ov_s - c_start : ov_e - c_start] = fv[ov_s - fs : ov_e - fs]
        data[f] = arr

    mask = np.array([(start_date <= d <= end_date) for d in cal_np], dtype=bool)
    if not np.any(mask):
        return None

    return pl.DataFrame({
        "symbol": np.full(int(np.sum(mask)), symbol.upper(), dtype=object),
        "trade_date": pl.Series(data["trade_date"][mask].tolist(), dtype=pl.Date),
        "listing_days": pl.Series(data["listing_days"][mask], dtype=pl.Int32),
        "adj_open": pl.Series(data["open"][mask], dtype=pl.Float64).fill_nan(None),
        "adj_high": pl.Series(data["high"][mask], dtype=pl.Float64).fill_nan(None),
        "adj_low": pl.Series(data["low"][mask], dtype=pl.Float64).fill_nan(None),
        "adj_close": pl.Series(data["close"][mask], dtype=pl.Float64).fill_nan(None),
        "adj_vwap": pl.Series(data["vwap"][mask], dtype=pl.Float64).fill_nan(None),
        "qlib_volume": pl.Series(data["volume"][mask], dtype=pl.Float64).fill_nan(None),
        "qlib_amount": pl.Series(data["amount"][mask], dtype=pl.Float64).fill_nan(None),
        "factor": pl.Series(data["factor"][mask], dtype=pl.Float64).fill_nan(None),
    })


def read_qlib_panel(
    symbols: list[str],
    bin_dir: Path = QLIB_BIN_DIR,
    start_date: date = WARMUP_START,
    end_date: date = FETCH_END_DATE,
) -> pl.DataFrame:
    cal_dates = read_qlib_calendar(bin_dir)
    frames: list[pl.DataFrame] = []
    for sym in symbols:
        if sym.startswith("BJ"):
            continue
        f = read_qlib_symbol_bars(sym, cal_dates, bin_dir=bin_dir, start_date=start_date, end_date=end_date)
        if f is not None and len(f) > 0:
            frames.append(f)
    if not frames:
        raise RuntimeError("No Qlib symbol bars loaded.")
    return pl.concat(frames).sort(["trade_date", "symbol"])


# ---------------------------------------------------------------------------
# Layer 2: DoltHub official monthly CSI 1000 weights (parallel, resumable)
# ---------------------------------------------------------------------------
def _fetch_weight_month(ym: tuple[int, int], months_dir: Path, retries: int = 4) -> tuple[str, int, str | None]:
    y, m = ym
    tag = f"{y:04d}-{m:02d}"
    cache_file = months_dir / f"{tag}.parquet"
    if cache_file.exists():
        df_c = pl.read_parquet(cache_file)
        return tag, len(df_c), None

    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    s_str = f"{y:04d}-{m:02d}-01"
    e_str = f"{ny:04d}-{nm:02d}-01"
    page_size = 500
    last_err: str = "unknown"
    schema = {"trade_date": pl.Date, "symbol": pl.String, "weight_pct": pl.Float64}
    all_parsed: list[tuple[date, str, float]] = []
    offset = 0
    with httpx.Client(timeout=60.0) as client:
        while True:
            sql = (
                f"SELECT trade_date, stock_code, weight FROM ts_index_weight "
                f"WHERE index_code='{BENCHMARK_INDEX_CODE}' "
                f"AND trade_date >= '{s_str}' AND trade_date < '{e_str}' "
                f"ORDER BY trade_date, stock_code LIMIT {page_size} OFFSET {offset}"
            )
            page_rows: list[dict[str, Any]] | None = None
            for attempt in range(retries):
                try:
                    if attempt > 0:
                        time.sleep(1.5 * attempt)
                    resp = client.get(DOLTHUB_SQL_URL, params={"q": sql})
                    if resp.status_code >= 500 or resp.status_code == 429:
                        last_err = f"HTTP {resp.status_code}"
                        continue
                    payload = resp.json()
                    if payload.get("query_execution_status") != "Success":
                        last_err = str(payload.get("query_execution_message", "DoltHub error"))
                        continue
                    page_rows = payload.get("rows", [])
                    break
                except Exception as exc:
                    last_err = repr(exc)
            if page_rows is None:
                return tag, 0, last_err
            for r in page_rows:
                sym = from_tushare_code(str(r["stock_code"]))
                if sym.startswith("BJ"):
                    continue
                all_parsed.append((date.fromisoformat(str(r["trade_date"])[:10]), sym, float(r["weight"])))
            if len(page_rows) < page_size:
                break
            offset += page_size

    df_m = pl.DataFrame(all_parsed, schema=schema, orient="row") if all_parsed else pl.DataFrame(schema=schema)
    if len(df_m) > 0:
        df_m = df_m.unique(subset=["trade_date", "symbol"], keep="last").sort(["trade_date", "symbol"])
    tmp = cache_file.with_suffix(".parquet.tmp")
    df_m.write_parquet(tmp)
    tmp.replace(cache_file)
    return tag, len(df_m), None


def download_csi1000_weights(
    out_path: Path = CSI1000_WEIGHTS_PATH,
    start_ym: tuple[int, int] = (2015, 5),
    end_ym: tuple[int, int] = (2026, 12),
    max_workers: int = 2,
) -> pl.DataFrame:
    """Download official monthly CSI 1000 weights politely with per-month resumable cache.

    Always scans ``weights_months/*.parquet`` for missing months in ``[start_ym..end_ym]``
    and rebuilds ``out_path`` when any new month is fetched.
    """
    months_dir = out_path.parent / "weights_months"
    months_dir.mkdir(parents=True, exist_ok=True)

    y, m = start_ym
    ey, em = end_ym
    months: list[tuple[int, int]] = []
    while (y, m) <= (ey, em):
        months.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)

    missing = [ym for ym in months if not (months_dir / f"{ym[0]:04d}-{ym[1]:02d}.parquet").exists()]
    if not missing and out_path.exists():
        df = pl.read_parquet(out_path)
        if len(df) > 0:
            print(f"[Weights] All {len(months)}/{len(months)} months cached at {out_path} ({len(df):,} rows, {df['trade_date'].n_unique()} snapshots)", flush=True)
            return df

    t0 = time.time()
    failed: list[tuple[str, str]] = []
    if missing:
        print(f"[Weights] Fetching {len(missing)} missing/{len(months)} total months ({max_workers} threads, timeout=120s)...", flush=True)
        done = 0
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(_fetch_weight_month, ym, months_dir): ym for ym in missing}
            for fut in as_completed(futs):
                tag, cnt, err = fut.result()
                done += 1
                if err is not None:
                    failed.append((tag, err))
                    print(f"[Weights] FAIL {tag}: {err}", flush=True)
                else:
                    print(f"[Weights] OK {done}/{len(missing)} {tag}: {cnt} rows ({time.time()-t0:.1f}s)", flush=True)
    if failed:
        print(f"[Weights] Remaining failed months ({len(failed)}): {[t for t, _ in failed]}", flush=True)

    frames = []
    for ym in months:
        p = months_dir / f"{ym[0]:04d}-{ym[1]:02d}.parquet"
        if p.exists():
            f = pl.read_parquet(p)
            if len(f) > 0:
                frames.append(f)
    if not frames:
        raise RuntimeError("No CSI 1000 weights downloaded from DoltHub.")
    df = (
        pl.concat(frames)
        .unique(subset=["trade_date", "symbol"], keep="last")
        .sort(["trade_date", "symbol"])
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".parquet.tmp")
    df.write_parquet(tmp)
    tmp.replace(out_path)
    print(f"[Weights] Saved {len(df):,} rows across {df['trade_date'].n_unique()} snapshots ({len(months)-len(failed)}/{len(months)} months) in {time.time()-t0:.1f}s", flush=True)
    return df


def build_daily_benchmark_weights(
    df_panel: pl.DataFrame,
    df_weights: pl.DataFrame,
    gap_fallback_days: int = WEIGHT_FALLBACK_GAP_DAYS,
    min_snapshot_names: int = 500,
) -> tuple[pl.DataFrame, list[date]]:
    """Strictly causal daily return-drift of official CSI 1000 weights between monthly snapshots.

    Ignores partial stray snapshots with fewer than ``min_snapshot_names`` constituents.
    """
    ordered = df_panel.select(["trade_date", "symbol", "adj_close", "in_csi1000", "float_mktcap"]).sort(["symbol", "trade_date"])
    ordered = ordered.with_columns(
        (pl.col("adj_close") / pl.col("adj_close").shift(1).over("symbol") - 1.0)
        .fill_nan(0.0)
        .fill_null(0.0)
        .clip(-0.35, 0.50)
        .alias("__r__")
    ).sort(["trade_date", "symbol"])

    # Build snapshot lookup: only keep full snapshots (>= min_snapshot_names)
    snaps: dict[date, dict[str, float]] = {}
    for td, grp in df_weights.group_by("trade_date", maintain_order=True):
        if len(grp) < min_snapshot_names:
            continue
        d = td[0]
        syms = grp["symbol"].to_list()
        ws = np.asarray(grp["weight_pct"].to_numpy(), dtype=np.float64)
        ws = np.where(np.isfinite(ws) & (ws > 0.0), ws, 0.0)
        s = float(np.sum(ws))
        if s > 0.0:
            snaps[d] = {sym: float(w / s) for sym, w in zip(syms, ws)}

    all_dates = sorted(ordered["trade_date"].unique().to_list())
    snap_dates = sorted(snaps.keys())
    snap_ptr = 0

    dt_np = ordered["trade_date"].to_physical().to_numpy()
    sym_np = ordered["symbol"].to_numpy()
    r_np = ordered["__r__"].to_numpy()
    in_idx_np = ordered["in_csi1000"].fill_null(False).to_numpy().astype(bool)
    fmc_np = np.asarray(ordered["float_mktcap"].fill_null(np.nan).to_numpy(), dtype=np.float64)

    bounds = [0]
    if len(dt_np) > 1:
        bounds.extend((np.flatnonzero(dt_np[1:] != dt_np[:-1]) + 1).tolist())
    bounds.append(len(dt_np))

    out_w = np.zeros(len(dt_np), dtype=np.float64)
    cur_w: dict[str, float] = {}
    last_snap_dt: date | None = None
    fallback_dates: list[date] = []

    for bi, d in enumerate(all_dates):
        s, e = bounds[bi], bounds[bi + 1]
        if d < CSI1000_LAUNCH:
            continue

        applied_new = False
        while snap_ptr < len(snap_dates) and snap_dates[snap_ptr] <= d:
            last_snap_dt = snap_dates[snap_ptr]
            cur_w = dict(snaps[last_snap_dt])
            snap_ptr += 1
            applied_new = True

        syms_d = sym_np[s:e]
        r_d = r_np[s:e]
        in_d = in_idx_np[s:e]
        fmc_d = fmc_np[s:e]

        if last_snap_dt is None or (d - last_snap_dt).days > gap_fallback_days:
            fallback_dates.append(d)
            ok = in_d & np.isfinite(fmc_d) & (fmc_d > 0.0)
            if np.any(ok):
                tot = float(np.sum(fmc_d[ok]))
                w_vec = np.where(ok, fmc_d / tot, 0.0)
            else:
                cnt = float(np.sum(in_d))
                w_vec = np.where(in_d, 1.0 / cnt if cnt > 0 else 0.0, 0.0)
            out_w[s:e] = w_vec
            cur_w = {str(sym): float(wv) for sym, wv in zip(syms_d, w_vec) if wv > 0.0}
            continue

        if applied_new:
            w_vec = np.array([cur_w.get(str(sym), 0.0) for sym in syms_d], dtype=np.float64)
            tot = float(np.sum(w_vec))
            if tot > 0.0:
                w_vec /= tot
            out_w[s:e] = w_vec
            cur_w = {str(sym): float(wv) for sym, wv in zip(syms_d, w_vec) if wv > 0.0}
        else:
            prev_vec = np.array([cur_w.get(str(sym), 0.0) for sym in syms_d], dtype=np.float64)
            drifted = prev_vec * np.maximum(0.0, 1.0 + r_d)
            tot = float(np.sum(drifted))
            w_vec = (drifted / tot) if tot > 0.0 else prev_vec
            out_w[s:e] = w_vec
            cur_w = {str(sym): float(wv) for sym, wv in zip(syms_d, w_vec) if wv > 0.0}

    return ordered.select(["trade_date", "symbol"]).with_columns(
        pl.Series("bench_weight", out_w, dtype=pl.Float64)
    ), fallback_dates


# ---------------------------------------------------------------------------
# Layer 3: Hang-proof chunked BaoStock daily & quarterly PIT industry fetch
# ---------------------------------------------------------------------------
def _safe_float(val: str) -> float | None:
    if val is None or val == "":
        return None
    try:
        x = float(val)
        return x if np.isfinite(x) else None
    except ValueError:
        return None


def _safe_int(val: str) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(float(val))
    except ValueError:
        return None


_BAO_DAILY_CHUNKS: tuple[tuple[str, str], ...] = (
    ("2014-01-01", "2017-12-31"),
    ("2018-01-01", "2021-12-31"),
    ("2022-01-01", "2026-12-25"),
)


def _bao_reconnect(bs: Any) -> None:
    try:
        bs.logout()
    except Exception:
        pass
    time.sleep(0.5)
    signal.alarm(15)
    try:
        bs.login()
    finally:
        signal.alarm(0)


def _bao_daily_worker(args: tuple[int, list[str], str]) -> tuple[int, int, list[str]]:
    import baostock as bs

    worker_id, symbols, out_dir_s = args
    out_dir = Path(out_dir_s)
    fields = "date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus,pctChg,peTTM,pbMRQ,psTTM,pcfNcfTTM,isST"
    schema = {
        "trade_date": pl.Date,
        "symbol": pl.String,
        "raw_open": pl.Float64,
        "raw_high": pl.Float64,
        "raw_low": pl.Float64,
        "raw_close": pl.Float64,
        "raw_preclose": pl.Float64,
        "volume": pl.Float64,
        "amount_rmb": pl.Float64,
        "turn": pl.Float64,
        "tradestatus": pl.Int8,
        "pct_chg": pl.Float64,
        "pe_ttm": pl.Float64,
        "pb_mrq": pl.Float64,
        "ps_ttm": pl.Float64,
        "pcf_ncf_ttm": pl.Float64,
        "is_st": pl.Int8,
    }
    signal.signal(signal.SIGALRM, _alarm_handler)

    ok_cnt = 0
    fail_syms: list[str] = []
    t0 = time.time()

    try:
        signal.alarm(15)
        lg = bs.login()
        signal.alarm(0)
        if lg.error_code != "0":
            return 0, len(symbols), list(symbols)
    except Exception:
        signal.alarm(0)
        return 0, len(symbols), list(symbols)

    try:
        for idx, sym in enumerate(symbols, start=1):
            out_file = out_dir / f"{sym}.parquet"
            if out_file.exists():
                ok_cnt += 1
                continue
            bao_code = to_baostock_code(sym)
            all_rows: list[tuple[Any, ...]] = []
            sym_ok = True
            for cs, ce in _BAO_DAILY_CHUNKS:
                chunk_ok = False
                for attempt in range(3):
                    try:
                        signal.alarm(20)
                        rs = bs.query_history_k_data_plus(
                            bao_code,
                            fields,
                            start_date=cs,
                            end_date=ce,
                            frequency="d",
                            adjustflag="3",
                        )
                        if rs.error_code != "0":
                            signal.alarm(0)
                            _bao_reconnect(bs)
                            continue
                        c_rows: list[tuple[Any, ...]] = []
                        while rs.next():
                            r = rs.get_row_data()
                            c_rows.append((
                                date.fromisoformat(r[0]),
                                sym,
                                _safe_float(r[2]),
                                _safe_float(r[3]),
                                _safe_float(r[4]),
                                _safe_float(r[5]),
                                _safe_float(r[6]),
                                _safe_float(r[7]),
                                _safe_float(r[8]),
                                _safe_float(r[9]),
                                _safe_int(r[10]),
                                _safe_float(r[11]),
                                _safe_float(r[12]),
                                _safe_float(r[13]),
                                _safe_float(r[14]),
                                _safe_float(r[15]),
                                _safe_int(r[16]),
                            ))
                        signal.alarm(0)
                        all_rows.extend(c_rows)
                        chunk_ok = True
                        break
                    except Exception:
                        signal.alarm(0)
                        try:
                            _bao_reconnect(bs)
                        except Exception:
                            time.sleep(1.0 * (attempt + 1))
                if not chunk_ok:
                    sym_ok = False
                    break
            if sym_ok:
                df = pl.DataFrame(all_rows, schema=schema, orient="row") if all_rows else pl.DataFrame(schema=schema)
                if len(df) > 0:
                    df = df.unique(subset=["trade_date", "symbol"], keep="last").sort("trade_date")
                tmp = out_file.with_suffix(".parquet.tmp")
                df.write_parquet(tmp)
                tmp.replace(out_file)
                ok_cnt += 1
            else:
                fail_syms.append(sym)
            if idx % 100 == 0 or idx == len(symbols):
                print(
                    f"[BaoStock w{worker_id}] {idx}/{len(symbols)} (ok={ok_cnt}, fail={len(fail_syms)}, "
                    f"elapsed={time.time()-t0:.1f}s)",
                    flush=True,
                )
    finally:
        signal.alarm(0)
        try:
            bs.logout()
        except Exception:
            pass
    return ok_cnt, len(fail_syms), fail_syms


def download_baostock_daily(
    symbols: list[str],
    out_dir: Path = BAO_DAILY_DIR,
    start_date: date = WARMUP_START,
    end_date: date = FETCH_END_DATE,
    n_workers: int = 6,
) -> list[str]:
    """Resumable parallel BaoStock chunked unadjusted daily fetch with SIGALRM timeout guards."""
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [s for s in symbols if not s.startswith("BJ") and not (out_dir / f"{s}.parquet").exists()]
    if not todo:
        print(f"[BaoStock Daily] All {len(symbols)} symbols cached.", flush=True)
        return []
    print(f"[BaoStock Daily] Fetching {len(todo)}/{len(symbols)} symbols (3y chunks, 20s alarm, {n_workers} workers)...", flush=True)
    t0 = time.time()
    chunks = [todo[i::n_workers] for i in range(n_workers) if todo[i::n_workers]]
    args = [(wid, ch, str(out_dir)) for wid, ch in enumerate(chunks)]
    failed: list[str] = []
    ok_total = 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=len(chunks)) as pool:
        for ok_c, fail_c, fsyms in pool.imap_unordered(_bao_daily_worker, args):
            ok_total += ok_c
            failed.extend(fsyms)
    print(f"[BaoStock Daily] Finished: ok={ok_total}, failed={len(failed)}, elapsed={time.time()-t0:.1f}s", flush=True)
    return failed


def _bao_industry_worker(dates_s: list[str]) -> list[tuple[date, str, str]]:
    import baostock as bs

    signal.signal(signal.SIGALRM, _alarm_handler)
    rows: list[tuple[date, str, str]] = []
    try:
        signal.alarm(15)
        lg = bs.login()
        signal.alarm(0)
        if lg.error_code != "0":
            return rows
    except Exception:
        signal.alarm(0)
        return rows
    try:
        for ds in dates_s:
            for attempt in range(3):
                try:
                    signal.alarm(60)
                    rs = bs.query_stock_industry(date=ds)
                    if rs.error_code != "0":
                        signal.alarm(0)
                        _bao_reconnect(bs)
                        continue
                    q_dt = date.fromisoformat(ds)
                    q_rows: list[tuple[date, str, str]] = []
                    while rs.next():
                        r = rs.get_row_data()
                        if len(r) >= 4 and r[1] and r[3]:
                            sym = from_baostock_code(r[1])
                            if not sym.startswith("BJ"):
                                q_rows.append((q_dt, sym, r[3]))
                    signal.alarm(0)
                    rows.extend(q_rows)
                    break
                except Exception:
                    signal.alarm(0)
                    try:
                        _bao_reconnect(bs)
                    except Exception:
                        time.sleep(1.0)
    finally:
        signal.alarm(0)
        try:
            bs.logout()
        except Exception:
            pass
    return rows


def download_baostock_pit_industry(
    cal_dates: list[date],
    out_path: Path = BAO_INDUSTRY_PATH,
    start_date: date = WARMUP_START,
    end_date: date = FETCH_END_DATE,
    n_workers: int = 6,
) -> pl.DataFrame:
    """Fetch quarterly PIT CSRC industry classifications via BaoStock."""
    if out_path.exists():
        df = pl.read_parquet(out_path)
        if len(df) > 0:
            print(f"[BaoStock Industry] Using cached {out_path} ({len(df):,} rows)", flush=True)
            return df

    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen_q: set[tuple[int, int]] = set()
    q_dates: list[str] = []
    for d in cal_dates:
        if d < start_date or d > end_date:
            continue
        q = (d.year, (d.month - 1) // 3 + 1)
        if q not in seen_q:
            seen_q.add(q)
            q_dates.append(d.isoformat())

    print(f"[BaoStock Industry] Fetching {len(q_dates)} quarterly PIT snapshots ({n_workers} workers, 60s alarm)...", flush=True)
    t0 = time.time()
    chunks = [q_dates[i::n_workers] for i in range(n_workers) if q_dates[i::n_workers]]
    all_rows: list[tuple[date, str, str]] = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=len(chunks)) as pool:
        for res in pool.imap_unordered(_bao_industry_worker, chunks):
            all_rows.extend(res)
    if not all_rows:
        raise RuntimeError("No BaoStock PIT industry rows fetched.")
    df = (
        pl.DataFrame(all_rows, schema=["effective_date", "symbol", "industry_code"], orient="row")
        .unique(subset=["effective_date", "symbol"], keep="last")
        .sort(["symbol", "effective_date"])
    )
    df.write_parquet(out_path)
    print(f"[BaoStock Industry] Saved {len(df):,} rows across {df['effective_date'].n_unique()} dates ({time.time()-t0:.1f}s)", flush=True)
    return df


def build_csi1000_tr_benchmark(
    df_panel: pl.DataFrame,
    df_bench_price: pl.DataFrame,
    min_weight_cov: float = 0.5,
) -> pl.DataFrame:
    """Build strictly causal cap-weighted CSI 1000 Total Return benchmark from lagged T-1 weights."""
    ordered = (
        df_panel.select(["trade_date", "symbol", "adj_close", "in_csi1000", "bench_weight", "tradestatus"])
        .sort(["symbol", "trade_date"])
        .with_columns(
            pl.col("adj_close").shift(1).over("symbol").alias("__prev_ac__"),
            pl.col("bench_weight").shift(1).over("symbol").fill_null(0.0).alias("__w_prev__"),
            pl.col("in_csi1000").shift(1).over("symbol").fill_null(False).alias("__in_prev__"),
        )
        .with_columns(
            pl.when(
                pl.col("__in_prev__")
                & (pl.col("__w_prev__") > 0.0)
                & pl.col("__prev_ac__").is_not_null()
                & (pl.col("__prev_ac__") > 0.0)
                & pl.col("adj_close").is_not_null()
                & (pl.col("adj_close") > 0.0)
                & (pl.col("tradestatus").fill_null(0) == 1)
            )
            .then(pl.col("adj_close") / pl.col("__prev_ac__") - 1.0)
            .otherwise(0.0)
            .clip(-0.35, 0.50)
            .alias("__r_tr__"),
            pl.when(pl.col("__in_prev__") & (pl.col("__w_prev__") > 0.0))
            .then(pl.col("__w_prev__"))
            .otherwise(0.0)
            .alias("__w_eff__"),
        )
    )
    tr_daily = (
        ordered.group_by("trade_date")
        .agg(
            (pl.col("__w_eff__") * pl.col("__r_tr__")).sum().alias("__wr_sum__"),
            pl.col("__w_eff__").sum().alias("__w_sum__"),
        )
        .with_columns(
            pl.when(pl.col("__w_sum__") > float(min_weight_cov))
            .then(pl.col("__wr_sum__") / pl.col("__w_sum__"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("bench_ret_tr")
        )
        .select(["trade_date", "bench_ret_tr"])
        .sort("trade_date")
    )
    return (
        df_bench_price.sort("trade_date")
        .join(tr_daily, on="trade_date", how="left")
        .with_columns(
            pl.col("bench_ret_qlib").alias("bench_ret_price"),
            pl.coalesce([pl.col("bench_ret_tr"), pl.col("bench_ret_qlib")]).alias("bench_ret"),
        )
    )


# ---------------------------------------------------------------------------
# Panel merge (3 layers -> data/cn/cache/cn_daily_raw_2014_2026.parquet)
# ---------------------------------------------------------------------------
def build_raw_cn_panel(
    bin_dir: Path = QLIB_BIN_DIR,
    bao_daily_dir: Path = BAO_DAILY_DIR,
    bao_ind_path: Path = BAO_INDUSTRY_PATH,
    weights_path: Path = CSI1000_WEIGHTS_PATH,
    out_panel_path: Path = RAW_PANEL_PATH,
    out_bench_path: Path = BENCHMARK_PATH,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    """Build v1.0 survivorship-free panel purely from Qlib binary + DoltHub CSI1000 weights.

    Performs read-only offline cross-source check against any locally cached BaoStock daily
    parquets (zero network calls) to verify Qlib ``amount`` units and raw close fidelity.
    """
    inst = read_qlib_instruments(bin_dir / "instruments" / "csi1000.txt").filter(~pl.col("symbol").str.starts_with("BJ"))
    target_syms = sorted(set(inst["symbol"].to_list()) | set(CANARY_DELISTED))
    cal_dates = read_qlib_calendar(bin_dir)

    print(f"[Merge] Reading Qlib binary bars for {len(target_syms)} symbols...", flush=True)
    df_qlib = read_qlib_panel(target_syms, bin_dir=bin_dir, start_date=WARMUP_START, end_date=FETCH_END_DATE)

    # Benchmark SH000852 strictly from Qlib binary
    df_b_qlib = read_qlib_symbol_bars(BENCHMARK_SYMBOL, cal_dates, bin_dir=bin_dir, start_date=WARMUP_START, end_date=FETCH_END_DATE)
    if df_b_qlib is None:
        raise RuntimeError(f"Missing {BENCHMARK_SYMBOL} in Qlib binary.")
    df_bench = (
        df_b_qlib.select(["trade_date", "adj_open", "adj_close", "qlib_amount"])
        .rename({"adj_open": "qlib_open", "adj_close": "qlib_close"})
        .sort("trade_date")
        .with_columns(
            (pl.col("qlib_close") / pl.col("qlib_close").shift(1) - 1.0).alias("bench_ret_qlib")
        )
        .with_columns(pl.col("bench_ret_qlib").alias("bench_ret"))
    )

    # Read-only offline cross-source check against cached BaoStock parquet files (zero network calls)
    med_amt_ratio = float("nan")
    bao_med_close_diff = float("nan")
    bao_p99_close_diff = float("nan")
    bao_n_syms = 0
    bao_n_rows = 0
    qlib_amt_scale = 1.0
    if bao_daily_dir.is_dir():
        cached_files = sorted(p for p in bao_daily_dir.glob("*.parquet") if p.stem != BENCHMARK_SYMBOL)
        if cached_files:
            bao_frames = []
            for p in cached_files:
                f = pl.read_parquet(p)
                if len(f) > 0:
                    bao_frames.append(f.select(["trade_date", "symbol", "raw_close", "amount_rmb", "tradestatus"]))
            if bao_frames:
                df_bao_chk = pl.concat(bao_frames)
                bao_n_syms = int(df_bao_chk["symbol"].n_unique())
                chk = df_qlib.select(["trade_date", "symbol", "adj_close", "factor", "qlib_amount"]).join(
                    df_bao_chk, on=["trade_date", "symbol"], how="inner"
                ).filter(
                    pl.col("factor").is_not_null() & (pl.col("factor") > 0.0)
                    & pl.col("raw_close").is_not_null() & (pl.col("raw_close") > 0.0)
                    & (pl.col("tradestatus").fill_null(0) == 1)
                )
                bao_n_rows = len(chk)
                if bao_n_rows > 0:
                    diff_s = ((chk["adj_close"] / chk["factor"] - chk["raw_close"]).abs() / chk["raw_close"])
                    bao_med_close_diff = float(diff_s.median())
                    bao_p99_close_diff = float(diff_s.quantile(0.99))
                    amt_c = chk.filter(
                        pl.col("amount_rmb").is_not_null() & (pl.col("amount_rmb") > 0.0)
                        & pl.col("qlib_amount").is_not_null() & (pl.col("qlib_amount") > 0.0)
                    ).select((pl.col("amount_rmb") / pl.col("qlib_amount")).alias("ratio"))
                    if len(amt_c) > 0:
                        med_amt_ratio = float(amt_c["ratio"].median())
                        if 500.0 <= med_amt_ratio <= 2000.0:
                            qlib_amt_scale = 1000.0
                            print(f"[Merge] Offline BaoStock check ({bao_n_syms} syms): amount ratio={med_amt_ratio:.2f} -> scaling Qlib amount x1000", flush=True)
                        else:
                            print(f"[Merge] Offline BaoStock check ({bao_n_syms} syms): amount ratio={med_amt_ratio:.3f} (scale x1)", flush=True)
                    print(f"[Merge] Offline BaoStock close rel diff: median={bao_med_close_diff:.2e}, p99={bao_p99_close_diff:.2e} ({bao_n_rows:,} rows)", flush=True)

    # Reconstruct unadjusted raw prices, volume, amount_rmb, tradestatus, is_st strictly from Qlib
    has_fac = pl.col("factor").is_not_null() & (pl.col("factor") > 0.0)
    merged = df_qlib.sort(["symbol", "trade_date"]).with_columns(
        pl.when(has_fac).then(pl.col("adj_open") / pl.col("factor")).otherwise(pl.col("adj_open")).alias("raw_open"),
        pl.when(has_fac).then(pl.col("adj_high") / pl.col("factor")).otherwise(pl.col("adj_high")).alias("raw_high"),
        pl.when(has_fac).then(pl.col("adj_low") / pl.col("factor")).otherwise(pl.col("adj_low")).alias("raw_low"),
        pl.when(has_fac).then(pl.col("adj_close") / pl.col("factor")).otherwise(pl.col("adj_close")).alias("raw_close"),
        pl.col("qlib_volume").alias("volume"),
        (pl.col("qlib_amount") * qlib_amt_scale).alias("amount_rmb"),
    ).with_columns(
        pl.when(
            has_fac
            & pl.col("adj_close").shift(1).over("symbol").is_not_null()
            & (pl.col("adj_close").shift(1).over("symbol") > 0.0)
        )
        .then(pl.col("adj_close").shift(1).over("symbol") / pl.col("factor"))
        .otherwise(pl.col("raw_close").shift(1).over("symbol"))
        .alias("raw_preclose"),
        pl.when(
            pl.col("volume").is_not_null() & (pl.col("volume") > 0.0)
            & pl.col("amount_rmb").is_not_null() & (pl.col("amount_rmb") > 0.0)
        )
        .then(pl.lit(1, dtype=pl.Int8))
        .otherwise(pl.lit(0, dtype=pl.Int8))
        .alias("tradestatus"),
        pl.lit(0, dtype=pl.Int8).alias("is_st"),
        pl.lit(None, dtype=pl.Float64).alias("float_mktcap"),
        pl.lit("UNKNOWN").alias("industry_l1"),
    )

    # Mark PIT in_csi1000 from official intervals (skip stray pre-CSI1000_LAUNCH intervals)
    inst_sorted = inst.filter(pl.col("end_date") >= pl.lit(CSI1000_LAUNCH)).sort(["symbol", "start_date", "end_date"])
    merged_idx = merged.select(["trade_date", "symbol"]).join(inst_sorted, on="symbol", how="left")
    in_flag = (
        pl.col("start_date").is_not_null()
        & (pl.col("trade_date") >= pl.col("start_date"))
        & (pl.col("trade_date") <= pl.col("end_date"))
        & (pl.col("trade_date") >= pl.lit(CSI1000_LAUNCH))
    )
    in_tbl = merged_idx.group_by(["trade_date", "symbol"]).agg(in_flag.any().alias("in_csi1000"))
    merged = merged.join(in_tbl, on=["trade_date", "symbol"], how="left").with_columns(
        pl.col("in_csi1000").fill_null(False)
    )

    # Attach causal drifted benchmark weights (official CSI 1000 weights; equal-weight fallback if gap > 45d)
    df_weights = pl.read_parquet(weights_path)
    df_bw, fallback_dates = build_daily_benchmark_weights(merged, df_weights)
    merged = merged.join(df_bw, on=["trade_date", "symbol"], how="left").with_columns(
        pl.col("bench_weight").fill_null(0.0)
    )

    # Causal PIT size proxy (bench_weight forward-filled) & relative turnover proxy
    idx_amt_tbl = (
        merged.filter(pl.col("in_csi1000") & (pl.col("tradestatus") == 1) & pl.col("amount_rmb").is_not_null() & (pl.col("amount_rmb") > 0.0))
        .group_by("trade_date")
        .agg(pl.col("amount_rmb").sum().alias("__idx_amt__"))
    )
    merged = (
        merged.join(idx_amt_tbl, on="trade_date", how="left")
        .sort(["symbol", "trade_date"])
        .with_columns(
            pl.when(pl.col("bench_weight") > 0.0)
            .then(pl.col("bench_weight"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .forward_fill()
            .over("symbol")
            .alias("float_mktcap"),
            pl.when(
                (pl.col("bench_weight") > 0.0)
                & (pl.col("tradestatus") == 1)
                & pl.col("amount_rmb").is_not_null()
                & (pl.col("amount_rmb") > 0.0)
                & pl.col("__idx_amt__").is_not_null()
                & (pl.col("__idx_amt__") > 0.0)
            )
            .then((pl.col("amount_rmb") / pl.col("__idx_amt__")) / pl.col("bench_weight"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("turn"),
        )
        .drop("__idx_amt__")
        .sort(["trade_date", "symbol"])
    )

    # Upgrade benchmark to strictly causal cap-weighted CSI 1000 Total Return (preserve SH000852 price return)
    df_bench = build_csi1000_tr_benchmark(merged, df_bench)

    out_panel_path.parent.mkdir(parents=True, exist_ok=True)
    merged.write_parquet(out_panel_path)
    df_bench.write_parquet(out_bench_path)

    meta = {
        "n_rows": len(merged),
        "n_symbols": int(merged["symbol"].n_unique()),
        "n_fallback_weight_dates": len(fallback_dates),
        "fallback_sample": [str(d) for d in fallback_dates[:5]],
        "med_amt_ratio": med_amt_ratio,
        "qlib_amt_scale": qlib_amt_scale,
        "bao_n_syms": bao_n_syms,
        "bao_n_rows": bao_n_rows,
        "bao_med_close_diff": bao_med_close_diff,
        "bao_p99_close_diff": bao_p99_close_diff,
    }
    print(f"[Merge] Saved {out_panel_path} ({meta['n_rows']:,} rows, {meta['n_symbols']} syms)", flush=True)
    return merged, df_bench, meta
