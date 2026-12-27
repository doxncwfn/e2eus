"""Zero-token Phase 2.1 ingestion & offline limit audit for src/cn v2.0a (CryUshio + dwjoeikr)."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import polars as pl

from cn.config import (
    CACHE_DIR,
    CANARY_DELISTED,
    CRYUSHIO_HF_BASE,
    CSI1000_WEIGHTS_PATH,
    DOLTHUB_SQL_URL,
    DWJOEIKR_HF_API,
    DWJOEIKR_HF_BASE,
    INTRADAY_5M_PATH,
    INTRADAY_FEATURES,
    INTRADAY_MANIFEST_PATH,
    QLIB_BIN_DIR,
    RAW_PANEL_PATH,
    STOCK_BASIC_PATH,
    VALUATION_PIT_PATH,
    WARMUP_START,
)
from cn.data.ingest import read_qlib_instruments
from cn.data.intraday import add_intraday_causal_ma5, aggregate_1m_to_daily_5m_features
from cn.data.universe import compute_price_limits

OVERLAP_CUTOFF = date(2026, 8, 1)
SHARD_RANGE_RE = re.compile(r"^((?:SH|SZ)\d{6})-((?:SH|SZ)\d{6})\.parquet$")


def _stream_download(url: str, dest: Path, timeout: float = 180.0, retries: int = 3) -> int:
    """Stream-download a URL to ``dest`` atomically with retry/backoff; returns bytes written."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            n_bytes = 0
            with httpx.stream(
                "GET",
                url,
                timeout=httpx.Timeout(connect=20.0, read=timeout, write=30.0, pool=30.0),
                follow_redirects=True,
                headers={"User-Agent": "e2eus-cn-v2/1.0"},
            ) as resp:
                resp.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
                            n_bytes += len(chunk)
            tmp.replace(dest)
            return n_bytes
        except Exception as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed downloading {url} after {retries} attempts: {last_err}")


def get_target_symbols() -> tuple[set[str], set[str]]:
    """Return ``(csi1000_union, target_with_canaries)`` from DoltHub weights AND Qlib csi1000.txt (excl. BJ*)."""
    w = pl.read_parquet(CSI1000_WEIGHTS_PATH, columns=["symbol"])
    csi_w = {s.upper() for s in w["symbol"].unique().to_list() if not s.upper().startswith("BJ")}
    csi_q: set[str] = set()
    q_inst_path = QLIB_BIN_DIR / "instruments" / "csi1000.txt"
    if q_inst_path.exists():
        inst = read_qlib_instruments(q_inst_path)
        csi_q = {s.upper() for s in inst["symbol"].unique().to_list() if not s.upper().startswith("BJ")}
    csi_union = csi_w | csi_q
    target = csi_union | set(CANARY_DELISTED)
    return csi_union, target


def _infer_symbol_expr(ex_map: dict[str, str]) -> pl.Expr:
    code = pl.col("stock_code").cast(pl.String).str.zfill(6)
    ex = code.replace_strict(ex_map, default=None)
    fallback = (
        pl.when(code.str.starts_with("6"))
        .then(pl.lit("SH"))
        .otherwise(pl.lit("SZ"))
    )
    return (pl.coalesce([ex, fallback]) + code).alias("symbol")


# ---------------------------------------------------------------------------
# Layer 3: CryUshio/ashare-market-base (is_st, circ_mv, turn ONLY)
# ---------------------------------------------------------------------------
def ingest_cryushio_valuation(
    csi_union: set[str],
    target_symbols: set[str],
    force: bool = False,
) -> dict[str, Any]:
    """Download CryUshio stock_basic + valuation.parquet, filter to CSI1000+canaries, drop pe/pb/ps."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. stock_basic.parquet (0.09 MB)
    if force or not STOCK_BASIC_PATH.exists():
        print("[CryUshio] Downloading base/stock_basic.parquet...", flush=True)
        _stream_download(f"{CRYUSHIO_HF_BASE}/base/stock_basic.parquet", STOCK_BASIC_PATH, timeout=60.0)
    sb = pl.read_parquet(STOCK_BASIC_PATH)
    ex_map: dict[str, str] = {}
    for row in sb.select(["stock_code", "exchange"]).iter_rows():
        code, ex = str(row[0]).zfill(6), str(row[1]).upper()
        if ex in {"SH", "SZ"}:
            ex_map[code] = ex

    # 2. valuation.parquet (317 MB) -> stream to temp file, filter, drop temp immediately
    bytes_dl = 0
    if force or not VALUATION_PIT_PATH.exists():
        target_codes = sorted({s[2:] for s in target_symbols})
        with tempfile.TemporaryDirectory(dir=CACHE_DIR, prefix="_cryu_") as td:
            tmp_val = Path(td) / "valuation.parquet"
            print("[CryUshio] Streaming base/valuation.parquet (~317 MB)...", flush=True)
            bytes_dl = _stream_download(f"{CRYUSHIO_HF_BASE}/base/valuation.parquet", tmp_val, timeout=300.0)
            df_val = (
                pl.scan_parquet(tmp_val)
                .select(["stock_code", "date", "turn", "is_st", "circ_mv"])
                .with_columns(
                    pl.col("stock_code").cast(pl.String).str.zfill(6),
                    pl.col("date").cast(pl.Date).alias("trade_date"),
                )
                .filter(
                    pl.col("stock_code").is_in(target_codes)
                    & (pl.col("trade_date") >= pl.lit(WARMUP_START))
                )
                .with_columns(_infer_symbol_expr(ex_map))
                .filter(pl.col("symbol").is_in(sorted(target_symbols)))
                .select([
                    pl.col("symbol"),
                    pl.col("trade_date"),
                    pl.col("is_st").fill_null(False).cast(pl.Int8).alias("is_st"),
                    pl.col("circ_mv").cast(pl.Float64).alias("circ_mv"),
                    (pl.col("turn").cast(pl.Float64) / 100.0).alias("turn"),
                ])
                .unique(subset=["symbol", "trade_date"], keep="last")
                .sort(["symbol", "trade_date"])
                .collect()
            )
        # Drop BJ just in case
        df_val = df_val.filter(~pl.col("symbol").str.starts_with("BJ"))
        df_val.write_parquet(VALUATION_PIT_PATH, compression="zstd")
    else:
        print(f"[CryUshio] Using cached {VALUATION_PIT_PATH}", flush=True)
        df_val = pl.read_parquet(VALUATION_PIT_PATH)

    # Audit stats
    syms = set(df_val["symbol"].unique().to_list())
    csi_hit = len(csi_union & syms)
    csi_missing = sorted(csi_union - syms)
    canaries: dict[str, dict[str, Any]] = {}
    for c in CANARY_DELISTED:
        sub = df_val.filter(pl.col("symbol") == c)
        canaries[c] = {
            "present": len(sub) > 0,
            "rows": int(len(sub)),
            "min_date": str(sub["trade_date"].min()) if len(sub) > 0 else None,
            "max_date": str(sub["trade_date"].max()) if len(sub) > 0 else None,
            "st_days": int(sub["is_st"].sum()) if len(sub) > 0 else 0,
        }

    # Check how many Qlib CSI1000 rows exceed CryUshio max_date (e.g. 2026-12-21 carry-forward)
    val_max = df_val["trade_date"].max()
    qlib_tail_rows = 0
    qlib_tail_dates: list[str] = []
    if RAW_PANEL_PATH.exists() and val_max is not None:
        tail = (
            pl.scan_parquet(RAW_PANEL_PATH)
            .filter((pl.col("trade_date") > pl.lit(val_max)) & pl.col("in_csi1000"))
            .select(["trade_date", "symbol"])
            .collect()
        )
        qlib_tail_rows = int(len(tail))
        qlib_tail_dates = sorted(str(d) for d in tail["trade_date"].unique().to_list())

    audit = {
        "path": str(VALUATION_PIT_PATH),
        "file_mb": round(VALUATION_PIT_PATH.stat().st_size / 1e6, 2),
        "downloaded_mb": round(bytes_dl / 1e6, 2),
        "rows": int(len(df_val)),
        "unique_symbols": int(len(syms)),
        "csi1000_hit": csi_hit,
        "csi1000_total": len(csi_union),
        "csi1000_pct": round(100.0 * csi_hit / max(1, len(csi_union)), 3),
        "csi1000_missing": csi_missing,
        "bj_count": int(df_val.filter(pl.col("symbol").str.starts_with("BJ")).height),
        "min_date": str(df_val["trade_date"].min()),
        "max_date": str(val_max),
        "st_stock_days": int(df_val["is_st"].sum()),
        "null_counts": {c: int(df_val[c].null_count()) for c in df_val.columns},
        "turn_median": float(df_val["turn"].median()) if df_val["turn"].drop_nulls().len() > 0 else None,
        "circ_mv_nonpos": int(df_val.filter(pl.col("circ_mv").is_not_null() & (pl.col("circ_mv") <= 0.0)).height),
        "carry_forward_dates": qlib_tail_dates,
        "carry_forward_rows": qlib_tail_rows,
        "canaries": canaries,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"[CryUshio] Done in {audit['elapsed_s']}s: {audit['rows']:,} rows, "
        f"{audit['csi1000_hit']}/{audit['csi1000_total']} CSI1000 ({audit['csi1000_pct']}%), "
        f"ST days={audit['st_stock_days']:,}, cache={audit['file_mb']} MB",
        flush=True,
    )
    return audit


# ---------------------------------------------------------------------------
# Layer 5: dwjoeikr/cn-ashare-1min streaming ingest -> compact 5m daily cache
# ---------------------------------------------------------------------------
def _list_hf_dir(client: httpx.Client, rel_dir: str) -> list[dict[str, Any]]:
    r = client.get(f"{DWJOEIKR_HF_API}/{rel_dir}", timeout=30.0)
    r.raise_for_status()
    return [x for x in r.json() if x.get("type") == "file" and x["path"].endswith(".parquet")]


def _shard_intersects_targets(rel_path: str, sorted_targets: list[str]) -> bool:
    name = rel_path.split("/")[-1]
    m = SHARD_RANGE_RE.match(name)
    if not m:
        return True
    lo, hi = m.group(1), m.group(2)
    return any(lo <= s <= hi for s in sorted_targets)


def _process_history_shard(
    rel_path: str,
    size_bytes: int,
    target_list: list[str],
    parts_dir: Path,
) -> dict[str, Any]:
    safe_name = rel_path.replace("/", "__")
    out_daily = parts_dir / f"hist__{safe_name}"
    out_ovlp = parts_dir / f"ovlp_hist__{safe_name}"

    with tempfile.TemporaryDirectory(dir=parts_dir, prefix="_tmp_") as td:
        tmp_path = Path(td) / "shard.parquet"
        dl_bytes = _stream_download(f"{DWJOEIKR_HF_BASE}/{rel_path}", tmp_path, timeout=240.0)
        try:
            df = (
                pl.scan_parquet(tmp_path)
                .filter(
                    pl.col("symbol").is_in(target_list)
                    & (pl.col("date") >= pl.lit(WARMUP_START))
                )
                .select(["symbol", "date", "minute", "open", "high", "low", "close", "shares", "value_fen", "flags"])
                .collect()
            )
        finally:
            tmp_path.unlink(missing_ok=True)

    if len(df) == 0:
        pl.DataFrame(schema={"symbol": pl.String, "trade_date": pl.Date, "n_5m_bars": pl.Int16}).write_parquet(out_daily)
        return {"path": rel_path, "dl_bytes": dl_bytes, "raw_rows": 0, "daily_rows": 0, "ovlp_rows": 0, "status": "empty"}

    df_pre = df.filter(pl.col("date") < pl.lit(OVERLAP_CUTOFF))
    df_ovlp = df.filter(pl.col("date") >= pl.lit(OVERLAP_CUTOFF))

    daily_pre = aggregate_1m_to_daily_5m_features(df_pre)
    daily_pre.write_parquet(out_daily, compression="zstd")

    ovlp_rows = len(df_ovlp)
    if ovlp_rows > 0:
        df_ovlp.write_parquet(out_ovlp, compression="zstd")

    return {
        "path": rel_path,
        "size_bytes": size_bytes,
        "dl_bytes": dl_bytes,
        "raw_rows": int(len(df)),
        "daily_rows": int(len(daily_pre)),
        "ovlp_rows": int(ovlp_rows),
        "status": "ok",
    }


def _process_recent_or_repair(
    kind: str,
    rel_path: str,
    target_list: list[str],
    parts_dir: Path,
) -> dict[str, Any]:
    safe_name = rel_path.replace("/", "__")
    is_raw_defer = kind == "recent" and any(tag in rel_path for tag in ("202608.parquet", "202612.parquet", "20261221-Q.parquet"))
    out_path = parts_dir / f"{'raw_' if is_raw_defer else ''}{kind}__{safe_name}"

    with tempfile.TemporaryDirectory(dir=parts_dir, prefix="_tmp_") as td:
        tmp_path = Path(td) / "shard.parquet"
        dl_bytes = _stream_download(f"{DWJOEIKR_HF_BASE}/{rel_path}", tmp_path, timeout=240.0)
        try:
            df = (
                pl.scan_parquet(tmp_path)
                .filter(
                    pl.col("symbol").is_in(target_list)
                    & (pl.col("date") >= pl.lit(WARMUP_START))
                )
                .select(["symbol", "date", "minute", "open", "high", "low", "close", "shares", "value_fen", "flags"])
                .collect()
            )
        finally:
            tmp_path.unlink(missing_ok=True)

    if is_raw_defer:
        if len(df) > 0:
            df.write_parquet(out_path, compression="zstd")
        return {"path": rel_path, "dl_bytes": dl_bytes, "raw_rows": int(len(df)), "daily_rows": 0, "status": "raw_deferred"}

    daily = aggregate_1m_to_daily_5m_features(df)
    daily.write_parquet(out_path, compression="zstd")
    return {"path": rel_path, "dl_bytes": dl_bytes, "raw_rows": int(len(df)), "daily_rows": int(len(daily)), "status": "ok"}


def _dedup_raw_1m(dfs: list[pl.DataFrame]) -> pl.DataFrame:
    """Concatenate ordered raw 1m DataFrames (earlier items have higher priority) and dedup on (symbol, date, minute)."""
    non_empty = [d for d in dfs if len(d) > 0]
    if not non_empty:
        return pl.DataFrame()
    tagged = [d.with_columns(pl.lit(i, dtype=pl.Int32).alias("__prio__")) for i, d in enumerate(non_empty)]
    merged = pl.concat(tagged, how="vertical_relaxed")
    return (
        merged.sort(["symbol", "date", "minute", "__prio__"])
        .unique(subset=["symbol", "date", "minute"], keep="first")
        .drop("__prio__")
    )


def ingest_dwjoeikr_intraday(
    csi_union: set[str],
    target_symbols: set[str],
    max_workers: int = 4,
    force: bool = False,
) -> dict[str, Any]:
    """Stream dwjoeikr SH/SZ 1m shards one-by-one, drop raw immediately, save compact 15-feature 5m daily cache."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if INTRADAY_5M_PATH.exists() and not force:
        print(f"[dwjoeikr] Using cached {INTRADAY_5M_PATH}", flush=True)
        df_final = pl.read_parquet(INTRADAY_5M_PATH)
        manifest = json.loads(INTRADAY_MANIFEST_PATH.read_text(encoding="utf-8")) if INTRADAY_MANIFEST_PATH.exists() else {}
        return _build_intraday_audit(df_final, csi_union, manifest, time.time() - t0)

    parts_dir = CACHE_DIR / "_dwjoeikr_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    sorted_targets = sorted(target_symbols)

    manifest: dict[str, Any] = {"shards": {}, "skipped_shards": [], "total_dl_bytes": 0, "repair_applied_rows": 0}
    if not force and INTRADAY_MANIFEST_PATH.exists():
        try:
            manifest = json.loads(INTRADAY_MANIFEST_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    elif force:
        shutil.rmtree(parts_dir, ignore_errors=True)
        parts_dir.mkdir(parents=True, exist_ok=True)

    with httpx.Client(follow_redirects=True) as client:
        hist_files = _list_hf_dir(client, "data/1m/history/SH") + _list_hf_dir(client, "data/1m/history/SZ")
        recent_files = _list_hf_dir(client, "data/1m/recent/SH") + _list_hf_dir(client, "data/1m/recent/SZ")
        repair_files = _list_hf_dir(client, "data/1m/repair/SH") + _list_hf_dir(client, "data/1m/repair/SZ")

    hist_keep: list[dict[str, Any]] = []
    hist_skip: list[str] = []
    for f in hist_files:
        if _shard_intersects_targets(f["path"], sorted_targets):
            hist_keep.append(f)
        else:
            hist_skip.append(f["path"])
    manifest["skipped_shards"] = hist_skip

    print(
        f"[dwjoeikr] Plan: history keep={len(hist_keep)} (skip={len(hist_skip)}), "
        f"recent={len(recent_files)}, repair={len(repair_files)}",
        flush=True,
    )

    def _save_manifest() -> None:
        INTRADAY_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # 1. History shards (resumable)
    todo_hist = [
        f for f in hist_keep
        if f["path"] not in manifest["shards"]
        or not (parts_dir / f"hist__{f['path'].replace('/', '__')}").exists()
    ]
    print(f"[dwjoeikr] History shards remaining: {len(todo_hist)}/{len(hist_keep)}", flush=True)
    if todo_hist:
        done = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {
                pool.submit(_process_history_shard, f["path"], int(f.get("size", 0)), sorted_targets, parts_dir): f["path"]
                for f in todo_hist
            }
            for fut in as_completed(futs):
                res = fut.result()
                manifest["shards"][res["path"]] = res
                manifest["total_dl_bytes"] = int(sum(v.get("dl_bytes", 0) for v in manifest["shards"].values()))
                done += 1
                if done % 20 == 0 or done == len(todo_hist):
                    _save_manifest()
                    gb = manifest["total_dl_bytes"] / 1e9
                    print(
                        f"[dwjoeikr] History {done}/{len(todo_hist)} done | "
                        f"streamed={gb:.2f} GB | elapsed={time.time() - t0:.1f}s",
                        flush=True,
                    )

    # 2. Recent & repair shards
    for kind, flist in [("recent", recent_files), ("repair", repair_files)]:
        todo = [f for f in flist if f["path"] not in manifest["shards"]]
        if not todo:
            continue
        print(f"[dwjoeikr] Downloading {len(todo)} {kind} files...", flush=True)
        with ThreadPoolExecutor(max_workers=min(max_workers, len(todo))) as pool:
            futs = {
                pool.submit(_process_recent_or_repair, kind, f["path"], sorted_targets, parts_dir): f["path"]
                for f in todo
            }
            for fut in as_completed(futs):
                res = fut.result()
                manifest["shards"][res["path"]] = res
                manifest["total_dl_bytes"] = int(sum(v.get("dl_bytes", 0) for v in manifest["shards"].values()))
        _save_manifest()

    # 3. Merge & dedup overlap months (2026-08 and 2026-12)
    print("[dwjoeikr] Merging history/recent overlap & applying repair rows...", flush=True)
    ovlp_hist_dfs = [pl.read_parquet(p) for p in sorted(parts_dir.glob("ovlp_hist__*.parquet"))]
    raw_rec_202608 = [pl.read_parquet(p) for p in sorted(parts_dir.glob("raw_recent__*202608.parquet"))]
    df_202608 = _dedup_raw_1m(ovlp_hist_dfs + raw_rec_202608)
    daily_202608 = aggregate_1m_to_daily_5m_features(df_202608) if len(df_202608) > 0 else pl.DataFrame()

    raw_rec_202612_q = [pl.read_parquet(p) for p in sorted(parts_dir.glob("raw_recent__*20261221-Q.parquet"))]
    raw_rec_202612 = [pl.read_parquet(p) for p in sorted(parts_dir.glob("raw_recent__*202612.parquet"))]
    # Prefer full 202612.parquet first, patch with 20261221-Q.parquet if any extra rows
    df_202612 = _dedup_raw_1m(raw_rec_202612 + raw_rec_202612_q)
    daily_202612 = aggregate_1m_to_daily_5m_features(df_202612) if len(df_202612) > 0 else pl.DataFrame()

    # 4. Concat all daily parts
    daily_dfs: list[pl.DataFrame] = []
    for pat in ("hist__*.parquet", "recent__*.parquet"):
        for p in sorted(parts_dir.glob(pat)):
            d = pl.read_parquet(p)
            if len(d) > 0 and "open_30m_ret" in d.columns:
                daily_dfs.append(d)
    if len(daily_202608) > 0:
        daily_dfs.append(daily_202608)
    if len(daily_202612) > 0:
        daily_dfs.append(daily_202612)

    base_daily = (
        pl.concat(daily_dfs, how="vertical_relaxed")
        .sort(["symbol", "trade_date", "n_5m_bars"])
        .unique(subset=["symbol", "trade_date"], keep="last")
        .filter(~pl.col("symbol").str.starts_with("BJ"))
    )

    # 5. Apply repair rows strictly where missing or strictly more 5m bars
    repair_dfs = [pl.read_parquet(p) for p in sorted(parts_dir.glob("repair__*.parquet"))]
    repair_dfs = [d for d in repair_dfs if len(d) > 0 and "open_30m_ret" in d.columns]
    repair_applied = 0
    if repair_dfs:
        rep_all = (
            pl.concat(repair_dfs, how="vertical_relaxed")
            .sort(["symbol", "trade_date", "n_5m_bars"])
            .unique(subset=["symbol", "trade_date"], keep="last")
        )
        exist_keys = base_daily.select(["symbol", "trade_date", pl.col("n_5m_bars").alias("__n_exist__")])
        rep_check = rep_all.join(exist_keys, on=["symbol", "trade_date"], how="left")
        rep_better = rep_check.filter(
            pl.col("__n_exist__").is_null() | (pl.col("n_5m_bars") > pl.col("__n_exist__"))
        ).drop("__n_exist__")
        repair_applied = int(len(rep_better))
        if repair_applied > 0:
            base_daily = (
                pl.concat([
                    base_daily.with_columns(pl.lit(0, dtype=pl.Int8).alias("__is_rep__")),
                    rep_better.with_columns(pl.lit(1, dtype=pl.Int8).alias("__is_rep__")),
                ], how="vertical_relaxed")
                .sort(["symbol", "trade_date", "__is_rep__", "n_5m_bars"])
                .unique(subset=["symbol", "trade_date"], keep="last")
                .drop("__is_rep__")
            )
    manifest["repair_applied_rows"] = repair_applied
    _save_manifest()

    # 6. Add strictly causal 5-day rolling means on the 5 noisy ratios & save compact cache
    df_final = add_intraday_causal_ma5(base_daily)
    df_final.write_parquet(INTRADAY_5M_PATH, compression="zstd")

    # Remove intermediate parts directory completely
    shutil.rmtree(parts_dir, ignore_errors=True)
    return _build_intraday_audit(df_final, csi_union, manifest, time.time() - t0)


def _build_intraday_audit(
    df_final: pl.DataFrame,
    csi_union: set[str],
    manifest: dict[str, Any],
    elapsed_s: float,
) -> dict[str, Any]:
    syms = set(df_final["symbol"].unique().to_list())
    csi_hit = len(csi_union & syms)
    csi_missing = sorted(csi_union - syms)
    canaries: dict[str, dict[str, Any]] = {}
    for c in CANARY_DELISTED:
        sub = df_final.filter(pl.col("symbol") == c)
        canaries[c] = {
            "present": len(sub) > 0,
            "rows": int(len(sub)),
            "min_date": str(sub["trade_date"].min()) if len(sub) > 0 else None,
            "max_date": str(sub["trade_date"].max()) if len(sub) > 0 else None,
            "valid_days": int(sub.filter(pl.col("n_5m_bars") >= 12).height) if len(sub) > 0 else 0,
        }

    feat_stats: dict[str, dict[str, float | None]] = {}
    for col in INTRADAY_FEATURES:
        s = df_final[col].drop_nulls()
        feat_stats[col] = {
            "null_pct": round(100.0 * df_final[col].null_count() / max(1, len(df_final)), 2),
            "p01": round(float(s.quantile(0.01)), 6) if len(s) > 0 else None,
            "median": round(float(s.median()), 6) if len(s) > 0 else None,
            "p99": round(float(s.quantile(0.99)), 6) if len(s) > 0 else None,
        }

    return {
        "path": str(INTRADAY_5M_PATH),
        "file_mb": round(INTRADAY_5M_PATH.stat().st_size / 1e6, 2),
        "streamed_gb": round(manifest.get("total_dl_bytes", 0) / 1e9, 2),
        "shards_processed": len(manifest.get("shards", {})),
        "shards_skipped": len(manifest.get("skipped_shards", [])),
        "repair_applied_rows": int(manifest.get("repair_applied_rows", 0)),
        "rows": int(len(df_final)),
        "valid_bar_days": int(df_final.filter(pl.col("n_5m_bars") >= 12).height),
        "unique_symbols": int(len(syms)),
        "csi1000_hit": csi_hit,
        "csi1000_total": len(csi_union),
        "csi1000_pct": round(100.0 * csi_hit / max(1, len(csi_union)), 3),
        "csi1000_missing": csi_missing,
        "bj_count": int(df_final.filter(pl.col("symbol").str.starts_with("BJ")).height),
        "min_date": str(df_final["trade_date"].min()),
        "max_date": str(df_final["trade_date"].max()),
        "canaries": canaries,
        "feature_stats": feat_stats,
        "elapsed_s": round(elapsed_s, 1),
    }


# ---------------------------------------------------------------------------
# Layer 4: Offline Audit of Rule-Based Limits vs DoltHub final_a_stock_limit
# ---------------------------------------------------------------------------
def _query_dolthub_limits_date(client: httpx.Client, dt_str: str) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    offset = 0
    while True:
        q = (
            f"SELECT tradedate, symbol, pre_close, up_limit, down_limit "
            f"FROM final_a_stock_limit "
            f"WHERE tradedate = '{dt_str}' "
            f"ORDER BY symbol LIMIT 500 OFFSET {offset}"
        )
        last_err: Exception | None = None
        data: dict[str, Any] | None = None
        for attempt in range(3):
            try:
                r = client.get(DOLTHUB_SQL_URL, params={"q": q}, timeout=30.0)
                r.raise_for_status()
                data = r.json()
                break
            except Exception as exc:
                last_err = exc
                time.sleep(1.0 * (attempt + 1))
        if data is None or data.get("query_execution_status") != "Success":
            raise RuntimeError(f"DoltHub limit query failed for {dt_str} offset={offset}: {last_err or data}")
        batch = data.get("rows", [])
        rows.extend(batch)
        if len(batch) < 500:
            break
        offset += 500

    if not rows:
        return pl.DataFrame(schema={
            "trade_date": pl.Date,
            "symbol": pl.String,
            "dolt_pre_close": pl.Float64,
            "dolt_up_limit": pl.Float64,
            "dolt_down_limit": pl.Float64,
        })
    return pl.DataFrame({
        "trade_date": [date.fromisoformat(r["tradedate"]) for r in rows],
        "symbol": [str(r["symbol"]).upper() for r in rows],
        "dolt_pre_close": [float(r["pre_close"]) if r.get("pre_close") not in (None, "") else None for r in rows],
        "dolt_up_limit": [float(r["up_limit"]) if r.get("up_limit") not in (None, "") else None for r in rows],
        "dolt_down_limit": [float(r["down_limit"]) if r.get("down_limit") not in (None, "") else None for r in rows],
    })


def audit_rule_limits_vs_dolthub(n_dates: int = 24) -> dict[str, Any]:
    """Offline read-only reconciliation of rule-based limits (±5/10/20% + PIT is_st) vs DoltHub (2015-06..2023-06-12)."""
    t0 = time.time()
    cutoff = date(2023, 6, 12)
    start = date(2015, 6, 1)

    panel = (
        pl.scan_parquet(RAW_PANEL_PATH)
        .filter(
            (pl.col("trade_date") >= pl.lit(start))
            & (pl.col("trade_date") <= pl.lit(cutoff))
            & pl.col("in_csi1000")
        )
        .select([
            "symbol", "trade_date", "raw_preclose", "volume", "amount_rmb", "listing_days", "tradestatus",
        ])
        .collect()
    )
    val = pl.read_parquet(VALUATION_PIT_PATH, columns=["symbol", "trade_date", "is_st"])
    panel = (
        panel.join(val, on=["symbol", "trade_date"], how="left")
        .with_columns(pl.col("is_st").fill_null(0).cast(pl.Int8))
    )

    all_dates = sorted(panel["trade_date"].unique().to_list())
    idxs = np.linspace(0, len(all_dates) - 1, num=min(n_dates, len(all_dates)), dtype=int)
    sample_dates = sorted({all_dates[int(i)] for i in idxs})

    sub = panel.filter(pl.col("trade_date").is_in(sample_dates))
    sub = compute_price_limits(sub).filter(
        (pl.col("volume") > 0)
        & (pl.col("amount_rmb") > 0)
        & (pl.col("tradestatus") == 1)
        & (pl.col("listing_days") >= 60)
        & pl.col("up_limit_px").is_not_null()
        & pl.col("down_limit_px").is_not_null()
    )

    print(f"[LimitAudit] Querying DoltHub final_a_stock_limit for {len(sample_dates)} dates...", flush=True)
    dolt_parts: list[pl.DataFrame] = []
    with httpx.Client(follow_redirects=True) as client:
        for d in sample_dates:
            dolt_parts.append(_query_dolthub_limits_date(client, d.isoformat()))
    dolt = pl.concat(dolt_parts, how="vertical")

    joined = sub.join(dolt, on=["symbol", "trade_date"], how="inner").filter(
        pl.col("dolt_up_limit").is_not_null()
        & pl.col("dolt_down_limit").is_not_null()
        & (pl.col("dolt_up_limit") > 0)
        & (pl.col("dolt_down_limit") > 0)
    ).with_columns(
        (pl.col("up_limit_px") - pl.col("dolt_up_limit")).abs().alias("up_diff"),
        (pl.col("down_limit_px") - pl.col("dolt_down_limit")).abs().alias("dn_diff"),
        (pl.col("raw_preclose") - pl.col("dolt_pre_close")).abs().alias("pre_diff"),
    ).with_columns(
        ((pl.col("up_diff") <= 1e-4) & (pl.col("dn_diff") <= 1e-4)).alias("exact_match"),
        ((pl.col("up_diff") <= 0.0101) & (pl.col("dn_diff") <= 0.0101)).alias("within_1tick"),
        (pl.col("pre_diff") <= 0.0101).alias("same_preclose"),
        ((pl.col("up_diff") > 0.0101) | (pl.col("dn_diff") > 0.0101)).alias("is_miss"),
    )

    n_tot = int(len(joined))
    same_pre = joined.filter(pl.col("same_preclose"))
    n_same = int(len(same_pre))
    st_sub = joined.filter(pl.col("is_st") == 1)
    n_st = int(len(st_sub))

    # Separate DoltHub's legacy bug: final_a_stock_limit hardcoded ±10% (non-ST) / ±5% (ST) on STAR/ChiNext post-2020-08-24
    is_buggy_dolt_board = (
        (pl.col("trade_date") >= pl.lit(date(2020, 8, 24)))
        & (
            pl.col("symbol").str.starts_with("SH688")
            | pl.col("symbol").str.starts_with("SZ300")
            | pl.col("symbol").str.starts_with("SZ301")
        )
    ) | pl.col("symbol").str.starts_with("SH688")
    clean_scope = same_pre.filter(~is_buggy_dolt_board)
    n_clean = int(len(clean_scope))
    clean_tick_pct = 100.0 * float(clean_scope["within_1tick"].mean()) if n_clean > 0 else 0.0
    clean_exact_pct = 100.0 * float(clean_scope["exact_match"].mean()) if n_clean > 0 else 0.0
    st_clean = clean_scope.filter(pl.col("is_st") == 1)
    n_st_clean = int(len(st_clean))
    st_clean_tick_pct = 100.0 * float(st_clean["within_1tick"].mean()) if n_st_clean > 0 else None

    # Full realized exchange-bound check across ALL 2020-08-24..2026-12-21 CSI1000 rows
    df_real = (
        pl.scan_parquet(RAW_PANEL_PATH)
        .filter((pl.col("trade_date") >= pl.lit(date(2020, 8, 24))) & pl.col("in_csi1000"))
        .select(["symbol", "trade_date", "raw_preclose", "raw_high", "raw_low", "volume", "amount_rmb", "listing_days"])
        .collect()
        .join(val, on=["symbol", "trade_date"], how="left")
        .with_columns(pl.col("is_st").fill_null(0).cast(pl.Int8))
    )
    df_real = compute_price_limits(df_real).filter(
        (pl.col("volume") > 0)
        & (pl.col("amount_rmb") > 0)
        & (pl.col("listing_days") >= 60)
        & pl.col("up_limit_px").is_not_null()
        & (pl.col("raw_preclose") > 0)
    ).with_columns(
        (
            pl.col("symbol").str.starts_with("SH688")
            | pl.col("symbol").str.starts_with("SZ300")
            | pl.col("symbol").str.starts_with("SZ301")
        ).alias("is_20pct_board"),
        (pl.col("raw_high") / pl.col("raw_preclose") - 1.0).alias("max_up"),
        (pl.col("raw_high") <= pl.col("up_limit_px") + 0.015).alias("hi_ok"),
        (pl.col("raw_low") >= pl.col("down_limit_px") - 0.015).alias("lo_ok"),
    )
    real_rows = []
    for row in (
        df_real.group_by(["is_20pct_board", "is_st"])
        .agg([
            pl.len().alias("n"),
            (pl.col("hi_ok").mean() * 100.0).alias("hi_ok_pct"),
            (pl.col("lo_ok").mean() * 100.0).alias("lo_ok_pct"),
            (pl.col("max_up") > 0.055).sum().alias("days_gt_5_5pct"),
            (pl.col("max_up") > 0.11).sum().alias("days_gt_11pct"),
            (pl.col("max_up") > 0.205).sum().alias("days_gt_20_5pct"),
        ])
        .sort(["is_20pct_board", "is_st"])
        .iter_rows(named=True)
    ):
        real_rows.append({
            "board": "ChiNext/STAR (20%)" if row["is_20pct_board"] else "Main (10%/5% ST)",
            "is_st": int(row["is_st"]),
            "n": int(row["n"]),
            "hi_ok_pct": round(float(row["hi_ok_pct"]), 3),
            "lo_ok_pct": round(float(row["lo_ok_pct"]), 3),
            "days_gt_5_5pct": int(row["days_gt_5_5pct"]),
            "days_gt_11pct": int(row["days_gt_11pct"]),
            "days_gt_20_5pct": int(row["days_gt_20_5pct"]),
        })

    misses = (
        joined.filter(pl.col("is_miss"))
        .select([
            "trade_date", "symbol", "is_st", "limit_pct",
            "raw_preclose", "dolt_pre_close",
            "up_limit_px", "dolt_up_limit",
            "down_limit_px", "dolt_down_limit",
            "pre_diff", "up_diff", "dn_diff",
        ])
        .sort("up_diff", descending=True)
    )
    sample_misses = [
        {k: (str(v) if isinstance(v, date) else (round(v, 4) if isinstance(v, float) else v)) for k, v in row.items()}
        for row in misses.head(10).iter_rows(named=True)
    ]

    exact_pct = 100.0 * float(joined["exact_match"].mean()) if n_tot > 0 else 0.0
    tick_pct = 100.0 * float(joined["within_1tick"].mean()) if n_tot > 0 else 0.0
    same_tick_pct = 100.0 * float(same_pre["within_1tick"].mean()) if n_same > 0 else 0.0
    same_exact_pct = 100.0 * float(same_pre["exact_match"].mean()) if n_same > 0 else 0.0
    st_tick_pct = 100.0 * float(st_sub["within_1tick"].mean()) if n_st > 0 else None

    audit = {
        "n_dates": len(sample_dates),
        "first_date": str(sample_dates[0]),
        "last_date": str(sample_dates[-1]),
        "matched_rows": n_tot,
        "exact_match_pct": round(exact_pct, 3),
        "within_1tick_pct": round(tick_pct, 3),
        "same_preclose_rows": n_same,
        "same_preclose_exact_pct": round(same_exact_pct, 3),
        "same_preclose_within_1tick_pct": round(same_tick_pct, 3),
        "clean_scope_rows": n_clean,
        "clean_scope_exact_pct": round(clean_exact_pct, 3),
        "clean_scope_within_1tick_pct": round(clean_tick_pct, 3),
        "st_rows": n_st,
        "st_within_1tick_pct": round(st_tick_pct, 3) if st_tick_pct is not None else None,
        "st_clean_rows": n_st_clean,
        "st_clean_within_1tick_pct": round(st_clean_tick_pct, 3) if st_clean_tick_pct is not None else None,
        "realized_bounds": real_rows,
        "n_misses": int(len(misses)),
        "miss_same_preclose": int(misses.filter(pl.col("pre_diff") <= 0.0101).height),
        "miss_diff_preclose": int(misses.filter(pl.col("pre_diff") > 0.0101).height),
        "sample_misses": sample_misses,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"[LimitAudit] Done in {audit['elapsed_s']}s: n={n_tot:,}, exact={audit['exact_match_pct']}%, "
        f"within_1tick={audit['within_1tick_pct']}%, same_preclose_1tick={audit['same_preclose_within_1tick_pct']}%, "
        f"ST={n_st} ({audit['st_within_1tick_pct']}%)",
        flush=True,
    )
    return audit
