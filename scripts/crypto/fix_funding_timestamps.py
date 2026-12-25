"""Patch ONLY funding_sum / funding_count in raw core_8h parquets & rebuild um_8h_raw_2020_2026.parquet.

Fixes Bug #1: Binance Vision fundingRate calc_time_ms clock jitter (+1ms..+10ms) caused
`((calc_time_ms - 1) // _BAR_MS) * _BAR_MS` to shift settlements +1 bar forward.
Re-downloads ONLY monthly fundingRate zips (does NOT re-download klines/premium/mark/metrics).
"""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import polars as pl

from crypto.config import BAR_HOURS, BINANCE_VISION_BASE, RAW_DIR, RAW_PANEL_PATH
from crypto.ingest import (
    _fetch_bytes,
    _list_s3_keys_async,
    _parse_funding_df,
    _read_zip_csv_bytes,
)
from crypto.loader import load_um_8h_panel

_BAR_MS = BAR_HOURS * 3600 * 1000
_JITTER_TOL_MS = 60_000


async def _fetch_symbol_funding_8h(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    sym: str,
    core_path: Path,
    fund_cache_path: Path,
) -> tuple[str, bool, int]:
    if fund_cache_path.exists():
        return sym, True, 0

    df_core = pl.read_parquet(str(core_path), columns=["bar_open_ts"])
    if len(df_core) == 0:
        return sym, False, 0
    min_ts = df_core["bar_open_ts"].min()
    max_ts = df_core["bar_open_ts"].max()
    # Active YYYY-MM months
    active_months: set[str] = set()
    y, m = min_ts.year, min_ts.month
    while (y, m) <= (max_ts.year, max_ts.month):
        active_months.add(f"{y:04d}-{m:02d}")
        m += 1
        if m == 13:
            m = 1
            y += 1

    fr_keys = await _list_s3_keys_async(client, sem, f"data/futures/um/monthly/fundingRate/{sym}/")
    fr_urls = [f"{BINANCE_VISION_BASE}/{k}" for k in fr_keys if any(mo in k for mo in active_months)]
    if not fr_urls:
        empty = pl.DataFrame(
            schema={
                "bar_open_ts": pl.Datetime("ms", "UTC"),
                "funding_sum": pl.Float64,
                "funding_count": pl.Int32,
            }
        )
        fund_cache_path.parent.mkdir(parents=True, exist_ok=True)
        empty.write_parquet(str(fund_cache_path))
        return sym, True, 0

    fr_raw = await asyncio.gather(*(_fetch_bytes(client, u, sem) for u in fr_urls))
    fr_parts = [p for p in (_parse_funding_df(_read_zip_csv_bytes(b)) for b in fr_raw if b is not None) if p is not None]
    if not fr_parts:
        empty = pl.DataFrame(
            schema={
                "bar_open_ts": pl.Datetime("ms", "UTC"),
                "funding_sum": pl.Float64,
                "funding_count": pl.Int32,
            }
        )
        fund_cache_path.parent.mkdir(parents=True, exist_ok=True)
        empty.write_parquet(str(fund_cache_path))
        return sym, True, 0

    fr_df = pl.concat(fr_parts)
    fr_agg = (
        fr_df.unique(subset=["calc_time_ms"], keep="last")
        .with_columns((((pl.col("calc_time_ms") - _JITTER_TOL_MS) // _BAR_MS) * _BAR_MS).alias("bar_open_ms"))
        .group_by("bar_open_ms")
        .agg(
            pl.col("funding_rate").sum().alias("funding_sum"),
            pl.len().cast(pl.Int32).alias("funding_count"),
        )
        .with_columns(pl.col("bar_open_ms").cast(pl.Datetime("ms", "UTC")).alias("bar_open_ts"))
        .select(["bar_open_ts", "funding_sum", "funding_count"])
        .sort("bar_open_ts")
    )
    fund_cache_path.parent.mkdir(parents=True, exist_ok=True)
    fr_agg.write_parquet(str(fund_cache_path))
    return sym, True, len(fr_urls)


async def main_async() -> None:
    t0 = time.perf_counter()
    core_dir = RAW_DIR / "core_8h"
    fund_dir = RAW_DIR / "funding_8h"
    metrics_dir = RAW_DIR / "metrics_8h"
    fund_dir.mkdir(parents=True, exist_ok=True)

    core_files = sorted(core_dir.glob("*.parquet"))
    symbols = [f.stem for f in core_files]
    print(f"Patching fundingRate for {len(symbols)} symbols (tolerance={_JITTER_TOL_MS}ms)...", flush=True)

    max_concurrency = 48
    limits = httpx.Limits(max_keepalive_connections=max_concurrency, max_connections=max_concurrency * 2)
    sem = asyncio.Semaphore(max_concurrency)

    ok_count = 0
    fail_count = 0
    total_zips = 0
    async with httpx.AsyncClient(timeout=25.0, limits=limits) as client:
        for i in range(0, len(symbols), 30):
            batch = symbols[i : i + 30]
            res = await asyncio.gather(
                *(
                    _fetch_symbol_funding_8h(client, sem, s, core_dir / f"{s}.parquet", fund_dir / f"{s}.parquet")
                    for s in batch
                ),
                return_exceptions=True,
            )
            for item in res:
                if isinstance(item, Exception):
                    fail_count += 1
                    print(f"  ERROR: {item}", flush=True)
                else:
                    _, ok, nz = item
                    if ok:
                        ok_count += 1
                        total_zips += nz
                    else:
                        fail_count += 1
            done = min(i + 30, len(symbols))
            if done % 120 == 0 or done == len(symbols):
                print(
                    f"  [funding] {done}/{len(symbols)} symbols (ok={ok_count}, fail={fail_count}, zips={total_zips}, {time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    if fail_count > 0.05 * len(symbols):
        raise RuntimeError(f"Too many failed symbols: {fail_count}/{len(symbols)}")

    # Patch core_8h parquets and rebuild master archive
    patched_parts: list[pl.DataFrame] = []
    for cf in core_files:
        sym = cf.stem
        dc = pl.read_parquet(str(cf))
        fp = fund_dir / f"{sym}.parquet"
        if fp.exists():
            df_f = pl.read_parquet(str(fp)).with_columns(pl.col("bar_open_ts").cast(dc.schema["bar_open_ts"]))
            dc_new = (
                dc.drop(["funding_sum", "funding_count"])
                .join(df_f, on="bar_open_ts", how="left")
                .with_columns(pl.col("funding_count").fill_null(0).cast(pl.Int32))
                .sort("bar_open_ts")
            )
            # Keep original column order
            dc_new = dc_new.select(dc.columns)
            dc_new.write_parquet(str(cf))
            patched_parts.append(dc_new)
        else:
            patched_parts.append(dc)

    df_core = pl.concat(patched_parts).sort(["bar_open_ts", "symbol"])
    print(f"Rebuilt core: {len(df_core):,} rows, {df_core['symbol'].n_unique()} symbols", flush=True)

    metric_files = sorted(metrics_dir.glob("*.parquet"))
    m_parts = [pl.read_parquet(str(f)) for f in metric_files]
    m_parts = [p for p in m_parts if len(p) > 0]
    if m_parts:
        df_metrics = pl.concat(m_parts).unique(subset=["symbol", "bar_open_ts"], keep="last")
        df_full = df_core.join(df_metrics, on=["symbol", "bar_open_ts"], how="left").sort(["bar_open_ts", "symbol"])
    else:
        df_full = df_core

    df_full.write_parquet(str(RAW_PANEL_PATH))
    print(f"Saved patched {RAW_PANEL_PATH} ({len(df_full):,} rows, {time.perf_counter()-t0:.1f}s)", flush=True)

    # Verify BTCUSDT in Dev (allow_vault=False)
    dev = load_um_8h_panel(RAW_PANEL_PATH, allow_vault=False)
    btc = dev.filter(pl.col("symbol") == "BTCUSDT").sort("bar_open_ts")
    vc = btc["funding_count"].value_counts().sort("funding_count")
    fc1 = int((btc["funding_count"] == 1).sum())
    tot = len(btc)
    frac1 = fc1 / tot if tot else 0.0
    print(f"VERIFY BTCUSDT Dev funding_count distribution:\n{vc}", flush=True)
    print(f"VERIFY BTCUSDT Dev funding_count==1: {fc1}/{tot} ({frac1:.2%})", flush=True)
    if frac1 <= 0.995:
        raise AssertionError(f"BTCUSDT funding_count==1 fraction {frac1:.2%} <= 99.5%!")
    print("PASS: Funding timestamp jitter fix verified!", flush=True)


if __name__ == "__main__":
    asyncio.run(main_async())
