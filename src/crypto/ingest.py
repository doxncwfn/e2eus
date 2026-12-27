"""Async survivorship-bias-free Binance USD-M Futures S3 downloader & 8h bar aggregator."""

from __future__ import annotations

import asyncio
import io
import xml.etree.ElementTree as ET
import zipfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import polars as pl

from crypto.config import (
    BAR_HOURS,
    BINANCE_VISION_BASE,
    EXCLUDED_SYMBOLS,
    METRICS_START_DATE,
    RAW_DIR,
    RAW_PANEL_PATH,
    S3_LIST_URL,
    START_DATE,
)

_S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
_BAR_MS = BAR_HOURS * 3600 * 1000


def _list_s3_common_prefixes(client: httpx.Client, prefix: str) -> list[str]:
    out: list[str] = []
    marker = ""
    while True:
        params: dict[str, str] = {
            "delimiter": "/",
            "prefix": prefix,
            "max-keys": "1000",
        }
        if marker:
            params["marker"] = marker
        resp = client.get(S3_LIST_URL, params=params, timeout=20.0)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        prefs = [
            el.text
            for el in root.findall("s3:CommonPrefixes/s3:Prefix", _S3_NS)
            if el.text
        ]
        out.extend(prefs)
        is_trunc = (
            root.findtext("s3:IsTruncated", default="false", namespaces=_S3_NS).lower()
            == "true"
        )
        if not is_trunc:
            break
        nxt = root.findtext("s3:NextMarker", default="", namespaces=_S3_NS)
        if not nxt and prefs:
            nxt = prefs[-1]
        if not nxt or nxt == marker:
            break
        marker = nxt
    return out


def discover_all_usdt_perps() -> list[str]:
    """Enumerate ALL active & delisted USDT linear perpetual symbols from Binance Vision S3."""
    with httpx.Client(timeout=20.0) as client:
        prefs = _list_s3_common_prefixes(client, "data/futures/um/monthly/klines/")
    syms: list[str] = []
    for p in prefs:
        sym = p.rstrip("/").split("/")[-1]
        if not sym.endswith("USDT"):
            continue
        if "_" in sym:  # exclude quarterly delivery contracts like BTCUSDT_240628
            continue
        if sym in EXCLUDED_SYMBOLS:
            continue
        syms.append(sym)
    return sorted(set(syms))


def _month_range(start: date, end: date) -> list[str]:
    out: list[str] = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m == 13:
            m = 1
            y += 1
    return out


def _read_zip_csv_bytes(content: bytes, has_header: bool = True) -> pl.DataFrame | None:
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            names = zf.namelist()
            if not names:
                return None
            raw = zf.read(names[0])
        if not raw:
            return None
        # Detect whether first line is header (Binance older zips sometimes omit headers)
        first_line = raw.split(b"\n", 1)[0].decode("utf-8", errors="ignore")
        detected_header = any(ch.isalpha() for ch in first_line.split(",")[0])
        return pl.read_csv(
            io.BytesIO(raw),
            has_header=detected_header if has_header else False,
            infer_schema_length=500,
            ignore_errors=True,
        )
    except Exception:
        return None


def _parse_kline_df(df: pl.DataFrame | None, prefix: str = "") -> pl.DataFrame | None:
    if df is None or len(df) == 0:
        return None
    if df.width < 11:
        return None
    cols = df.columns
    # Standard Binance kline column positions (robust to header/no-header)
    out = df.select(
        pl.col(cols[0]).cast(pl.Int64, strict=False).alias("open_time_ms"),
        pl.col(cols[1]).cast(pl.Float64, strict=False).alias(f"{prefix}open"),
        pl.col(cols[2]).cast(pl.Float64, strict=False).alias(f"{prefix}high"),
        pl.col(cols[3]).cast(pl.Float64, strict=False).alias(f"{prefix}low"),
        pl.col(cols[4]).cast(pl.Float64, strict=False).alias(f"{prefix}close"),
        pl.col(cols[5]).cast(pl.Float64, strict=False).alias(f"{prefix}volume"),
        pl.col(cols[7]).cast(pl.Float64, strict=False).alias(f"{prefix}quote_volume"),
        pl.col(cols[8]).cast(pl.Int64, strict=False).alias(f"{prefix}n_trades"),
        pl.col(cols[9]).cast(pl.Float64, strict=False).alias(f"{prefix}taker_buy_base"),
        pl.col(cols[10])
        .cast(pl.Float64, strict=False)
        .alias(f"{prefix}taker_buy_quote"),
    ).filter(pl.col("open_time_ms").is_not_null())
    return out if len(out) > 0 else None


def _parse_funding_df(df: pl.DataFrame | None) -> pl.DataFrame | None:
    if df is None or len(df) == 0 or df.width < 3:
        return None
    cols = df.columns
    out = df.select(
        pl.col(cols[0]).cast(pl.Int64, strict=False).alias("calc_time_ms"),
        pl.col(cols[1]).cast(pl.Float64, strict=False).alias("funding_interval_hours"),
        pl.col(cols[2]).cast(pl.Float64, strict=False).alias("funding_rate"),
    ).filter(
        pl.col("calc_time_ms").is_not_null() & pl.col("funding_rate").is_not_null()
    )
    return out if len(out) > 0 else None


def _parse_metrics_df(df: pl.DataFrame | None) -> pl.DataFrame | None:
    if df is None or len(df) == 0 or df.width < 8:
        return None
    cols = df.columns
    out = df.select(
        pl.col(cols[0])
        .cast(pl.String)
        .str.strptime(pl.Datetime("ms", "UTC"), "%Y-%m-%d %H:%M:%S", strict=False)
        .alias("create_ts"),
        pl.col(cols[3]).cast(pl.Float64, strict=False).alias("oi_usd"),
        pl.col(cols[4]).cast(pl.Float64, strict=False).alias("top_acct_ls"),
        pl.col(cols[5]).cast(pl.Float64, strict=False).alias("top_pos_ls"),
        pl.col(cols[6]).cast(pl.Float64, strict=False).alias("global_acct_ls"),
        pl.col(cols[7]).cast(pl.Float64, strict=False).alias("taker_ls_ratio"),
    ).filter(pl.col("create_ts").is_not_null())
    return out if len(out) > 0 else None


async def _fetch_bytes(
    client: httpx.AsyncClient,
    url: str,
    sem: asyncio.Semaphore,
    retries: int = 3,
) -> bytes | None:
    async with sem:
        for attempt in range(retries):
            try:
                resp = await client.get(url)
                if resp.status_code == 200:
                    return resp.content
                if resp.status_code == 404:
                    return None
                if resp.status_code in (429, 500, 502, 503, 504):
                    await asyncio.sleep(0.5 * (2**attempt))
                    continue
                return None
            except (httpx.TimeoutException, httpx.TransportError):
                await asyncio.sleep(0.5 * (2**attempt))
    return None


def _aggregate_1h_to_8h(
    symbol: str,
    kl_df: pl.DataFrame,
    fr_df: pl.DataFrame | None,
    pr_df: pl.DataFrame | None,
    mk_df: pl.DataFrame | None,
) -> pl.DataFrame:
    """Aggregate 1h klines/premium/mark + variable-interval funding into exact 8h bars."""
    k = (
        kl_df.unique(subset=["open_time_ms"], keep="last")
        .sort("open_time_ms")
        .with_columns(
            ((pl.col("open_time_ms") // _BAR_MS) * _BAR_MS).alias("bar_open_ms"),
            (pl.col("close") / pl.col("open")).log().pow(2).alias("__r2_1h__"),
            (pl.col("high") / pl.col("low")).log().pow(2).alias("__hl2_1h__"),
        )
    )
    bars = (
        k.group_by("bar_open_ms")
        .agg(
            pl.col("open").first().alias("open"),
            pl.col("high").max().alias("high"),
            pl.col("low").min().alias("low"),
            pl.col("close").last().alias("close"),
            pl.col("volume").sum().alias("volume"),
            pl.col("quote_volume").sum().alias("quote_volume"),
            pl.col("n_trades").sum().alias("n_trades"),
            pl.col("taker_buy_base").sum().alias("taker_buy_base"),
            pl.col("taker_buy_quote").sum().alias("taker_buy_quote"),
            pl.col("__r2_1h__").sum().sqrt().alias("rv_1h"),
            (pl.col("__hl2_1h__").mean() / (4.0 * float(np.log(2.0))))
            .sqrt()
            .alias("parkinson_8h"),
            pl.len().alias("n_1h_bars"),
        )
        .sort("bar_open_ms")
    )

    # Funding settlement mapping: calc_time == 08:00:00 belongs to bar [00:00, 08:00)
    # Subtract 60s tolerance so Binance +1ms..+10ms (up to ~1m) clock jitter never pushes a
    # settlement forward into the next bar [08:00, 16:00).
    if fr_df is not None and len(fr_df) > 0:
        fr_agg = (
            fr_df.unique(subset=["calc_time_ms"], keep="last")
            .with_columns(
                (((pl.col("calc_time_ms") - 60_000) // _BAR_MS) * _BAR_MS).alias(
                    "bar_open_ms"
                )
            )
            .group_by("bar_open_ms")
            .agg(
                pl.col("funding_rate").sum().alias("funding_sum"),
                pl.len().cast(pl.Int32).alias("funding_count"),
            )
        )
        bars = bars.join(fr_agg, on="bar_open_ms", how="left")
    else:
        bars = bars.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("funding_sum"),
            pl.lit(0, dtype=pl.Int32).alias("funding_count"),
        )

    # Premium index 1h -> 8h
    if pr_df is not None and len(pr_df) > 0:
        pr_agg = (
            pr_df.unique(subset=["open_time_ms"], keep="last")
            .sort("open_time_ms")
            .with_columns(
                ((pl.col("open_time_ms") // _BAR_MS) * _BAR_MS).alias("bar_open_ms")
            )
            .group_by("bar_open_ms")
            .agg(
                pl.col("close").last().alias("premium_close"),
                pl.col("close").mean().alias("premium_mean"),
                pl.col("close").std(ddof=0).alias("premium_std"),
            )
        )
        bars = bars.join(pr_agg, on="bar_open_ms", how="left")
    else:
        bars = bars.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("premium_close"),
            pl.lit(None, dtype=pl.Float64).alias("premium_mean"),
            pl.lit(None, dtype=pl.Float64).alias("premium_std"),
        )

    # Mark price 1h -> 8h close
    if mk_df is not None and len(mk_df) > 0:
        mk_agg = (
            mk_df.unique(subset=["open_time_ms"], keep="last")
            .sort("open_time_ms")
            .with_columns(
                ((pl.col("open_time_ms") // _BAR_MS) * _BAR_MS).alias("bar_open_ms")
            )
            .group_by("bar_open_ms")
            .agg(pl.col("close").last().alias("mark_close"))
        )
        bars = bars.join(mk_agg, on="bar_open_ms", how="left")
    else:
        bars = bars.with_columns(pl.lit(None, dtype=pl.Float64).alias("mark_close"))

    return (
        bars.with_columns(
            pl.lit(symbol).alias("symbol"),
            pl.col("bar_open_ms").cast(pl.Datetime("ms", "UTC")).alias("bar_open_ts"),
            (pl.col("bar_open_ms") + _BAR_MS)
            .cast(pl.Datetime("ms", "UTC"))
            .alias("bar_close_ts"),
            pl.col("funding_count").fill_null(0),
        )
        .drop("bar_open_ms")
        .sort("bar_open_ts")
    )


async def _list_s3_keys_async(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    prefix: str,
) -> list[str]:
    out: list[str] = []
    marker = ""
    while True:
        params: dict[str, str] = {"prefix": prefix, "max-keys": "1000"}
        if marker:
            params["marker"] = marker
        async with sem:
            try:
                resp = await client.get(S3_LIST_URL, params=params, timeout=20.0)
                if resp.status_code != 200:
                    break
            except (httpx.TimeoutException, httpx.TransportError):
                break
        root = ET.fromstring(resp.content)
        keys = [
            el.text
            for el in root.findall("s3:Contents/s3:Key", _S3_NS)
            if el.text and el.text.endswith(".zip")
        ]
        out.extend(keys)
        is_trunc = (
            root.findtext("s3:IsTruncated", default="false", namespaces=_S3_NS).lower()
            == "true"
        )
        if not is_trunc or not keys:
            break
        marker = keys[-1]
    return out


async def _download_symbol_core_async(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    sym: str,
    months: list[str],
    tail_days: list[str],
    out_path: Path,
) -> bool:
    if out_path.exists():
        return True

    month_set = set(months)
    tail_set = set(tail_days)
    kl_keys_all = await _list_s3_keys_async(
        client, sem, f"data/futures/um/monthly/klines/{sym}/1h/"
    )
    kl_keys = [k for k in kl_keys_all if any(m in k for m in month_set)]
    kl_urls = [f"{BINANCE_VISION_BASE}/{k}" for k in kl_keys]
    if tail_days:
        kl_urls.extend(
            f"{BINANCE_VISION_BASE}/data/futures/um/daily/klines/{sym}/1h/{sym}-1h-{d}.zip"
            for d in tail_days
        )
    if not kl_urls:
        return False

    kl_raw = await asyncio.gather(*(_fetch_bytes(client, u, sem) for u in kl_urls))
    kl_parts = [
        p
        for p in (
            _parse_kline_df(_read_zip_csv_bytes(b)) for b in kl_raw if b is not None
        )
        if p is not None
    ]
    if not kl_parts:
        return False
    kl_df = pl.concat(kl_parts)

    active_months = {
        datetime.fromtimestamp(int(ms) / 1000.0, tz=UTC).strftime("%Y-%m")
        for ms in kl_df["open_time_ms"].to_list()
    }
    fr_keys, pr_keys, mk_keys = await asyncio.gather(
        _list_s3_keys_async(client, sem, f"data/futures/um/monthly/fundingRate/{sym}/"),
        _list_s3_keys_async(
            client, sem, f"data/futures/um/monthly/premiumIndexKlines/{sym}/1h/"
        ),
        _list_s3_keys_async(
            client, sem, f"data/futures/um/monthly/markPriceKlines/{sym}/1h/"
        ),
    )
    fr_urls = [
        f"{BINANCE_VISION_BASE}/{k}"
        for k in fr_keys
        if any(m in k for m in active_months)
    ]
    pr_urls = [
        f"{BINANCE_VISION_BASE}/{k}"
        for k in pr_keys
        if any(m in k for m in active_months)
    ] + [
        f"{BINANCE_VISION_BASE}/data/futures/um/daily/premiumIndexKlines/{sym}/1h/{sym}-1h-{d}.zip"
        for d in sorted(tail_set)
    ]
    mk_urls = [
        f"{BINANCE_VISION_BASE}/{k}"
        for k in mk_keys
        if any(m in k for m in active_months)
    ] + [
        f"{BINANCE_VISION_BASE}/data/futures/um/daily/markPriceKlines/{sym}/1h/{sym}-1h-{d}.zip"
        for d in sorted(tail_set)
    ]
    fr_raw, pr_raw, mk_raw = await asyncio.gather(
        asyncio.gather(*(_fetch_bytes(client, u, sem) for u in fr_urls)),
        asyncio.gather(*(_fetch_bytes(client, u, sem) for u in pr_urls)),
        asyncio.gather(*(_fetch_bytes(client, u, sem) for u in mk_urls)),
    )
    fr_parts = [
        p
        for p in (
            _parse_funding_df(_read_zip_csv_bytes(b)) for b in fr_raw if b is not None
        )
        if p is not None
    ]
    # Fetch REST funding tail for dates not yet published in monthly S3 zips (incl. prev-day 16:00 UTC boundary)
    if tail_set:
        tail_min = min(tail_set) - timedelta(days=1)
        tail_max = max(tail_set) + timedelta(days=1)
        s_ms = int(datetime(tail_min.year, tail_min.month, tail_min.day, tzinfo=UTC).timestamp() * 1000)
        e_ms = int(datetime(tail_max.year, tail_max.month, tail_max.day, tzinfo=UTC).timestamp() * 1000)
        fr_tail = await _fetch_rest_tail_funding(client, sem, sym, s_ms, e_ms)
        if fr_tail is not None and len(fr_tail) > 0:
            fr_parts.append(fr_tail)
    pr_parts = [
        p
        for p in (
            _parse_kline_df(_read_zip_csv_bytes(b)) for b in pr_raw if b is not None
        )
        if p is not None
    ]
    mk_parts = [
        p
        for p in (
            _parse_kline_df(_read_zip_csv_bytes(b)) for b in mk_raw if b is not None
        )
        if p is not None
    ]

    bars = _aggregate_1h_to_8h(
        sym,
        kl_df,
        pl.concat(fr_parts) if fr_parts else None,
        pl.concat(pr_parts) if pr_parts else None,
        pl.concat(mk_parts) if mk_parts else None,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bars.write_parquet(str(out_path))
    return True


async def _fetch_rest_tail_funding(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    sym: str,
    start_ms: int,
    end_ms: int,
) -> pl.DataFrame | None:
    """Fetch recent Binance Futures REST funding rates for incomplete monthly S3 tail."""
    rows: list[dict[str, Any]] = []
    cur = int(start_ms)
    while cur <= int(end_ms):
        async with sem:
            try:
                r = await client.get(
                    "https://fapi.binance.com/fapi/v1/fundingRate",
                    params={"symbol": sym, "startTime": cur, "endTime": int(end_ms), "limit": 1000},
                )
                if r.status_code != 200:
                    break
                payload = r.json()
            except Exception:
                break
        if not isinstance(payload, list) or not payload:
            break
        rows.extend(payload)
        last_ts = max(int(x["fundingTime"]) for x in payload)
        if len(payload) < 1000 or last_ts <= cur:
            break
        cur = last_ts + 1
    if not rows:
        return None
    return pl.DataFrame({
        "calc_time_ms": [int(x["fundingTime"]) for x in rows],
        "funding_rate": [float(x["fundingRate"]) for x in rows],
    })


async def _download_symbol_metrics_async(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    sym: str,
    dates: list[str],
    out_path: Path,
) -> bool:
    if out_path.exists():
        return True
    keys_all = await _list_s3_keys_async(
        client, sem, f"data/futures/um/daily/metrics/{sym}/"
    )
    d_min, d_max = (dates[0], dates[-1]) if dates else ("9999-99-99", "0000-00-00")
    urls = []
    for k in keys_all:
        # key ends with {sym}-metrics-YYYY-MM-DD.zip
        name = k.rsplit("/", 1)[-1]
        if "-metrics-" not in name:
            continue
        ds = name.split("-metrics-", 1)[1].replace(".zip", "")
        if d_min <= ds <= d_max:
            urls.append(f"{BINANCE_VISION_BASE}/{k}")
    raw_list = (
        await asyncio.gather(*(_fetch_bytes(client, u, sem) for u in urls))
        if urls
        else []
    )
    parts: list[pl.DataFrame] = []
    for b in raw_list:
        if b is None:
            continue
        df = _parse_metrics_df(_read_zip_csv_bytes(b))
        if df is None:
            continue
        # Resample 5-min snapshots to last snapshot strictly < bar_close_ts (aligned to 8h bar_open_ts)
        agg = (
            df.sort("create_ts")
            .with_columns(
                ((pl.col("create_ts").dt.epoch("ms") // _BAR_MS) * _BAR_MS).alias(
                    "bar_open_ms"
                )
            )
            .group_by("bar_open_ms")
            .agg(
                pl.col("oi_usd").last(),
                pl.col("top_acct_ls").last(),
                pl.col("top_pos_ls").last(),
                pl.col("global_acct_ls").last(),
                pl.col("taker_ls_ratio").last(),
            )
        )
        parts.append(agg)
    if not parts:
        # Only cache empty sentinel when S3 genuinely has zero daily metric zips (never swallow transient HTTP failures)
        if urls:
            return False
        empty = pl.DataFrame(
            schema={
                "symbol": pl.String,
                "bar_open_ts": pl.Datetime("ms", "UTC"),
                "oi_usd": pl.Float64,
                "top_acct_ls": pl.Float64,
                "top_pos_ls": pl.Float64,
                "global_acct_ls": pl.Float64,
                "taker_ls_ratio": pl.Float64,
            }
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        empty.write_parquet(str(out_path))
        return False

    out = (
        pl.concat(parts)
        .unique(subset=["bar_open_ms"], keep="last")
        .sort("bar_open_ms")
        .with_columns(
            pl.lit(sym).alias("symbol"),
            pl.col("bar_open_ms").cast(pl.Datetime("ms", "UTC")).alias("bar_open_ts"),
        )
        .drop("bar_open_ms")
        .select(
            [
                "symbol",
                "bar_open_ts",
                "oi_usd",
                "top_acct_ls",
                "top_pos_ls",
                "global_acct_ls",
                "taker_ls_ratio",
            ]
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(str(out_path))
    return True


async def run_bulk_ingest(
    start_date: date = START_DATE,
    end_date: date = date(2026, 12, 23),
    metrics_adv_threshold: float = 5_000_000.0,
    max_concurrency: int = 48,
    max_symbols: int | None = None,
    skip_metrics: bool = False,
) -> Path:
    """Download all USD-M perpetuals (active + delisted) and build ``um_8h_raw_2020_2026.parquet``."""
    core_dir = RAW_DIR / "core_8h"
    metrics_dir = RAW_DIR / "metrics_8h"
    core_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    symbols = discover_all_usdt_perps()
    if max_symbols is not None:
        symbols = symbols[:max_symbols]
    print(
        f"Discovered {len(symbols)} USDT perpetual symbols (active + delisted).",
        flush=True,
    )

    # Monthly zips up through previous full month (Nov 2026), daily zips for Dec 2026 tail
    last_full_month_end = date(end_date.year, end_date.month, 1) - timedelta(days=1)
    months = _month_range(start_date, last_full_month_end)
    tail_start = date(end_date.year, end_date.month, 1)
    tail_days = [
        (tail_start + timedelta(days=i)).isoformat()
        for i in range((end_date - tail_start).days + 1)
    ]

    limits = httpx.Limits(
        max_keepalive_connections=max_concurrency, max_connections=max_concurrency * 2
    )
    sem = asyncio.Semaphore(max_concurrency)

    # Step 1: Core 8h bars (klines + funding + premium + mark)
    done_syms = 0
    ok_syms: list[str] = []
    async with httpx.AsyncClient(timeout=25.0, limits=limits) as client:
        for i in range(0, len(symbols), 20):
            batch = symbols[i : i + 20]
            res = await asyncio.gather(
                *(
                    _download_symbol_core_async(
                        client, sem, s, months, tail_days, core_dir / f"{s}.parquet"
                    )
                    for s in batch
                )
            )
            for s, ok in zip(batch, res):
                if ok:
                    ok_syms.append(s)
            done_syms += len(batch)
            if done_syms % 60 == 0 or done_syms == len(symbols):
                print(
                    f"  [core] {done_syms}/{len(symbols)} symbols processed (ok={len(ok_syms)})",
                    flush=True,
                )

    # Combine core bars
    core_files = [
        core_dir / f"{s}.parquet"
        for s in ok_syms
        if (core_dir / f"{s}.parquet").exists()
    ]
    df_core = pl.concat([pl.read_parquet(str(f)) for f in core_files]).sort(
        ["bar_open_ts", "symbol"]
    )
    print(
        f"Combined core bars: {len(df_core):,} rows, {df_core['symbol'].n_unique()} symbols, {df_core['bar_open_ts'].min()}..{df_core['bar_open_ts'].max()}",
        flush=True,
    )

    # Step 2: Causal PIT liquid symbol union (ever in rolling 14d top-100 quote_volume, zero full-sample look-ahead)
    if not skip_metrics:
        sym_liq = (
            df_core.sort(["symbol", "bar_open_ts"])
            .with_columns(
                pl.col("quote_volume")
                .rolling_median(window_size=42, min_samples=1)
                .over("symbol")
                .alias("__qv_14d__")
            )
            .with_columns(
                pl.col("__qv_14d__")
                .rank(method="ordinal", descending=True)
                .over("bar_open_ts")
                .alias("__qv_rk__")
            )
            .filter((pl.col("__qv_rk__") <= 100) & (pl.col("__qv_14d__") * 3.0 >= float(metrics_adv_threshold)))
            .select("symbol")
            .unique()
            .join(
                df_core.group_by("symbol").agg(
                    pl.col("bar_open_ts").min().alias("first_ts"),
                    pl.col("bar_open_ts").max().alias("last_ts"),
                ),
                on="symbol",
                how="inner",
            )
            .sort("symbol")
        )
        print(
            f"Downloading daily metrics for {len(sym_liq)} PIT-liquid symbols (ever top-100 rolling 14d qvol >= ${metrics_adv_threshold / 1e6:.1f}M)...",
            flush=True,
        )

        async with httpx.AsyncClient(timeout=20.0, limits=limits) as client:
            for idx, row in enumerate(sym_liq.to_dicts(), start=1):
                sym = str(row["symbol"])
                d0 = max(METRICS_START_DATE, row["first_ts"].date())
                d1 = min(end_date, row["last_ts"].date())
                if d1 < d0:
                    continue
                d_list = [
                    (d0 + timedelta(days=k)).isoformat()
                    for k in range((d1 - d0).days + 1)
                ]
                await _download_symbol_metrics_async(
                    client, sem, sym, d_list, metrics_dir / f"{sym}.parquet"
                )
                if idx % 20 == 0 or idx == len(sym_liq):
                    print(
                        f"  [metrics] {idx}/{len(sym_liq)} symbols done ({sym}: {len(d_list)} days)",
                        flush=True,
                    )

    metric_files = sorted(metrics_dir.glob("*.parquet"))
    m_parts = [pl.read_parquet(str(f)) for f in metric_files]
    m_parts = [p for p in m_parts if len(p) > 0]
    if m_parts:
        df_metrics = pl.concat(m_parts).unique(
            subset=["symbol", "bar_open_ts"], keep="last"
        )
        df_full = df_core.join(
            df_metrics, on=["symbol", "bar_open_ts"], how="left"
        ).sort(["bar_open_ts", "symbol"])
    else:
        df_full = df_core.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("oi_usd"),
            pl.lit(None, dtype=pl.Float64).alias("top_acct_ls"),
            pl.lit(None, dtype=pl.Float64).alias("top_pos_ls"),
            pl.lit(None, dtype=pl.Float64).alias("global_acct_ls"),
            pl.lit(None, dtype=pl.Float64).alias("taker_ls_ratio"),
        )

    RAW_PANEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_full.write_parquet(str(RAW_PANEL_PATH))
    print(
        f"Saved master archive: {RAW_PANEL_PATH} ({len(df_full):,} rows, {df_full['symbol'].n_unique()} symbols)",
        flush=True,
    )
    return RAW_PANEL_PATH
