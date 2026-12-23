"""Section 2: Point-in-time universe split into can_open vs exit_only + HTB screen."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from e2eus.config import (
    ADV_WINDOW,
    ENTRY_RANK,
    EXIT_RANK,
    HTB_ADV_MIN,
    HTB_MKTCAP_QUANTILE,
    HTB_VOL_ANN_THRESHOLD,
    MIN_HISTORY_DAYS,
    MIN_RAW_PRICE,
    TRADING_DAYS_PER_YEAR,
)


def _apply_hysteresis_buffer(
    dates: np.ndarray,
    permnos: np.ndarray,
    ranks: np.ndarray,
    entry_rank: int = ENTRY_RANK,
    exit_rank: int = EXIT_RANK,
) -> tuple[np.ndarray, np.ndarray]:
    """Legacy simple hysteresis loop on already-ranked (date, rank, permno) rows."""
    n = len(dates)
    in_univ = np.zeros(n, dtype=bool)
    is_exiting = np.zeros(n, dtype=bool)
    if n == 0:
        return in_univ, is_exiting

    prev_universe: set[int] = set()
    start = 0
    while start < n:
        cur_date = dates[start]
        end = start
        while end < n and dates[end] == cur_date:
            end += 1

        next_universe: set[int] = set()
        for idx in range(start, end):
            p = int(permnos[idx])
            r = int(ranks[idx])
            if p in prev_universe:
                if r <= exit_rank:
                    in_univ[idx] = True
                    next_universe.add(p)
                else:
                    is_exiting[idx] = True
            else:
                if r <= entry_rank:
                    in_univ[idx] = True
                    next_universe.add(p)

        prev_universe = next_universe
        start = end

    return in_univ, is_exiting


def compute_hysteresis_on_ranked(
    ranked_df: pl.DataFrame,
    entry_rank: int = ENTRY_RANK,
    exit_rank: int = EXIT_RANK,
) -> pl.DataFrame:
    """Apply hysteresis buffer directly to a DataFrame with (dlycaldt, permno, adv_rank)."""
    ordered = ranked_df.sort(["dlycaldt", "adv_rank", "permno"])
    dates = ordered["dlycaldt"].to_numpy()
    permnos = ordered["permno"].to_numpy()
    ranks = ordered["adv_rank"].to_numpy()

    in_univ, is_exiting = _apply_hysteresis_buffer(
        dates=dates,
        permnos=permnos,
        ranks=ranks,
        entry_rank=entry_rank,
        exit_rank=exit_rank,
    )
    return ordered.with_columns(
        pl.Series("in_universe", in_univ),
        pl.Series("is_exiting", is_exiting),
    )


def _apply_can_open_exit_only_loop(
    dates_py: list[date],
    boundaries: list[int],
    permnos: np.ndarray,
    entry_eligible: np.ndarray,
    entry_adv_rank: np.ndarray,
    entry_rank: int,
    exit_rank: int,
    held_permnos_by_date: dict[date, set[int]] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split universe into ``can_open`` vs ``exit_only`` (Phase 2 Step 0.1).

    Rules:
      - ``can_open``: passes ALL filters today (``entry_eligible == True``) AND is inside
        the ``entry_rank / exit_rank`` (1000 / 1200) hysteresis buffer:
          * Not in ``prev_buffer`` -> enters iff ``entry_eligible`` and ``adv_rank <= entry_rank``.
          * In ``prev_buffer`` -> stays iff ``entry_eligible`` and ``adv_rank <= exit_rank``.
      - ``is_exiting``: was in ``prev_buffer`` yesterday, NOT ``can_open`` today.
      - ``exit_only``: held today (``permno in held_permnos_by_date[dt]``, i.e. ``w != 0``)
        AND NOT ``can_open``. Held names remain in ``in_risk_universe = can_open | exit_only``
        until ``w = 0`` (or delisting).
    """
    n = len(permnos)
    can_open = np.zeros(n, dtype=bool)
    is_exiting = np.zeros(n, dtype=bool)
    exit_only = np.zeros(n, dtype=bool)
    if n == 0:
        return can_open, is_exiting, exit_only

    prev_buffer: set[int] = set()
    held_map = held_permnos_by_date or {}

    for di, dt in enumerate(dates_py):
        s = boundaries[di]
        e = boundaries[di + 1]

        p_slice = permnos[s:e]  # strictly sorted ascending
        elig_slice = entry_eligible[s:e]
        rank_slice = entry_adv_rank[s:e]

        next_buffer: set[int] = set()

        # 1) Determine can_open among today's entry_eligible names
        elig_local = np.flatnonzero(elig_slice & (rank_slice > 0))
        for li in elig_local:
            p = int(p_slice[li])
            r = int(rank_slice[li])
            if p in prev_buffer:
                if r <= exit_rank:
                    can_open[s + li] = True
                    next_buffer.add(p)
            else:
                if r <= entry_rank:
                    can_open[s + li] = True
                    next_buffer.add(p)

        # 2) Any name in prev_buffer that is NOT can_open today is exiting the buffer
        if prev_buffer:
            dropped = prev_buffer - next_buffer
            if dropped:
                drop_arr = np.fromiter(dropped, dtype=p_slice.dtype, count=len(dropped))
                pos = np.searchsorted(p_slice, drop_arr)
                in_bounds = pos < len(p_slice)
                valid_pos = pos[in_bounds]
                matched = p_slice[valid_pos] == drop_arr[in_bounds]
                for li in valid_pos[matched]:
                    is_exiting[s + li] = True

        # 3) Held names (w != 0) that are NOT can_open today are exit_only
        held_today = held_map.get(dt)
        if held_today:
            held_arr = np.fromiter(held_today, dtype=p_slice.dtype, count=len(held_today))
            pos = np.searchsorted(p_slice, held_arr)
            in_bounds = pos < len(p_slice)
            valid_pos = pos[in_bounds]
            matched = p_slice[valid_pos] == held_arr[in_bounds]
            for li in valid_pos[matched]:
                if not can_open[s + li]:
                    exit_only[s + li] = True

        prev_buffer = next_buffer

    return can_open, is_exiting, exit_only


def build_universe(
    df_clean: pl.DataFrame,
    entry_rank: int = ENTRY_RANK,
    exit_rank: int = EXIT_RANK,
    min_raw_price: float = MIN_RAW_PRICE,
    min_history_days: int = MIN_HISTORY_DAYS,
    adv_window: int = ADV_WINDOW,
    held_permnos_by_date: dict[date, set[int]] | None = None,
) -> pl.DataFrame:
    """Construct strictly point-in-time daily universe split into ``can_open`` and ``exit_only``.

    Columns returned for active risk-set rows (``can_open | is_exiting | exit_only``):
      - ``can_open``: passes all filters today AND inside 1000/1200 hysteresis buffer
      - ``exit_only``: held (in ``held_permnos_by_date``) AND NOT ``can_open``
      - ``is_exiting``: was in prior day's ``can_open`` buffer, dropped today
      - ``in_universe``: alias for ``can_open`` (used for cross-sectional features/GaussRank/HTB)
      - ``is_held_persist``: alias for ``exit_only``
      - ``in_risk_universe``: ``can_open | exit_only`` (held names remain in risk & P&L until w=0)
      - ``is_htb``: short-only restriction flag evaluated cross-sectionally on ``can_open`` names
    """
    ann_factor = float(np.sqrt(TRADING_DAYS_PER_YEAR))

    active = (
        df_clean.filter(pl.col("dlydelflg") == "N")
        .sort(["permno", "dlycaldt"])
        .with_columns(
            pl.col("dlyret_clean")
            .is_not_null()
            .cast(pl.Int32)
            .cum_sum()
            .shift(1, fill_value=0)
            .over("permno")
            .alias("prior_valid_ret_days"),
            pl.col("adj_dollar_vol")
            .rolling_mean(window_size=adv_window, min_samples=adv_window)
            .over("permno")
            .alias("adv_20"),
            (
                pl.col("dlyret_clean")
                .rolling_std(window_size=adv_window, min_samples=adv_window)
                .over("permno")
                * ann_factor
            ).alias("vol_20_ann"),
        )
    )

    step1_ok = pl.col("is_common_raw")
    step2_ok = (
        step1_ok
        & pl.col("dlyprc").is_not_null()
        & pl.col("dlyopen").is_not_null()
        & pl.col("dlyret_clean").is_not_null()
        & (pl.col("dlyprcflg") != "BA")
        & (pl.col("dlyprc") > 0.0)
        & (pl.col("dlyopen") > 0.0)
    )
    entry_elig_expr = (
        step2_ok
        & (pl.col("dlyprc") >= min_raw_price)
        & (pl.col("prior_valid_ret_days") >= min_history_days)
        & pl.col("adv_20").is_not_null()
        & (pl.col("adv_20") > 0.0)
    )

    active = active.with_columns(
        entry_elig_expr.fill_null(False).alias("entry_eligible"),
    )

    entry_ranks = (
        active.filter(pl.col("entry_eligible"))
        .select(["dlycaldt", "permno", "adv_20"])
        .sort(["dlycaldt", "adv_20", "permno"], descending=[False, True, False])
        .with_columns(
            pl.col("permno").cum_count().over("dlycaldt").cast(pl.Int32).alias("adv_rank")
        )
        .select(["dlycaldt", "permno", "adv_rank"])
    )

    ordered = (
        active.select(
            [
                "permno",
                "dlycaldt",
                "adv_20",
                "vol_20_ann",
                "mktcap",
                "entry_eligible",
            ]
        )
        .join(entry_ranks, on=["dlycaldt", "permno"], how="left")
        .with_columns(pl.col("adv_rank").fill_null(0).cast(pl.Int32))
        .sort(["dlycaldt", "permno"])
    )

    n = len(ordered)
    if n == 0:
        return ordered.with_columns(
            pl.lit(False).alias("can_open"),
            pl.lit(False).alias("exit_only"),
            pl.lit(False).alias("in_universe"),
            pl.lit(False).alias("is_exiting"),
            pl.lit(False).alias("is_held_persist"),
            pl.lit(False).alias("in_risk_universe"),
            pl.lit(False).alias("is_htb"),
        )

    dates_np = ordered["dlycaldt"].to_numpy()
    boundaries = [0]
    if n > 1:
        boundaries.extend((np.flatnonzero(dates_np[1:] != dates_np[:-1]) + 1).tolist())
    boundaries.append(n)
    dates_py = [ordered["dlycaldt"][boundaries[i]] for i in range(len(boundaries) - 1)]

    permnos_np = ordered["permno"].to_numpy()
    elig_np = ordered["entry_eligible"].to_numpy()
    rank_np = ordered["adv_rank"].to_numpy()

    can_open, is_exiting, exit_only = _apply_can_open_exit_only_loop(
        dates_py=dates_py,
        boundaries=boundaries,
        permnos=permnos_np,
        entry_eligible=elig_np,
        entry_adv_rank=rank_np,
        entry_rank=entry_rank,
        exit_rank=exit_rank,
        held_permnos_by_date=held_permnos_by_date,
    )

    buffered = ordered.with_columns(
        pl.Series("can_open", can_open, dtype=pl.Boolean),
        pl.Series("exit_only", exit_only, dtype=pl.Boolean),
        pl.Series("in_universe", can_open, dtype=pl.Boolean),
        pl.Series("is_exiting", is_exiting, dtype=pl.Boolean),
        pl.Series("is_held_persist", exit_only, dtype=pl.Boolean),
    ).with_columns(
        (pl.col("can_open") | pl.col("exit_only")).alias("in_risk_universe"),
        pl.when(pl.col("adv_rank") > 0).then(pl.col("adv_rank")).otherwise(pl.lit(None, dtype=pl.Int32)).alias("adv_rank"),
    ).filter(pl.col("can_open") | pl.col("is_exiting") | pl.col("exit_only"))

    # HTB short-only flag evaluated cross-sectionally on active can_open (in_universe) names
    mktcap_cut = (
        buffered.filter(pl.col("can_open"))
        .group_by("dlycaldt")
        .agg(
            pl.col("mktcap").quantile(HTB_MKTCAP_QUANTILE).alias("__mktcap_q10__")
        )
    )

    out = (
        buffered.join(mktcap_cut, on="dlycaldt", how="left")
        .with_columns(
            (
                (
                    (pl.col("mktcap") <= pl.col("__mktcap_q10__"))
                    & (pl.col("vol_20_ann") > HTB_VOL_ANN_THRESHOLD)
                )
                | (pl.col("adv_20") < HTB_ADV_MIN)
            )
            .fill_null(False)
            .alias("is_htb")
        )
        .drop("__mktcap_q10__")
        .sort(["dlycaldt", "permno"])
    )
    return out
