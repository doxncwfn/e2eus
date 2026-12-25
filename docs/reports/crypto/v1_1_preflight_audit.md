# Crypto `v1.1` Pre-Flight Hygiene & Ex-2021 Audit (`Dev 2021-01..2025-06`, Vault Strictly Locked)

> **Vault Guard:** `allow_vault=False` (`max(bar_open_ts) = 2025-06-30 16:00:00+00:00` `< 2025-07-01`).
> **DECISION GATE VERDICT:** **STOP — BOTH CHECK #1 (FUNDING TIMESTAMP JITTER) AND CHECK #2 (ZOMBIE DELISTED BARS / MID-HISTORY GAPS) REVEALED REAL BUGS.** Patch both bugs, verify `tests/crypto/test_funding_causality.py`, and re-run corrected Phase 3 baseline before designing `v1.1`.

## 1. Check #1 — Funding-Rate Timestamp Causality Audit (**BUG FOUND**)

- **Root cause (`src/crypto/ingest.py`):** `_aggregate_1h_to_8h` mapped settlements with `((calc_time_ms - 1) // _BAR_MS) * _BAR_MS`. Raw Binance Vision `fundingRate` CSVs have `+1ms..+10ms` clock jitter (`1577923200002` = `2020-01-02 00:00:00.002 UTC`). Subtracting only `1 ms` pushed any timestamp with `>= 2 ms` jitter **+1 bar forward** into `[t, t+8h)` instead of settling bar `[t-8h, t)`.
- **`BTCUSDT` Dev impact (`6,024` bars):** `funding_count == 0`: **`1,103` (18.3%)**, `funding_count == 1`: `3,819` (63.4%), `funding_count == 2`: **`1,102` (18.3%)**.
- **Consequence:** When `w_t*` is chosen at `bar_close_ts` (`00:00:00`), the `00:00:00.002` funding settlement had ALREADY occurred at `t`, yet was shifted into bar `t+1` and credited to `w_t*` as future funding PnL.

### Raw `BTCUSDT-fundingRate-2020-01.csv` Evidence (first 10 lines)
```csv
calc_time,funding_interval_hours,last_funding_rate
1577836800000,8,-0.00012359
1577865600000,8,-0.00012383
1577894400000,8,-0.00009664
1577923200002,8,0.00003662
1577952000000,8,0.00010000
1577980800000,8,0.00000104
1578009600000,8,-0.00001664
1578038400000,8,-0.00001553
1578067200001,8,0.00010000
```

### 5 Concrete Bar-by-Bar Examples (Pre-Fix Archive)

| Symbol | `bar_open_ts` (`t`) | `bar_close_ts` (`t`) | `funding_sum[t]` (`fc`) | Feature Window at `t` | Execution & Credited Funding (`t+1`) | Note |
|---|---|---|---|---|---|---|
| `BTCUSDT` | `2020-01-01 16:00:00+00:00` | `2020-01-02 00:00:00+00:00` | `null` (`fc=0`) | `funding_sum[<=t]` | `open[t+1]=7197.57000` (`2020-01-02 00:00:00+00:00`), credited `funding_sum[t+1]=+0.000137` (`fc=2`) | BUG: `+2ms` jitter shifted `00:00:00.002` into bar `t+1` |
| `BTCUSDT` | `2020-01-02 00:00:00+00:00` | `2020-01-02 08:00:00+00:00` | `+0.000137` (`fc=2`) | `funding_sum[<=t]` | `open[t+1]=7107.53000` (`2020-01-02 08:00:00+00:00`), credited `funding_sum[t+1]=+0.000001` (`fc=1`) | BUG: `+2ms` jitter shifted `00:00:00.002` into bar `t+1` |
| `BTCUSDT` | `2020-01-02 00:00:00+00:00` | `2020-01-02 08:00:00+00:00` | `+0.000137` (`fc=2`) | `funding_sum[<=t]` | `open[t+1]=7107.53000` (`2020-01-02 08:00:00+00:00`), credited `funding_sum[t+1]=+0.000001` (`fc=1`) | BUG: `fc=2` combines `00:00:00.002` + `08:00:00.000` |
| `VOXELUSDT` | `2025-04-22 00:00:00+00:00` | `2025-04-22 08:00:00+00:00` | `-0.016484` (`fc=9`) | `funding_sum[<=t]` | `open[t+1]=0.06717` (`2025-04-22 08:00:00+00:00`), credited `funding_sum[t+1]=-0.004108` (`fc=8`) | Variable funding (`fc=9`) |
| `VOXELUSDT` | `2025-04-23 08:00:00+00:00` | `2025-04-23 16:00:00+00:00` | `-0.001125` (`fc=9`) | `funding_sum[<=t]` | `open[t+1]=0.06909` (`2025-04-23 16:00:00+00:00`), credited `funding_sum[t+1]=-0.002185` (`fc=8`) | Variable funding (`fc=9`) |

## 2. Check #2 — `FTTUSDT` & `LUNAUSDT` Delisting / Zombie Bars / Gap Audit (**BUG FOUND**)

- **`FTTUSDT` (`3,519` Dev rows):** `terminal=0` because Binance Vision kept emitting **`2,879` synthetic zero-volume flat-price bars** (`open = close = 1.59, quote_volume = 0.0, funding_sum = 0.0001/null`) from `2022-11-14 08:00:00+00:00` through `2025-06-30 16:00:00+00:00`! Inside `dev_panel_h9` `in_universe`: `2022-11-11 08:00:00+00:00 .. 2022-11-21 00:00:00+00:00 (30 bars)`.
- **`LUNAUSDT` (`1,396` Dev rows):** Correctly flagged `terminal=1` on `2022-05-13 00:00:00+00:00`, but had mid-history timestamp gaps (`2022-03-01` 80h, `2022-04-03` 56h) without segment reset.
- **All Dev zombie symbols (`>= 3` zero-volume bars):** **`62`** symbols (top: `BTCSTUSDT` 4,715, `SCUSDT` 3,328, `FTTUSDT` 2,879, `RAYUSDT` 2,876, `CVCUSDT` 2,695).
- **Zero-volume bars currently inside `dev_panel_h9` `in_universe`:** `248` (hysteresis prevented entry into dead bars once ADV fell, EXCEPT trailing exit window & `mark_terminal_bars` failed to fire `-50 bps` delist penalty on `FTTUSDT`/zombie symbols).
- **Mid-history timestamp gaps `>= 24h` (`>= 3` bars) in Dev:** **`100`** symbol-gap events (`TLMUSDT` 712h, `ICPUSDT` 632h, 48 symbols 80h on `2022-02-25..03-01`, 49 symbols 56h on `2022-03-31..04-03`, `MAVIAUSDT` 24h on `2025-03-25..26`).
- **`backtest.py` silent skip bug:** If a held symbol vanished on `exec_ts` (`info is None`), the loop executed `continue` without charging a forced liquidation penalty.

### `FTTUSDT` Around Nov 2022 Crash (sample)
```text
shape: (7, 5)
┌─────────────────────────┬────────┬────────┬──────────────┬─────────────┐
│ bar_open_ts             ┆ open   ┆ close  ┆ quote_volume ┆ funding_sum │
│ ---                     ┆ ---    ┆ ---    ┆ ---          ┆ ---         │
│ datetime[ms, UTC]       ┆ f64    ┆ f64    ┆ f64          ┆ f64         │
╞═════════════════════════╪════════╪════════╪══════════════╪═════════════╡
│ 2022-11-13 00:00:00 UTC ┆ 2.1027 ┆ 2.0745 ┆ 2.9691e8     ┆ -0.016313   │
│ 2022-11-13 08:00:00 UTC ┆ 2.0719 ┆ 1.791  ┆ 2.5758e8     ┆ -0.011697   │
│ 2022-11-13 16:00:00 UTC ┆ 1.791  ┆ 1.4758 ┆ 1.9013e8     ┆ -0.063287   │
│ 2022-11-14 00:00:00 UTC ┆ 1.4758 ┆ 1.59   ┆ 8.8870e7     ┆ -0.036398   │
│ 2022-11-14 08:00:00 UTC ┆ 1.59   ┆ 1.59   ┆ 0.0          ┆ 0.0001      │
│ 2022-11-14 16:00:00 UTC ┆ 1.59   ┆ 1.59   ┆ 0.0          ┆ null        │
│ 2022-11-15 00:00:00 UTC ┆ 1.59   ┆ 1.59   ┆ 0.0          ┆ 0.0001      │
└─────────────────────────┴────────┴────────┴──────────────┴─────────────┘
```
### `FTTUSDT` Around Sep 2023 (still synthetic flat `1.59`, `quote_volume=0.0`)
```text
shape: (7, 5)
┌─────────────────────────┬──────┬───────┬──────────────┬─────────────┐
│ bar_open_ts             ┆ open ┆ close ┆ quote_volume ┆ funding_sum │
│ ---                     ┆ ---  ┆ ---   ┆ ---          ┆ ---         │
│ datetime[ms, UTC]       ┆ f64  ┆ f64   ┆ f64          ┆ f64         │
╞═════════════════════════╪══════╪═══════╪══════════════╪═════════════╡
│ 2023-09-20 00:00:00 UTC ┆ 1.59 ┆ 1.59  ┆ 0.0          ┆ 0.0001      │
│ 2023-09-20 08:00:00 UTC ┆ 1.59 ┆ 1.59  ┆ 0.0          ┆ 0.0001      │
│ 2023-09-20 16:00:00 UTC ┆ 1.59 ┆ 1.59  ┆ 0.0          ┆ null        │
│ 2023-09-21 00:00:00 UTC ┆ 1.59 ┆ 1.59  ┆ 0.0          ┆ 0.0002      │
│ 2023-09-21 08:00:00 UTC ┆ 1.59 ┆ 1.59  ┆ 0.0          ┆ 0.0001      │
│ 2023-09-21 16:00:00 UTC ┆ 1.59 ┆ 1.59  ┆ 0.0          ┆ 0.0001      │
│ 2023-09-22 00:00:00 UTC ┆ 1.59 ┆ 1.59  ┆ 0.0          ┆ 0.0001      │
└─────────────────────────┴──────┴───────┴──────────────┴─────────────┘
```
### `LUNAUSDT` Final 6 Bars (May 2022)
```text
shape: (6, 5)
┌─────────────────────────┬────────┬────────┬──────────────┬─────────────┐
│ bar_open_ts             ┆ open   ┆ close  ┆ quote_volume ┆ funding_sum │
│ ---                     ┆ ---    ┆ ---    ┆ ---          ┆ ---         │
│ datetime[ms, UTC]       ┆ f64    ┆ f64    ┆ f64          ┆ f64         │
╞═════════════════════════╪════════╪════════╪══════════════╪═════════════╡
│ 2022-05-11 08:00:00 UTC ┆ 4.71   ┆ 2.3962 ┆ 1.3731e10    ┆ -0.009      │
│ 2022-05-11 16:00:00 UTC ┆ 2.3962 ┆ 1.0902 ┆ 4.0322e9     ┆ -0.0075     │
│ 2022-05-12 00:00:00 UTC ┆ 1.09   ┆ 0.1323 ┆ 3.8527e9     ┆ -0.01401    │
│ 2022-05-12 08:00:00 UTC ┆ 0.132  ┆ 0.008  ┆ 1.4587e9     ┆ null        │
│ 2022-05-12 16:00:00 UTC ┆ 0.008  ┆ 0.008  ┆ 0.0          ┆ -0.01       │
│ 2022-05-13 00:00:00 UTC ┆ 0.008  ┆ 0.008  ┆ 0.0          ┆ 0.0001      │
└─────────────────────────┴────────┴────────┴──────────────┴─────────────┘
```
### Top Mid-History Gaps (`>= 24h`) in Dev
```text
shape: (5, 5)
┌──────────────┬─────────────────────────┬───────────┬────────┬────────────────┐
│ prev_ts      ┆ bar_open_ts             ┆ gap_hours ┆ n_syms ┆ sample_syms    │
│ ---          ┆ ---                     ┆ ---       ┆ ---    ┆ ---            │
│ datetime[ms, ┆ datetime[ms, UTC]       ┆ i64       ┆ u32    ┆ list[str]      │
│ UTC]         ┆                         ┆           ┆        ┆                │
╞══════════════╪═════════════════════════╪═══════════╪════════╪════════════════╡
│ 2023-02-28   ┆ 2023-03-30 08:00:00 UTC ┆ 712       ┆ 1      ┆ ["TLMUSDT"]    │
│ 16:00:00 UTC ┆                         ┆           ┆        ┆                │
│ 2022-08-31   ┆ 2022-09-27 00:00:00 UTC ┆ 632       ┆ 1      ┆ ["ICPUSDT"]    │
│ 16:00:00 UTC ┆                         ┆           ┆        ┆                │
│ 2022-02-25   ┆ 2022-03-01 00:00:00 UTC ┆ 80        ┆ 48     ┆ ["FILUSDT",    │
│ 16:00:00 UTC ┆                         ┆           ┆        ┆ "FLMUSDT", …   │
│              ┆                         ┆           ┆        ┆ "GRTU…         │
│ 2022-03-31   ┆ 2022-04-03 00:00:00 UTC ┆ 56        ┆ 49     ┆ ["FILUSDT",    │
│ 16:00:00 UTC ┆                         ┆           ┆        ┆ "FLMUSDT", …   │
│              ┆                         ┆           ┆        ┆ "GMTU…         │
│ 2025-03-25   ┆ 2025-03-26 16:00:00 UTC ┆ 24        ┆ 1      ┆ ["MAVIAUSDT"]  │
│ 16:00:00 UTC ┆                         ┆           ┆        ┆                │
└──────────────┴─────────────────────────┴───────────┴────────┴────────────────┘
```

## 3. Check #3 — Pre-Fix Ex-2021 Breakdown, Correlations & `metrics` Missingness

| Scenario | Window | Net S | Price / Fund Ann | Vol | Max DD | DD/Vol | Calmar | Ann TO |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `carry_taker_5bps` | 2021 | +4.71 | +133.3% / +26.6% | 26.3% | -8.2% | 0.31 | +15.00 | 234.0x |
| `carry_taker_5bps` | 2022 | -0.88 | -12.7% / +9.3% | 12.8% | -17.3% | 1.35 | -0.65 | 63.8x |
| `carry_taker_5bps` | 2023 | +0.59 | +1.5% / +5.6% | 8.7% | -7.7% | 0.88 | +0.66 | 19.0x |
| `carry_taker_5bps` | 2024 | +1.39 | +11.5% / +2.1% | 8.0% | -3.5% | 0.43 | +3.21 | 19.2x |
| `carry_taker_5bps` | 2025H1 | -2.36 | -42.9% / +15.0% | 15.9% | -21.9% | 1.38 | -1.71 | 73.3x |
| `carry_taker_5bps` | Ex-2021 (22–25H1) | -0.35 | -6.0% / +7.0% | 11.1% | -21.9% | 1.98 | -0.18 | 39.6x |
| `carry_taker_5bps` | Full (21–25H1) | +1.55 | +25.0% / +11.4% | 15.8% | -21.9% | 1.38 | +1.12 | 82.8x |
| `orderflow_only_h9` | 2021 | +2.65 | +98.4% / +6.6% | 27.8% | -13.5% | 0.48 | +5.47 | 214.2x |
| `orderflow_only_h9` | 2022 | +0.77 | +26.4% / +0.1% | 16.9% | -12.3% | 0.72 | +1.07 | 111.9x |
| `orderflow_only_h9` | 2023 | +2.04 | +38.3% / +8.3% | 15.8% | -10.2% | 0.64 | +3.17 | 138.4x |
| `orderflow_only_h9` | 2024 | -1.03 | -7.9% / +2.1% | 17.3% | -29.2% | 1.69 | -0.61 | 104.5x |
| `orderflow_only_h9` | 2025H1 | -0.04 | +26.5% / -2.6% | 19.0% | -17.7% | 0.93 | -0.04 | 208.5x |
| `orderflow_only_h9` | Ex-2021 (22–25H1) | +0.45 | +20.0% / +2.6% | 17.0% | -29.2% | 1.71 | +0.26 | 131.0x |
| `orderflow_only_h9` | Full (21–25H1) | +1.12 | +37.4% / +3.5% | 19.9% | -29.2% | 1.46 | +0.77 | 149.5x |
| `comp_ew_taker_5bps` | 2021 | +4.79 | +156.8% / +23.3% | 28.9% | -15.7% | 0.54 | +8.83 | 266.1x |
| `comp_ew_taker_5bps` | 2022 | -0.13 | +2.2% / +6.4% | 13.7% | -13.7% | 1.00 | -0.13 | 81.3x |
| `comp_ew_taker_5bps` | 2023 | +0.35 | -0.8% / +12.5% | 13.9% | -10.8% | 0.78 | +0.45 | 61.9x |
| `comp_ew_taker_5bps` | 2024 | -0.23 | -2.1% / +5.9% | 15.8% | -20.0% | 1.27 | -0.18 | 59.9x |
| `comp_ew_taker_5bps` | 2025H1 | -1.64 | -29.6% / +18.3% | 21.3% | -22.7% | 1.07 | -1.54 | 187.8x |
| `comp_ew_taker_5bps` | Ex-2021 (22–25H1) | -0.33 | -4.4% / +9.7% | 15.6% | -28.7% | 1.84 | -0.18 | 84.7x |
| `comp_ew_taker_5bps` | Full (21–25H1) | +1.38 | +31.4% / +12.7% | 19.5% | -31.3% | 1.61 | +0.85 | 125.0x |
| `ml_taker_5bps_100k` | 2021 | +3.36 | +117.1% / +20.9% | 28.2% | -24.4% | 0.86 | +3.90 | 269.2x |
| `ml_taker_5bps_100k` | 2022 | -0.53 | -6.1% / +6.3% | 14.8% | -21.5% | 1.46 | -0.36 | 64.8x |
| `ml_taker_5bps_100k` | 2023 | +1.65 | +27.2% / +9.7% | 15.6% | -6.8% | 0.43 | +3.81 | 104.7x |
| `ml_taker_5bps_100k` | 2024 | -1.40 | -18.4% / +2.6% | 17.4% | -25.0% | 1.44 | -0.97 | 72.8x |
| `ml_taker_5bps_100k` | 2025H1 | +1.60 | +55.7% / -10.0% | 20.0% | -10.8% | 0.54 | +2.96 | 110.0x |
| `ml_taker_5bps_100k` | Ex-2021 (22–25H1) | +0.16 | +8.7% / +3.9% | 16.6% | -30.8% | 1.85 | +0.09 | 84.9x |
| `ml_taker_5bps_100k` | Full (21–25H1) | +1.17 | +32.7% / +7.7% | 19.8% | -30.8% | 1.55 | +0.75 | 125.8x |
| `ml_rankmad_ablation` | 2021 | +3.33 | +94.1% / +19.9% | 26.1% | -18.3% | 0.70 | +4.75 | 168.7x |
| `ml_rankmad_ablation` | 2022 | +0.32 | +1.0% / +2.7% | 7.0% | -11.3% | 1.61 | +0.20 | 14.1x |
| `ml_rankmad_ablation` | 2023 | +2.32 | +42.1% / +9.2% | 15.9% | -10.0% | 0.63 | +3.70 | 133.8x |
| `ml_rankmad_ablation` | 2024 | -0.87 | -9.9% / +2.5% | 18.2% | -26.8% | 1.47 | -0.59 | 73.0x |
| `ml_rankmad_ablation` | 2025H1 | +1.45 | +53.8% / -10.5% | 20.2% | -10.7% | 0.53 | +2.73 | 112.5x |
| `ml_rankmad_ablation` | Ex-2021 (22–25H1) | +0.70 | +17.1% / +2.6% | 15.5% | -27.1% | 1.75 | +0.40 | 79.1x |
| `ml_rankmad_ablation` | Full (21–25H1) | +1.51 | +34.2% / +6.5% | 18.4% | -27.1% | 1.47 | +1.02 | 99.0x |

### Daily Return Correlation Matrix — Full Dev (`2021–2025H1`)
| | `carry_taker_5bps` | `orderflow_only_h9` | `ml_rankmad_ablation` |
|---|---:|---:|---:|
| `carry_taker_5bps` | +1.000 | +0.260 | +0.328 |
| `orderflow_only_h9` | +0.260 | +1.000 | +0.403 |
| `ml_rankmad_ablation` | +0.328 | +0.403 | +1.000 |

### Daily Return Correlation Matrix — Ex-2021 (`2022–2025H1`)
| | `carry_taker_5bps` | `orderflow_only_h9` | `ml_rankmad_ablation` |
|---|---:|---:|---:|
| `carry_taker_5bps` | +1.000 | +0.034 | +0.007 |
| `orderflow_only_h9` | +0.034 | +1.000 | +0.423 |
| `ml_rankmad_ablation` | +0.007 | +0.423 | +1.000 |

### `metrics` Non-Null Coverage Inside Dev Universe (`dev_panel_h9`)
| Year | Universe Bar-Symbols | `oi_usd` | `top_pos_ls` | `d_taker_ls_24h` |
|---:|---:|---:|---:|---:|
| 2021 | 79,133 | 9.2% | 8.9% | 8.7% |
| 2022 | 78,129 | 96.8% | 17.8% | 67.7% |
| 2023 | 78,403 | 96.2% | 96.2% | 96.2% |
| 2024 | 79,283 | 96.3% | 96.3% | 96.2% |
| 2025 | 39,123 | 94.0% | 93.8% | 94.0% |

- **Missingness handling:** `ridge` uses `impute_for_linear=True` (`NaN -> 0.0` before `StandardScaler` + `Ridge`), while `lgbm_huber` uses LightGBM's native `NaN` split routing. `positioning` had negative SpIC (`-0.0129`) in Phase 2; we will test dropping `positioning` on the corrected baseline in Step 5.

## Next Action (Per Decision Gate)
1. Patch `src/crypto/ingest.py` (`calc_time_ms - 60_000`) & re-download only `fundingRate` zips to fix `um_8h_raw_2020_2026.parquet`.
2. Patch `universe.py`, `labels.py`, `features.py`, `backtest.py` for zero-volume zombie bars, `segment_id` gap resets (`>= 3` bars), and vanished-symbol forced liquidation.
3. Add `tests/crypto/test_funding_causality.py` and confirm full `pytest` green.
4. Re-run corrected Phase 3 baseline (`docs/reports/crypto/v1_0_corrected_baseline.md`) and **STOP** before designing `v1.1`.
