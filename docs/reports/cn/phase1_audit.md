# Phase 1 Data Hygiene & Survivorship Audit — `src/cn/` v1.0 (Pure Qlib + DoltHub Weights)

- **Architecture:** Pure `chenditc/investment_data` Qlib binary + DoltHub official monthly `ts_index_weight` (BaoStock network calls removed due to IP blacklist `10001011`).
- **Qlib Release Tag:** `2026-12-21` (`sha256: sha256:3d90ff535eba8...`)
- **Vault Lock Verified:** `max(trade_date) = 2024-06-28` (`< 2024-07-01`), `max(exit_date) = 2024-06-28` (`< 2024-07-01`)
- **Dev Panel (`cn_dev_panel_h5.parquet`):** `5,777,461` rows, `2816` symbols, `2551` trading days
- **Features Built:** `36` raw + `36` `gr_*` GaussRank features
- **Weight Fallback Dates (>45d gap):** `0` (sample: `[]`)

## Hygiene Gates Summary

| Gate | Metric | Threshold | Result | Status |
|---|---|---|---|---|
| 1. Delisted Canaries | Present & `is_terminal_day=True` | `5 / 5` | `5 / 5` | PASS |
| 2. Offline BaoStock Close Diff | Median rel diff (`93` syms, `270,183` rows) | `< 1e-3` | `2.56e-08` (p99 `8.41e-08`) | PASS |
| 3. Benchmark Weight Drift | Corr vs `SH000852` (`2015-06..2024-06`) | `>= 0.995` | `0.99965` (MAE `1.58 bps/d`) | PASS |
| 4. Zero `BJ*` Tickers | Count in Dev panel | `0` | `0` | PASS |
| 5. QR Residual Orthogonality | `max |X^T r_res|` | `< 1e-8` | Verified in `residualize_cn_targets` | PASS |

> **Amount Unit Check (Offline BaoStock):** median `bao_amount_rmb / qlib_amount` = `1000.000` → applied scale **`x1000`** to `qlib_amount`.

## Canary Delisted Verification

| Symbol | Rows | First Date | Last Date | `is_terminal_day` |
|---|---:|---|---|---|
| `SH600005` | 758 | `2014-01-02` | `2017-02-13` | `True` |
| `SH600074` | 1,558 | `2014-01-02` | `2020-05-26` | `True` |
| `SH600614` | 1,835 | `2014-01-02` | `2021-07-14` | `True` |
| `SZ000018` | 1,467 | `2014-01-02` | `2020-01-06` | `True` |
| `SZ002260` | 2,057 | `2014-01-02` | `2022-06-16` | `True` |

## `in_csi1000` Dev Universe & Label Hygiene (`2015-06..2024-06`)

- Total `in_csi1000` rows: `2,207,984` | `can_buy`: `1,981,969` (`89.8%`)
- Suspended rows (`vol==0` or `amt==0`): `77,778` (`3.52%`)
- Official/drifted `bench_weight > 0` coverage: `2,207,984 / 2,207,984` (`100.00%`)
- `H=5` Labels: valid `y_huber` (`can_buy`) = `1,971,409` | unfilled = `82,409` | rolled_forward = `16,602` | delist_truncated = `15`

| Year | Days | Avg CSI1000 Names | `can_buy` % | Suspended % | Weight % | Rel Turn % |
|---:|---:|---:|---:|---:|---:|---:|
| 2015 | 146 | 1000.3 | 76.2% | 17.44% | 100.0% | 82.6% |
| 2016 | 244 | 1000.0 | 90.2% | 8.31% | 100.0% | 91.7% |
| 2017 | 244 | 1000.0 | 88.0% | 7.17% | 100.0% | 92.8% |
| 2018 | 243 | 1000.0 | 76.9% | 5.24% | 100.0% | 94.8% |
| 2019 | 244 | 1000.0 | 85.5% | 0.22% | 100.0% | 99.8% |
| 2020 | 243 | 1000.0 | 93.6% | 0.19% | 100.0% | 99.8% |
| 2021 | 243 | 1000.0 | 92.6% | 0.14% | 100.0% | 99.9% |
| 2022 | 242 | 1000.0 | 97.2% | 0.10% | 100.0% | 99.9% |
| 2023 | 242 | 999.9 | 98.1% | 0.05% | 100.0% | 100.0% |
| 2024 | 117 | 999.9 | 98.8% | 0.09% | 100.0% | 99.9% |
