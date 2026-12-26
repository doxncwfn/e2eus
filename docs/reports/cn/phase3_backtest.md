# Phase 3 Backtest & 13 Pre-Registered Kill Gates — `src/cn/` v1.0

- **Winning Config:** `lgbm_rank H=5`, `EMA=1`, `Rank-IC × WStd`, `lam=0.5`, `opt_c=1.0`, `AUM=10M RMB`
- **Eval Window:** `2017-01-01` → `2024-06-30` (`1817` trading days; **Vault `>= 2024-07-01` STRICTLY LOCKED**)
- **Cumulative Logged Trials:** `245` (`docs/reports/cn/trials.jsonl`)
- **Gates Passed:** **`11 / 13`** | **Elapsed:** `2900.1s`

> **v1.0 Disclosure:** Pure Qlib + DoltHub CSI 1000 weights (no CSRC industry dummies in v1.0; latent sector risk controlled via trailing `242d` `K=20` PCA). Gate 10 `max |ind_active|` is N/A for v1.0.

## 1. Validation `lambda` Calibration (`2017-01..2017-12` ONLY, `lgbm_rank H=5`, `EMA=3`)

| `lambda` | Ex-Ante TE | Realized TE | Net Excess | Net IR | 1W TO | Fails |
|---:|---:|---:|---:|---:|---:|---:|
| `0.5` | `2.46%` | `3.94%` | `+6.25%` | `+1.58` | `8.1x` | `0` |
| `1.0` | `2.43%` | `3.94%` | `+6.19%` | `+1.57` | `8.0x` | `0` |
| `2.0` | `2.38%` | `3.92%` | `+6.12%` | `+1.56` | `8.0x` | `0` |
| `4.0` | `2.31%` | `3.89%` | `+6.02%` | `+1.55` | `8.0x` | `0` |
| `8.0` | `2.21%` | `3.83%` | `+5.91%` | `+1.54` | `7.9x` | `0` |

Selected **`lam_star = 0.5`**.

## 2. Full Dev OOS Sweep (`2017-01..2024-06`, `10M RMB`, `1x` PIT Costs, `opt_c=1.0`)

| Model | EMA | Gross Ex | Net Ex | Net IR | TE | Max Act DD | 1W TO | Cost Cov | Pos Yrs | Fails |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1/N PIT CSI1000` (m20) | — | `+2.77%` | `+2.51%` | `+0.80` | `3.13%` | `-6.19%` | `1.2x` | `10.72x` | `5/8` | `0` |
| `lgbm_rank` | 1 | `+16.40%` | `+10.96%` | `+1.72` | `6.36%` | `-8.81%` | `20.7x` | `3.02x` | `8/8` | `0` |
| `lgbm_rank` | 3 | `+14.31%` | `+10.99%` | `+1.71` | `6.43%` | `-10.94%` | `12.9x` | `4.31x` | `8/8` | `0` |
| `lgbm_rank` | 5 | `+13.51%` | `+10.83%` | `+1.70` | `6.38%` | `-11.57%` | `10.5x` | `5.05x` | `8/8` | `0` |
| `lgbm_huber` | 1 | `+11.20%` | `+1.65%` | `+0.23` | `7.35%` | `-22.31%` | `34.5x` | `1.17x` | `4/8` | `0` |
| `lgbm_huber` | 3 | `+9.02%` | `+3.62%` | `+0.49` | `7.40%` | `-18.64%` | `20.0x` | `1.67x` | `4/8` | `0` |
| `lgbm_huber` | 5 | `+8.05%` | `+3.82%` | `+0.51` | `7.41%` | `-20.27%` | `15.8x` | `1.90x` | `4/8` | `0` |

## 3. Stress & Capacity Tests (`lgbm_rank H=5`, `EMA=1`, `lam=0.5`)

| Scenario | Net Ex Ann | Net IR | TE | Max Act DD | 1W TO | TC Ann | Cost Cov | Fails |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `2x_cost_10M` | `+7.90%` | `+1.30` | `6.07%` | `-9.81%` | `8.9x` | `4.49%` | `2.76x` | `0` |
| `flat_stamp_10bps_10M` | `+10.96%` | `+1.72` | `6.36%` | `-8.81%` | `20.2x` | `5.43%` | `3.02x` | `0` |
| `cap_50M_RMB` | `+9.66%` | `+1.54` | `6.27%` | `-9.21%` | `16.0x` | `5.14%` | `2.88x` | `0` |
| `cap_200M_RMB` | `+8.53%` | `+1.40` | `6.10%` | `-10.35%` | `11.7x` | `4.53%` | `2.88x` | `0` |

## 4. Per-Year Breakdown (`lgbm_rank H=5`, `EMA=1`, `lam=0.5`, `10M RMB`, `1x`)

| Year | Days | Net Excess | Bench Ret | Realized TE | Net IR | Max Active DD | 1W TO | `|β_act|` | `|size_act|` | Blocked B/S |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2017 | 243 | `+7.62%` | `-18.07%` | `4.07%` | `+1.82` | `-1.98%` | `10.1x` | `0.000` | `0.000` | `5515/10434` |
| 2018 | 243 | `+26.45%` | `-36.87%` | `5.33%` | `+4.42` | `-1.90%` | `19.8x` | `0.001` | `0.001` | `2554/9835` |
| 2019 | 244 | `+22.31%` | `+25.67%` | `4.68%` | `+4.29` | `-1.50%` | `34.6x` | `0.000` | `0.001` | `245/543` |
| 2020 | 243 | `+4.22%` | `+19.39%` | `6.97%` | `+0.63` | `-5.06%` | `23.1x` | `0.002` | `0.001` | `193/782` |
| 2021 | 243 | `+4.82%` | `+20.52%` | `9.21%` | `+0.55` | `-8.81%` | `25.9x` | `0.000` | `0.000` | `90/289` |
| 2022 | 242 | `+8.46%` | `-21.58%` | `7.80%` | `+1.08` | `-8.04%` | `14.0x` | `0.000` | `0.000` | `106/217` |
| 2023 | 242 | `+9.54%` | `-6.28%` | `5.34%` | `+1.73` | `-2.75%` | `18.6x` | `0.000` | `0.000` | `38/120` |
| 2024 | 117 | `+3.79%` | `-16.84%` | `5.22%` | `+1.50` | `-2.62%` | `17.4x` | `0.000` | `0.000` | `48/146` |

## 5. Pre-Registered 13 Kill Gates Scorecard

| Gate | Threshold | Result | Status |
|---|---|---|---|
| 1. Net Excess Ann Return (1x) | `>= +8.0%` | `+10.96%` | **PASS** |
| 2. Net Information Ratio (1x) | `>= 1.50` | `+1.72` | **PASS** |
| 3. 2x Cost Stress Net IR | `>= 0.75` | `+1.30` | **PASS** |
| 4. Cost Coverage (Gross/TC) | `>= 2.0x` | `3.02x` | **PASS** |
| 5. Realized Ann Tracking Error | `3.5% - 8.0%` | `6.36%` | **PASS** |
| 6. Max Active Drawdown | `<= 8.0%` | `-8.81%` | **FAIL** |
| 7. Ann 1-Way Turnover | `<= 15.0x` | `20.66x` | **FAIL** |
| 8. Positive Calendar Years | `>= 75%` (`>=6/8`) | `8/8` (`100.0%`) | **PASS** |
| 9. Beats Naive 1/N PIT CSI1000 | `> +0.80` | `+1.72` | **PASS** |
| 10. Active Exposure Audit | `|β|<=0.05, |sz|<=0.20` (ind N/A v1.0) | `|β|=0.0006, |sz|=0.0004` | **PASS** |
| 11. Sp & Pe IC NW `t` (`lags=4`) | `both >0 & t>=3.0` | `Sp t=+18.57, Pe t=+11.40` | **PASS** |
| 12. Deflated IR (`DSR/DIR`) | `>= 0.95` | `0.9719` (`N=245`) | **PASS** |
| 13. Clarabel & Self-Financing | `0 fails, cash>=0` | `0 fails, min_cash=0.000000` | **PASS** |

**Overall Verdict:** **`11 / 13` PASS** — **HOLD — DO NOT UNSEAL VAULT without resolving failed gates**
