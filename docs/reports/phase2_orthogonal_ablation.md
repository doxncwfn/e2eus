# Phase 2: 4-Way Orthogonal Data Ablation (`2005–2017` Dev OOS)

- **Window:** `2005-01-01..2017-12-31` (`allow_locked_test=False`, zero rows `>= 2018-01-01`).
- **Spec:** `v3.2.1` quoted half-spread costs + `v3.3` optimizer (`linear_cost_decay=0.8`), `$25M` AUM primary, Clarabel conic solver.
- **Isolation:** Phase 1 `is_htb` for all 4-way ablation runs; `has_shortint` excluded from all model features; LightGBM native `NaN`, Ridge strictly causal same-date `can_open` median (and `0.0` on `gr_*`).
- **Cumulative trial count (`docs/reports/phase2_trials.jsonl`):** `1340` (started at `494`).
- **Benchmark (`rev_mom` `$25M`, `is_htb`, `v3.3`):** Net Sharpe `-0.039`, Gross Sharpe `+0.096`, 2W TO `4.0x`.

## 1. 4-Way Ablation Table (`2005–2017` Dev OOS, `$25M`, Phase 1 `is_htb`)

| Model | Feature Set | #Cols | Rank IC | NW t | %Pos Yr | Top500 Ret | 2W TO | Grs/TO (bps) | Cost/TO (bps) | Cov | Net S | Net S 13–17 | Max DD | ΔS vs rev_mom [95% CI] | ΔS vs OHLCV [95% CI] | Solver (Opt/Inacc/Infeas/Fail) | Gates |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|
| RIDGE | OHLCV | 25 | +0.01487 | 8.47 | 92% | 119.1% | 5.7x | 8.85 | 7.29 | 1.21x | +0.094 | +0.117 | -2.25% | +0.133 [-0.495, +0.817] | +0.000 [+0.000, +0.000] | 3271/0/0/0 | **FAIL** (FPPFF) |
| RIDGE | OHLCV + Compustat | 39 | +0.01893 | 11.04 | 100% | 116.0% | 14.3x | 12.85 | 7.92 | 1.62x | +0.362 | -0.854 | -7.05% | +0.401 [-0.379, +1.159] | +0.268 [-0.315, +0.773] | 3271/0/0/0 | **FAIL** (PPPFF) |
| RIDGE | OHLCV + Short Interest | 33 | +0.01695 | 9.92 | 100% | 116.9% | 9.4x | 20.92 | 7.47 | 2.80x | +0.602 | +0.852 | -4.51% | +0.640 [-0.092, +1.375] | +0.507 [+0.101, +0.889] | 3271/0/0/0 | **FAIL** (PPPPF) |
| RIDGE | OHLCV + Compustat + Short Interest | 47 | +0.02073 | 12.24 | 100% | 113.5% | 15.7x | 16.01 | 7.78 | 2.06x | +0.578 | +0.181 | -4.92% | +0.617 [-0.115, +1.386] | +0.484 [-0.083, +0.984] | 3271/0/0/0 | **FAIL** (PPPPF) |
| LGBM | OHLCV | 25 | +0.02649 | 17.70 | 100% | 114.5% | 93.0x | 20.68 | 9.94 | 2.08x | +1.569 | +0.688 | -7.59% | +1.608 [+1.030, +2.218] | +0.000 [+0.000, +0.000] | 3271/0/0/0 | **PASS** (PPPPP) |
| LGBM | OHLCV + Compustat | 39 | +0.02725 | 18.00 | 100% | 113.8% | 80.7x | 23.71 | 10.08 | 2.35x | +1.664 | +0.761 | -6.82% | +1.703 [+1.024, +2.423] | +0.095 [-0.315, +0.499] | 3271/0/0/0 | **PASS** (PPPPP) |
| LGBM | OHLCV + Short Interest | 33 | +0.02941 | 20.08 | 100% | 111.2% | 96.0x | 26.75 | 10.07 | 2.66x | +2.266 | +1.216 | -8.00% | +2.305 [+1.695, +2.939] | +0.697 [+0.298, +1.087] | 3271/0/0/0 | **PASS** (PPPPP) |
| LGBM | OHLCV + Compustat + Short Interest | 47 | +0.03016 | 20.44 | 100% | 110.8% | 86.9x | 27.90 | 9.84 | 2.83x | +2.300 | +1.275 | -7.52% | +2.338 [+1.624, +3.079] | +0.730 [+0.286, +1.208] | 3271/0/0/0 | **PASS** (PPPPP) |

## 2. Research Gate Verdict by Feature Set

- **OHLCV:** **PASS** (best model: `LGBM`, Net Sharpe `+1.569`, gates `PPPPP`).
- **OHLCV + Compustat:** **PASS** (best model: `LGBM`, Net Sharpe `+1.664`, gates `PPPPP`).
- **OHLCV + Short Interest:** **PASS** (best model: `LGBM`, Net Sharpe `+2.266`, gates `PPPPP`).
- **OHLCV + Compustat + Short Interest:** **PASS** (best model: `LGBM`, Net Sharpe `+2.300`, gates `PPPPP`).

## 3. HTB Sensitivity & Capacity/Cost Stress (`LGBM`, `OHLCV + Compustat + Short Interest`)

| Scenario | HTB Screen | AUM | Cost/Borrow | Net S | Net S 13–17 | Grs S | 2W TO | HoldD | Vol | Max DD | Cov | Solver (Opt/Inacc/Infeas/Fail) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Primary (Phase 1 is_htb) | `is_htb` | $25M | 1x / 50 bps | +2.300 | +1.275 | +3.541 | 86.9x | 9.47 | 6.82% | -7.52% | 2.83x | 3271/0/0/0 |
| HTB top-10% SIR/DTC | `htb_shortint` | $25M | 1x / 50 bps | +1.982 | +0.907 | +3.304 | 86.4x | 8.96 | 6.23% | -7.33% | 2.49x | 3271/0/0/0 |
| HTB top-5% SIR/DTC | `htb_shortint_top5` | $25M | 1x / 50 bps | +1.979 | +0.992 | +3.248 | 87.0x | 9.19 | 6.64% | -7.48% | 2.55x | 3271/0/0/0 |
| Capacity $100M | `is_htb` | $100M | 1x / 50 bps | +1.834 | +1.143 | +2.829 | 53.6x | 13.53 | 5.90% | -6.21% | 2.83x | 3271/0/0/0 |
| Capacity $250M | `is_htb` | $250M | 1x / 50 bps | +1.527 | +0.872 | +2.347 | 34.4x | 17.57 | 4.94% | -6.21% | 2.85x | 3271/0/0/0 |
| 2x Transaction Costs | `is_htb` | $25M | 2x / 50 bps | +1.213 | +0.885 | +2.396 | 22.1x | 10.48 | 3.11% | -4.28% | 2.01x | 3271/0/0/0 |
| 150 bps Borrow | `is_htb` | $25M | 1x / 150 bps | +2.226 | +1.256 | +3.580 | 82.4x | 9.23 | 6.51% | -6.46% | 2.63x | 3271/0/0/0 |

Elapsed: `7487.3s`. Locked One-Shot Test (`2018–2023`) and Vault (`2024–2025`) remain **untouched**.
