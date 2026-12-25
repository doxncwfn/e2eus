# Phase 2 Freeze Audit (`LGBM OHLCV + Compustat + Short Interest`, `2005–2017` Dev OOS)

- **Window:** `2005-01-01..2017-12-31` (`3,271` trading days; `allow_locked_test=False`, Locked Test `2018–2023` and Vault `2024–2025` untouched).
- **Source:** Cached `oos_lgbm_ohlcv_comp_si.parquet` (`lam=2.0, rho=1.0`, `$25M` AUM, quoted costs, no retraining).
- **Selected `<= 40x` turnover-controlled runs:** `lgbm_all_to_ctrl_is_htb` = `lgbm_all_pen20_is_htb`, `lgbm_all_to_ctrl_htb_si` = `lgbm_all_pen20_htb_si`.
- **Cumulative logged trials (`docs/reports/phase2_trials.jsonl`):** `N = 1350` (`88` entries with Sharpe).

## 1. Year-by-Year Breakdown (`2005–2017`, `$25M`, `decay=0.8`)

| Yr | Rank IC | is_htb Grs S | is_htb Net S | is_htb Net Ret | is_htb Vol | is_htb DD | is_htb TO | htb_si Grs S | htb_si Net S | htb_si Net Ret | htb_si Vol | htb_si DD | htb_si TO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2005 | +0.04273 | +6.45 | +2.36 | +18.51% | 7.33% | -4.47% | 209.6x | +6.44 | +2.21 | +16.37% | 6.99% | -2.75% | 212.4x |
| 2006 | +0.04120 | +6.46 | +3.44 | +29.02% | 7.53% | -2.51% | 190.7x | +6.02 | +2.95 | +24.04% | 7.42% | -2.61% | 194.3x |
| 2007 | +0.02946 | +4.00 | +1.80 | +19.74% | 10.32% | -8.87% | 200.9x | +3.52 | +1.23 | +11.91% | 9.59% | -8.50% | 202.4x |
| 2008 | +0.03361 | +4.46 | +2.74 | +37.82% | 11.92% | -5.31% | 157.9x | +4.13 | +2.43 | +32.79% | 11.93% | -5.22% | 158.3x |
| 2009 | +0.03572 | +5.96 | +3.26 | +35.80% | 9.53% | -3.98% | 181.7x | +6.12 | +3.31 | +35.62% | 9.34% | -3.17% | 185.9x |
| 2010 | +0.02933 | +5.48 | +2.91 | +22.84% | 7.16% | -3.05% | 157.6x | +5.66 | +2.88 | +20.42% | 6.53% | -2.90% | 164.5x |
| 2011 | +0.03553 | +5.37 | +2.96 | +28.54% | 8.61% | -4.83% | 178.7x | +4.91 | +2.20 | +18.65% | 7.90% | -5.01% | 189.6x |
| 2012 | +0.01532 | +3.63 | +1.85 | +16.14% | 8.34% | -4.88% | 139.8x | +2.74 | +0.89 | +6.88% | 7.93% | -5.41% | 148.8x |
| 2013 | +0.02813 | +5.49 | +3.60 | +28.85% | 7.12% | -2.28% | 135.9x | +4.23 | +2.27 | +16.54% | 6.84% | -3.10% | 140.5x |
| 2014 | +0.02449 | +2.80 | +1.19 | +10.33% | 8.60% | -6.34% | 137.0x | +2.25 | +0.47 | +3.50% | 7.92% | -8.85% | 143.3x |
| 2015 | +0.03033 | +2.62 | +1.11 | +9.82% | 8.79% | -5.52% | 124.4x | +2.17 | +0.55 | +4.30% | 8.23% | -7.03% | 131.5x |
| 2016 | +0.01885 | +1.33 | +0.39 | +2.96% | 8.50% | -9.01% | 82.5x | +2.00 | +0.98 | +7.19% | 7.39% | -5.19% | 81.0x |
| 2017 | +0.02701 | +1.51 | +0.93 | +4.77% | 5.19% | -3.13% | 34.9x | +1.03 | +0.48 | +1.81% | 3.92% | -3.69% | 24.1x |

## 2. Long-Side vs. Short-Side Attribution (Annualized)

| Scenario | Avg n_L | Avg n_S | Long Grs | Long TC | Long Net | Long Net S | Short Grs | Short TC | Borrow | Short Net | Short Net S |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lgbm_all_is_htb` | 620.3 | 558.4 | +29.41% | 8.56% | +20.85% | +0.81 | +6.64% | 8.47% | 0.48% | -2.30% | -0.09 |
| `lgbm_all_htb_si` | 644.6 | 520.5 | +28.34% | 8.52% | +19.82% | +0.78 | +3.29% | 8.39% | 0.47% | -5.57% | -0.22 |
| `lgbm_all_to_ctrl_is_htb` | 611.5 | 565.0 | +23.02% | 3.70% | +19.32% | +0.75 | +1.53% | 3.71% | 0.50% | -2.67% | -0.10 |
| `lgbm_all_to_ctrl_htb_si` | 638.6 | 530.9 | +23.90% | 3.63% | +20.28% | +0.79 | -2.41% | 3.70% | 0.50% | -6.61% | -0.26 |

## 3. Realized Factor & Neutrality Audit (`ff5.csv`, Newey-West `lags=5`)

| Scenario | Ann Alpha | Alpha t (NW) | Mkt-RF | SMB | HML | RMW | CMA | UMD | R² | Resid Vol |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lgbm_all_is_htb` | +17.25% | +7.31 | +0.0635 | -0.1639 | +0.0628 | +0.2240 | +0.0035 | +0.0820 | 0.0713 | 8.24% |
| `lgbm_all_htb_si` | +13.01% | +5.95 | +0.0624 | -0.1445 | +0.0332 | +0.2240 | +0.0304 | +0.0486 | 0.0623 | 7.80% |
| `lgbm_all_to_ctrl_is_htb` | +15.33% | +6.64 | +0.0510 | -0.1404 | +0.0837 | +0.2595 | +0.0130 | +0.0718 | 0.0678 | 8.10% |
| `lgbm_all_to_ctrl_htb_si` | +12.42% | +5.92 | +0.0442 | -0.1049 | +0.0564 | +0.2692 | +0.0237 | +0.0300 | 0.0549 | 7.67% |
| `rev_mom` | -2.04% | -1.74 | +0.0261 | -0.0077 | +0.0157 | -0.0698 | -0.2301 | +0.1219 | 0.1778 | 4.20% |

## 4. Turnover Control Check (`<= 40x` Capital Gate)

| Run | HTB | decay | opt_c_mult | Net S | Grs S | 2W TO | Vol | Max DD | Cov | Solver (Opt/Inacc/Infeas/Fail) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `lgbm_all_is_htb` | `is_htb` | 0.8 | 1.0x | +2.172 | +4.207 | 148.6x | 8.54% | -9.90% | 2.06x | 3271/0/0/0 |
| `lgbm_all_decay1_is_htb` | `is_htb` | 1.0 | 1.0x | +2.126 | +3.674 | 105.8x | 8.74% | -11.59% | 2.36x | 3271/0/0/0 |
| `lgbm_all_pen15_is_htb` | `is_htb` | 1.0 | 1.5x | +2.062 | +3.250 | 77.6x | 8.56% | -10.23% | 2.72x | 3271/0/0/0 |
| `lgbm_all_pen20_is_htb` | `is_htb` | 1.0 | 2.0x | +1.987 | +2.923 | 58.3x | 8.38% | -10.85% | 3.11x | 3271/0/0/0 |
| `lgbm_all_htb_si` | `htb_shortint` | 0.8 | 1.0x | +1.771 | +3.912 | 152.0x | 8.05% | -8.85% | 1.82x | 3271/0/0/0 |
| `lgbm_all_decay1_htb_si` | `htb_shortint` | 1.0 | 1.0x | +1.751 | +3.378 | 108.2x | 8.28% | -9.48% | 2.07x | 3271/0/0/0 |
| `lgbm_all_pen15_htb_si` | `htb_shortint` | 1.0 | 1.5x | +1.807 | +3.057 | 78.8x | 8.08% | -8.22% | 2.44x | 3271/0/0/0 |
| `lgbm_all_pen20_htb_si` | `htb_shortint` | 1.0 | 2.0x | +1.735 | +2.723 | 58.7x | 7.88% | -9.05% | 2.75x | 3271/0/0/0 |

## 5. Exact Deflated Sharpe Ratio (Bailey & López de Prado 2014, Fix #1)
- Raw logged trials: `N = 1350`, `trial_std_ann = 0.894`
- Strategy-level OOS runs: `N_strat = 19`, `strat_std_ann = 0.648`

| Scenario | T (days) | SR_ann | Skew | Kurt (raw) | SR0 (raw) | DSR (raw N) | SR0 (N_strat) | z (N_strat) | **DSR (N_strat)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lgbm_all_is_htb` | 3271 | +2.172 | +0.565 | 9.44 | +2.986 | 0.0014 | +1.217 | +3.51 | **0.9998** |
| `lgbm_all_htb_si` | 3271 | +1.771 | +0.367 | 9.30 | +2.986 | 0.0000 | +1.217 | +2.01 | **0.9778** |
| `lgbm_all_to_ctrl_is_htb` | 3271 | +1.987 | +0.212 | 5.55 | +2.986 | 0.0002 | +1.217 | +2.78 | **0.9973** |
| `lgbm_all_to_ctrl_htb_si` | 3271 | +1.735 | +0.062 | 6.27 | +2.986 | 0.0000 | +1.217 | +1.86 | **0.9683** |
| `rev_mom` | 3271 | -0.408 | -0.612 | 23.40 | +2.986 | 0.0000 | +1.217 | -5.89 | **0.0000** |

## 6. Exported Artifacts (`docs/reports/artifacts/phase2_freeze/`)

- `daily_pnl.parquet`: `16,355` rows (`5` scenarios × `3,271` dates).
- `yearly_summary.parquet` & `yearly_summary.csv`: `65` rows (`5` scenarios × `13` years).
- `ff5_regression.json`: `5` scenarios.
- `dsr_summary.json`: `5` scenarios, `N = 1350` trials.

Elapsed: `1969.4s`.
