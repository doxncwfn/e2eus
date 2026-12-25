# `e2eus` Final Freeze Summary — Frozen & Stopped at `v4.1` (Vault Unsealed)

> **FINAL STATUS:** **`e2eus` FROZEN & STOPPED.** The `2024–2025` Vault has been **unsealed once (burned)** on the exact frozen `v4.1` configuration with zero tuning or retries.
> **VERDICT:** **FAIL.** Pure `OHLCV + Compustat + Short Interest` (`H = 20`, `LGBM`, `v4.1` engine) decayed monotonically from `Dev` → `Contaminated Dev` → `One-Shot Vault` (**Net Sharpe `+1.043 → +0.529 → -0.659`**). Do **not** deploy or tune further on `2024–2025`.

---

## 1. Full Regime Progression (`v4.1` Frozen Engine, `$25M` AUM, `htb_shortint`, `opt_c = 1.0x`, `decay = 1.0`)

Frozen `v4.1` parameters: `LightGBM (H = 20)`, 47 features (`ohlcv_comp_si`, `has_shortint` excluded), `FROZEN_LGBM_GRID` (`8 cfgs/fold`), 10y Train / 2y Val (`21d` strict purge), causal `5d` EMA (`span=5, max_gap_days=5, clip=3.5`), `Robust Rank-IC × MAD` (`purge=21d, 252d→756d, shrink=0.5`), `Clarabel` (`w_max=0.005, lam=1.0, rho=1.0, horizon=20`).

| Scenario | Period | Window Label | Net S | Grs S | 2W TO | Vol | Max DD | Cov | FF5 α (NW t) | R² | Solver |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| `primary` (5bps floor) | 2005–2017 | *Dev* | +1.043 | +1.879 | 30.0x | 3.93% | -12.54% | 2.25x | +3.33% (+2.94) | 0.0865 | 4781/0/0/0 |
| `primary` (5bps floor) | 2018–2023 | *Contaminated Dev* | +0.529 | +0.966 | 17.8x | 4.73% | -7.57% | 2.21x | +2.02% (+1.10) | 0.0725 | 4781/0/0/0 |
| **`primary` (5bps floor)** | **2024–2025** | ***One-Shot Vault (Burned)*** | **-0.659** | **-0.168** | **26.9x** | **5.65%** | **-11.83%** | **-0.34x** | **-4.28% (-1.23)** | **0.0508** | **502/0/0/0** |
| `raw_qhs` (no floor) | 2005–2017 | *Dev* | +1.157 | +1.943 | 35.1x | 3.99% | -11.91% | 2.47x | +3.84% (+3.33) | 0.0836 | 4781/0/0/0 |
| `raw_qhs` (no floor) | 2018–2023 | *Contaminated Dev* | +0.585 | +0.995 | 22.5x | 4.79% | -8.34% | 2.43x | +2.33% (+1.24) | 0.0730 | 4781/0/0/0 |
| **`raw_qhs` (no floor)** | **2024–2025** | ***One-Shot Vault (Burned)*** | **-0.512** | **-0.058** | **33.1x** | **5.72%** | **-11.98%** | **-0.13x** | **-3.47% (-0.91)** | **0.0523** | **502/0/0/0** |
| `2x` costs (5bps floor) | 2005–2017 | *Dev* | +0.332 | +1.307 | 17.0x | 3.56% | -16.34% | 1.34x | +0.55% (+0.58) | 0.0940 | 4781/0/0/0 |
| `2x` costs (5bps floor) | 2018–2023 | *Contaminated Dev* | +0.193 | +0.703 | 9.9x | 4.22% | -7.70% | 1.38x | +0.42% (+0.28) | 0.0943 | 4781/0/0/0 |
| **`2x` costs (5bps floor)** | **2024–2025** | ***One-Shot Vault (Burned)*** | **-0.966** | **-0.392** | **15.6x** | **5.28%** | **-12.65%** | **-0.68x** | **-5.59% (-1.72)** | **0.0414** | **502/0/0/0** |

---

## 2. `2024` vs `2025` One-Shot Vault Year-by-Year Breakdown

| Scenario | Yr | Rank IC | Pearson IC | Net S | Grs S | Net Ret | Vol | Max DD | 2W TO | Cov | FF5 α (NW t) | R² | Solver |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `v4_1_vault_primary` | 2024 | +0.03439 | +0.00987 | +0.207 | +0.782 | +0.85% | 4.57% | -5.77% | 25.2x | 1.36x | -0.43% (-0.12) | 0.1008 | 252/0/0/0 |
| `v4_1_vault_primary` | 2025 | +0.02171 | +0.00178 | -1.285 | -0.839 | -8.23% | 6.57% | -11.83% | 28.6x | -1.88x | -7.83% (-1.39) | 0.0539 | 250/0/0/0 |
| `v4_1_vault_raw_qhs` | 2024 | +0.03439 | +0.00987 | +0.369 | +0.901 | +1.62% | 4.65% | -6.26% | 31.8x | 1.69x | +0.56% (+0.14) | 0.1002 | 252/0/0/0 |
| `v4_1_vault_raw_qhs` | 2025 | +0.02171 | +0.00178 | -1.150 | -0.738 | -7.48% | 6.62% | -11.98% | 34.4x | -1.79x | -7.15% (-1.20) | 0.0543 | 250/0/0/0 |
| `v4_1_vault_2x` | 2024 | +0.03439 | +0.00987 | -0.392 | +0.282 | -1.70% | 4.15% | -5.65% | 14.2x | 0.42x | -2.98% (-0.92) | 0.0925 | 252/0/0/0 |
| `v4_1_vault_2x` | 2025 | +0.02171 | +0.00178 | -1.385 | -0.860 | -8.35% | 6.21% | -11.61% | 17.1x | -1.64x | -7.68% (-1.43) | 0.0493 | 250/0/0/0 |

- **Vault Walk-Forward Fold Winners:** `2024`: `y_rank_20 {'max_depth': 5, 'learning_rate': 0.03, 'min_child_samples': 200}` (`val_IC=+0.02749`, `test_IC=+0.03418`); `2025`: `y_rank_20 {'max_depth': 3, 'learning_rate': 0.05, 'min_child_samples': 200}` (`val_IC=+0.03737`, `test_IC=+0.02206`).
- **Vault `2024–2025` IC (`481` matured days):** Spearman **`+0.02835`** (NW `t = +3.78`), Pearson **`+0.00602`** (4.7× collapse — identical tail-skew mismatch documented in `v4_translation_audit.md`).
- **Warm-Start:** Chained seamlessly from frozen `v4_1_full` `2023-12-29` book (`1,281` positions, `gross_lev = 1.995`).
- **Solver Hygiene:** `502 / 502` Vault days solved `OPTIMAL` (`0` inaccurate, `0` infeasible, `0` failed).

---

## 3. Critical Disclosures & Limitations
1. **`compustat_shortint.parquet` Coverage Ended `2024-12-31`:** `sir_nonnull_frac` was **`99.3%` in `2024`** and dropped to **`11.9%` in `2025`** (45-day staleness cutoff in early Feb 2025; afterward LGBM receives native `NaN` for SI features and `htb_shortint` falls back to Phase 1 `is_htb`). Even in **`2024` with full SI coverage**, `v4_1_vault_primary` only achieved **`Net S = +0.207`**, `FF5 α = -0.43%` (`t = -0.12`), and **`2x` Net S = `-0.392`**.
2. **Low Statistical Power:** A `~2`-year Vault (`502` trading days) carries `SE(Sharpe) ≈ 1/sqrt(2) ≈ 0.71`. However, the combination of negative `2024–2025` gross returns (`-0.168`), collapsing Pearson IC (`+0.0099 → +0.0018`), and steady decay from `Dev` (`+1.043`) → `Contaminated Dev` (`+0.529`) → `Vault` (`-0.659`) leaves no credible case for live capital.
3. **Final Key Lesson:** The `e2eus` engineering infrastructure (strict PIT CRSP/Compustat/SI pipeline, prefix-invariance & leakage suite, `H = 20` open-to-open labels, `Robust Rank-IC × MAD` calibration, `Clarabel` conic optimizer with `w_max=0.5%`, `lam >= 1.0`, `5d` EMA, `htb_shortint`) is clean and reusable — **the bottleneck was pure `OHLCV + Compustat + Short Interest` alpha exhaustion post-2017**, not execution bugs.

## 4. Artifact Index
- Vault artifacts: `docs/reports/artifacts/v4_1_vault/` (`daily_pnl.parquet`, `yearly_summary.csv`, `ff5_regression.json`)
- Historical reports (frozen, untouched): `phase4_locked_test_2018_2023.md`, `phase4_postmortem_diagnostic.md`, `v4_h20_report.md`, `v4_translation_audit.md`, `v4_1_translation_fix.md`
- Trial logs: `docs/reports/phase2_trials.jsonl` (`1,430`), `docs/reports/v4_trials.jsonl` (`464` lines incl. 3 `v4_1_vault_one_shot` entries)
