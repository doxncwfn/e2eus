# Phase 4: Locked One-Shot Test (`2018–2023`) — Frozen `LGBM (OHLCV + Compustat + Short Interest)`

- **Window:** `2018-01-01..2023-12-31` (Vault `2024–2025` **strictly locked**, `max_dt <= 2023-12-31`).
- **Frozen Params:** `lam=2.0, rho=1.0, decay=1.0`, Fix #1 calibration (`252d->756d` prior), `M_locked=3.0x` (locked pre-unseal on `2005–2017`).
- **Full-Period Rank IC (`2018–2023`):** **`+0.01963`** (NW `t=5.85`; `rev_mom` IC `+0.01011`).
- **Cumulative trials (`phase2_trials.jsonl`):** `1371 -> 1430`.

## 1. Year-by-Year Table (`2018–2023`, `$25M`, `M_locked=3.0x`)

| Yr | Rank IC | is_htb Grs S | is_htb Net S | is_htb Net Ret | is_htb Vol | is_htb DD | is_htb TO | htb_si Grs S | htb_si Net S | htb_si Net Ret | htb_si Vol | htb_si DD | htb_si TO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018 | +0.01202 | -0.41 | -0.52 | -0.76% | 1.46% | -1.79% | 1.0x | -1.55 | -1.62 | -2.67% | 1.68% | -2.85% | 0.8x |
| 2019 | +0.01424 | -0.71 | -0.78 | -1.05% | 1.35% | -2.33% | 0.3x | +0.01 | -0.05 | -0.08% | 1.41% | -2.75% | 0.3x |
| 2020 | +0.02213 | +0.22 | +0.12 | +0.31% | 2.79% | -2.52% | 1.7x | -0.02 | -0.13 | -0.28% | 1.96% | -2.06% | 1.2x |
| 2021 | +0.03810 | +0.08 | +0.03 | -0.15% | 8.59% | -10.05% | 2.2x | -0.10 | -0.23 | -0.79% | 3.22% | -4.20% | 2.0x |
| 2022 | +0.00739 | +0.82 | +0.65 | +3.51% | 5.54% | -3.35% | 5.8x | -0.88 | -1.05 | -4.48% | 4.27% | -5.86% | 4.8x |
| 2023 | +0.02352 | +0.43 | +0.27 | +1.90% | 8.51% | -6.56% | 8.6x | +1.51 | +1.30 | +8.04% | 6.17% | -4.54% | 8.1x |

## 2. Full `2018–2023` Summary & Stress Table

| Scenario | HTB | opt_c | AUM | Cost/Bor | Net S | Grs S | 2W TO | Vol | Max DD | Cov | FF5 α (NW t) | R² | Solver (Opt/Inacc/Infeas/Fail) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| `lgbm_m20_is_htb` | `is_htb` | 2.0x | $25M | 1x / 50bps | +0.194 | +0.324 | 5.9x | 7.00% | -16.65% | 2.49x | +1.38% (+0.52) | 0.0758 | 1508/0/0/0 |
| `lgbm_m20_htb_si` | `htb_shortint` | 2.0x | $25M | 1x / 50bps | -0.044 | +0.129 | 5.2x | 4.69% | -9.60% | 0.74x | -0.42% (-0.23) | 0.0135 | 1508/0/0/0 |
| `lgbm_mlocked_is_htb` | `is_htb` | 3.0x | $25M | 1x / 50bps | +0.138 | +0.236 | 3.3x | 5.60% | -11.76% | 2.41x | +0.80% (+0.37) | 0.0785 | 1508/0/0/0 |
| `lgbm_mlocked_htb_si` | `htb_shortint` | 3.0x | $25M | 1x / 50bps | -0.016 | +0.124 | 2.9x | 3.54% | -8.86% | 0.89x | -0.08% (-0.05) | 0.0196 | 1508/0/0/0 |
| `lgbm_mlocked_aum100_is_htb` | `is_htb` | 3.0x | $100M | 1x / 50bps | +0.265 | +0.365 | 2.2x | 4.24% | -6.30% | 3.66x | +1.13% (+0.69) | 0.0629 | 1508/0/0/0 |
| `lgbm_mlocked_aum250_is_htb` | `is_htb` | 3.0x | $250M | 1x / 50bps | +0.259 | +0.355 | 1.6x | 3.51% | -5.08% | 3.70x | +0.92% (+0.67) | 0.0433 | 1508/0/0/0 |
| `lgbm_mlocked_2x_is_htb` | `is_htb` | 3.0x | $25M | 2x / 50bps | -0.205 | -0.159 | 0.2x | 1.27% | -3.22% | -3.40x | -0.24% (-0.44) | 0.0022 | 1507/1/0/0 |
| `lgbm_mlocked_2x_htb_si` | `htb_shortint` | 3.0x | $25M | 2x / 50bps | +0.173 | +0.223 | 0.1x | 0.40% | -0.65% | 4.50x | +0.07% (+0.52) | 0.0054 | 1508/0/0/0 |
| `lgbm_mlocked_bor150_is_htb` | `is_htb` | 3.0x | $25M | 1x / 150bps | +0.101 | +0.255 | 2.9x | 5.22% | -10.43% | 1.66x | +0.61% (+0.30) | 0.0734 | 1508/0/0/0 |
| `lgbm_m20_2x_is_htb` | `is_htb` | 2.0x | $25M | 2x / 50bps | +0.321 | +0.419 | 1.1x | 3.04% | -4.39% | 4.27x | +1.06% (+0.89) | 0.0241 | 1508/0/0/0 |
| `rev_mom` | `is_htb` | 1.0x | $25M | 1x / 50bps | -0.245 | +0.044 | 31.9x | 14.25% | -34.83% | 0.15x | -3.18% (-0.66) | 0.2904 | 1508/0/0/0 |

## 3. Capital Gate Verdict (`2018–2023`, `$25M`, `M_locked`)
- **`is_htb`:** **FAIL** | `{'net_sharpe_1x_gt_0_5': False, 'net_sharpe_2x_gt_0': False, 'max_dd_le_15pct': True, 'to_2w_le_40x': True, 'cost_cov_ge_2x': True, 'zero_solver_failures': True}`
- **`htb_shortint`:** **FAIL** | `{'net_sharpe_1x_gt_0_5': False, 'net_sharpe_2x_gt_0': True, 'max_dd_le_15pct': True, 'to_2w_le_40x': True, 'cost_cov_ge_2x': False, 'zero_solver_failures': True}`

## 4. Walk-Forward Fold Winners (`2018–2023`)

| Fold | Year | Target | Params | Val IC | Test IC |
|---:|---:|---|---|---:|---:|
| 0 | 2018 | `y_rank` | `{'max_depth': 5, 'learning_rate': 0.03, 'min_child_samples': 200}` | +0.02123 | +0.01242 |
| 1 | 2019 | `y_rank` | `{'max_depth': 5, 'learning_rate': 0.03, 'min_child_samples': 200}` | +0.02357 | +0.01424 |
| 2 | 2020 | `y_rank` | `{'max_depth': 5, 'learning_rate': 0.05, 'min_child_samples': 200}` | +0.01655 | +0.02213 |
| 3 | 2021 | `y_rank` | `{'max_depth': 3, 'learning_rate': 0.05, 'min_child_samples': 200}` | +0.02085 | +0.03810 |
| 4 | 2022 | `y_rank` | `{'max_depth': 3, 'learning_rate': 0.05, 'min_child_samples': 200}` | +0.03463 | +0.00739 |
| 5 | 2023 | `y_rank` | `{'max_depth': 3, 'learning_rate': 0.05, 'min_child_samples': 200}` | +0.01881 | +0.02352 |

Artifacts: `docs/reports/artifacts/phase4_locked_test/`. Elapsed: `1750.2s`.
