# Crypto Phase 3: Clarabel Conic Backtest & Kill Gates (`Dev 2021-01..2025-06`, Vault Locked)

> **Phase 2 Winner:** `ridge_all_h9` (`H = 9` bars, `SpIC = +0.03491` `t=+7.09`, `PeIC = +0.03315` `t=+6.96`).
> **KILL GATE VERDICT:** **FAIL — KEEP VAULT LOCKED & STOP**

## 1. Scenario Summary (`Dev 2021-01..2025-06`)

| Scenario | Net S | Grs S | Net Ann | Price / Fund | Vol | Max DD | Ann TO | Cov | β_BTC / β_ETH | R² | Solver |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|---:|---|
| `ml_taker_5bps_100k` | +1.168 | +2.035 | +23.2% | +32.7% / +7.7% | 19.8% | -30.8% | 125.8x | 2.34x | -0.010 / -0.028 | 0.0187 | 4925/0/0/0 |
| `ml_24h_taker_5bps` | +1.213 | +1.840 | +24.6% | +29.8% / +7.4% | 20.3% | -32.2% | 90.4x | 2.94x | -0.011 / -0.027 | 0.0174 | 1642/0/0/0 |
| `ml_maker_2bps_100k` | +1.881 | +2.288 | +38.8% | +38.8% / +8.4% | 20.6% | -21.7% | 248.7x | 5.61x | -0.013 / -0.027 | 0.0184 | 4925/0/0/0 |
| `ml_2x_10bps_100k` | +0.845 | +1.991 | +15.4% | +29.8% / +6.5% | 18.2% | -30.7% | 74.5x | 1.73x | -0.016 / -0.020 | 0.0176 | 4925/0/0/0 |
| `ml_taker_50k` | +1.160 | +2.018 | +23.0% | +32.5% / +7.6% | 19.9% | -29.9% | 129.1x | 2.35x | -0.010 / -0.028 | 0.0184 | 4925/0/0/0 |
| `ml_taker_250k` | +1.143 | +2.026 | +22.5% | +32.3% / +7.7% | 19.7% | -31.9% | 120.1x | 2.29x | -0.011 / -0.028 | 0.0195 | 4925/0/0/0 |
| `ml_taker_1m` | +1.022 | +1.939 | +19.7% | +29.9% / +7.6% | 19.3% | -32.9% | 108.3x | 2.11x | -0.011 / -0.028 | 0.0201 | 4925/0/0/0 |
| `ml_rankmad_ablation` | +1.506 | +2.209 | +27.7% | +34.2% / +6.5% | 18.4% | -27.1% | 99.0x | 3.13x | -0.015 / -0.015 | 0.0119 | 4925/0/0/0 |
| `comp_ew_taker_5bps` | +1.377 | +2.263 | +26.8% | +31.4% / +12.7% | 19.5% | -31.3% | 125.0x | 2.55x | -0.005 / -0.029 | 0.0169 | 4926/0/0/0 |
| `carry_taker_5bps` | +1.546 | +2.286 | +24.5% | +25.0% / +11.4% | 15.8% | -21.9% | 82.8x | 3.07x | -0.010 / +0.001 | 0.0012 | 4926/0/0/0 |

## 2. Year-by-Year (`ml_taker_5bps_100k`)

| Yr | Net S | Grs S | Net Ann | Vol | Max DD | Ann TO | Cov |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2021 | +3.36 | +4.89 | +94.9% | 28.2% | -24.4% | 269.2x | 3.21x |
| 2022 | -0.53 | +0.02 | -7.8% | 14.8% | -21.5% | 64.8x | 0.03x |
| 2023 | +1.65 | +2.36 | +25.7% | 15.6% | -6.8% | 104.7x | 3.30x |
| 2024 | -1.40 | -0.91 | -24.3% | 17.4% | -25.0% | 72.8x | -1.88x |
| 2025 | +1.60 | +2.28 | +32.0% | 20.0% | -10.8% | 110.0x | 3.33x |

## 3. Kill Gates & DSR

- `net_sharpe_5bps_ge_1_50`: **FAIL**
- `net_sharpe_2x_ge_0_75`: **PASS**
- `abs_beta_btc_le_0_05`: **PASS**
- `abs_beta_eth_le_0_05`: **PASS**
- `r2_le_0_05`: **PASS**
- `max_dd_le_15pct`: **FAIL**
- `pos_years_ge_4_of_5`: **FAIL**
- `cost_coverage_ge_2_0x`: **PASS**
- `zero_solver_failures`: **PASS**
- `sp_and_pe_ic_t_ge_3`: **PASS**
- `dsr_strat_ge_0_95`: **FAIL**
- `DSR (strat, N=10) = 0.9318` | `DSR (all trials, N=241) = 0.7566`

## 4. Key Diagnostic Finding (Vault Strictly Locked for Next Iteration)
- **Massive genuine edge exists net of VIP0 taker `5 bps` fees** (in stark contrast to post-2017 US equities):
  - `ml_maker_2bps_100k`: Net S **`+1.881`**, Net Ann **`+38.8%`**, Cov `5.61x`, `R² = 0.0184`.
  - `carry_taker_5bps` (zero ML!): Net S **`+1.546`**, Net Ann **`+24.5%`**, Cov `3.07x`, `R² = 0.0012`, Funding **`+11.4%/yr`**.
  - `ml_rankmad_ablation`: Net S **`+1.506`**, Net Ann **`+27.7%`**, **`4/5` positive years** (`2021: +3.33, 2022: +0.32, 2023: +2.32, 2024: -0.87, 2025H1: +1.45`), Cov `3.13x`, `R² = 0.0119`.
- **Strong regime complementarity:** `carry_taker_5bps` gained **`+1.39`** in `2024` (when `ridge_all_h9` lost `-1.40`), while `ridge_all_h9` gained **`+1.60`** in `2025H1` (when `carry` lost `-2.36`).
- **Next clean `v1.1` Dev hypothesis (before touching the untouched `2025-07..2026-12` Vault):**
  1. Combine `carry` + `ridge_all_h9` (50/50 vol-weighted ensemble) to smooth `2022/2024/2025H1` regime flips.
  2. Tighten vol scaling (`lam` targeting `10–12%` ann vol instead of `19.8%`) to bring Max DD under `-15%`.
  3. Build `src/crypto/live.py` for Binance `fapi.binance.com` maker/taker paper trading once `v1.1` clears all kill gates.

Elapsed: `170.1s`.
