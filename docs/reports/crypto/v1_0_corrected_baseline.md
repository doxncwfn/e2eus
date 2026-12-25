# Crypto `v1.0` Corrected Baseline (Post-Fix Bug #1 Funding Jitter + Bug #2 Zombie/Gap Clean, Vault Strictly Locked)

> **Vault Guard:** `allow_vault=False` (`max(bar_open_ts) <= 2025-06-30 16:00:00+00:00`).
> **Clean Winner (by PeIC):** `ridge_all_h9` (`H = 9` bars, `SpIC = +0.03375` `t=+6.91`, `PeIC = +0.03187` `t=+6.73`).
> **DECISION GATE STATUS:** **STOP** — Corrected baseline reported below; awaiting approval before proceeding to `v1.1`.

## 1. Clean Archive Hygiene Verification
- **Zero-volume zombie bars dropped (`>= 3` consecutive):** `53,247` Dev rows removed.
- **`BTCUSDT` Dev `funding_count == 1`:** **`100.00%`** (was `63.4%` pre-fix due to `+2ms` jitter).
- **Zero-volume bars inside `in_universe`:** **`2`** (was `248` pre-fix; remaining 2 are `LUNAUSDT` `2022-05-12 16:00` & `2022-05-13 00:00` final 2-bar delisting tail `< gap_bars=3`, `is_terminal_bar=True`).
- **`FTTUSDT` cleaned:** `640` active rows, last bar `2022-11-14 00:00:00+00:00`, `terminal_count = 1` (was `terminal=0` with `2,879` zombie bars).
- **Terminal bars flagged (delist or mid-history `>= 24h` gap):** `170` (`delist_trunc_univ = 189`, re-listed `segment_id > 0` rows = `172,696`).
- **QR orthogonality (`H=3 / H=9`):** `max_orth_err = 4.313e-11 / 7.645e-11`.

## 2. Clean Phase 2 Signal Quality (`Dev 2021-01..2025-06`)

| Signal / Model | H | Spearman IC (NW t) | Pearson IC (NW t) | Q5–Q1 Ann (S) | Bars |
|---|---:|---|---|---|---:|
| `carry_only_h3` | 3 | +0.01517 (+5.03) | +0.01051 (+3.16) | +64.8% (+1.62) | 4922 |
| `positioning_only_h3` | 3 | -0.01383 (-3.99) | +0.00465 (+1.18) | +14.3% (+0.40) | 3918 |
| `orderflow_only_h3` | 3 | +0.04979 (+16.23) | +0.01228 (+4.82) | +59.8% (+1.76) | 4922 |
| `mom_rev_h3` | 3 | -0.01086 (-3.45) | +0.00315 (+1.02) | +9.6% (+0.24) | 4922 |
| `composite_ew_h3` | 3 | +0.02287 (+6.75) | +0.01498 (+4.28) | +79.0% (+1.83) | 4922 |
| `carry_only_h9` | 9 | +0.02521 (+5.72) | +0.01545 (+3.20) | +60.6% (+1.42) | 4916 |
| `positioning_only_h9` | 9 | -0.01219 (-2.72) | +0.00603 (+1.19) | +17.5% (+0.51) | 3912 |
| `orderflow_only_h9` | 9 | +0.06383 (+14.12) | +0.02124 (+5.82) | +51.5% (+1.53) | 4916 |
| `mom_rev_h9` | 9 | -0.01606 (-3.83) | +0.00385 (+0.94) | +18.2% (+0.47) | 4916 |
| `composite_ew_h9` | 9 | +0.03384 (+7.10) | +0.02333 (+4.70) | +76.4% (+1.71) | 4916 |
| `ridge_all_h3` | 3 | +0.02494 (+7.73) | +0.02413 (+7.60) | +88.7% (+2.29) | 4922 |
| `lgbm_huber_all_h3` | 3 | +0.03569 (+12.22) | +0.02974 (+9.27) | +112.8% (+2.92) | 4922 |
| `ridge_all_h9` | 9 | +0.03375 (+6.91) | +0.03187 (+6.73) | +82.0% (+1.96) | 4916 |
| `lgbm_huber_all_h9` | 9 | +0.03603 (+8.61) | +0.02984 (+7.17) | +70.0% (+1.89) | 4916 |
| `ridge_no_pos_h9` | 9 | +0.03205 (+6.61) | +0.02988 (+6.28) | +86.6% (+2.09) | 4916 |

## 3. Pre-Fix vs. Post-Fix Delta (`Full Dev 2021–2025H1`, `$100k` VIP0 Taker `5 bps`)

| Scenario | Pre-Fix Net S | Post-Fix Net S | Δ Net S | Pre-Fix Fund Ann | Post-Fix Fund Ann | Pre-Fix Max DD | Post-Fix Max DD |
|---|---:|---:|---:|---:|---:|---:|---:|
| `carry_taker_5bps` | +1.546 | +1.304 | -0.241 | +11.4% | +11.5% | -21.9% | -32.1% |
| `comp_ew_taker_5bps` | +1.377 | +1.307 | -0.070 | +12.7% | +12.8% | -31.3% | -33.0% |
| `ml_taker_5bps_100k` | +1.168 | +0.900 | -0.268 | +7.7% | +7.8% | -30.8% | -37.1% |
| `ml_rankmad_ablation` | +1.506 | +1.242 | -0.263 | +6.5% | +6.6% | -27.1% | -31.3% |
| `ml_2x_10bps_100k` | +0.845 | +0.508 | -0.337 | +6.5% | +6.8% | -30.7% | -44.3% |
| `ml_maker_2bps_100k` | +1.881 | +1.496 | -0.385 | +8.4% | +8.6% | -21.7% | -27.0% |

## 4. Clean Portfolio Performance — Full (`2021–2025H1`) & Ex-2021 (`2022–2025H1`)

| Scenario | Window | Net S | Grs S | Net Ann | Price / Fund | Vol | Max DD | DD/Vol | Calmar | Ann TO | Cov | β_BTC / β_ETH | R² | Solver |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| `ml_taker_5bps_100k` | Full (21–25H1) | +0.900 | +1.787 | +17.6% | +27.2% / +7.8% | 19.6% | -37.1% | 1.90 | +0.47 | 125.4x | 2.01x | -0.008 / -0.026 | 0.0153 | 4925/0/0/0 |
| `ml_taker_5bps_100k` | Ex-2021 (22–25H1) | -0.032 | +0.555 | -0.5% | +4.8% / +4.2% | 16.2% | -36.6% | 2.27 | -0.01 | 81.1x | 0.94x | — | — | — |
| `ml_24h_taker_5bps` | Full (21–25H1) | +1.023 | +1.661 | +20.4% | +25.4% / +7.6% | 19.9% | -33.9% | 1.70 | +0.60 | 89.5x | 2.61x | -0.015 / -0.024 | 0.0178 | 1642/0/0/0 |
| `ml_24h_taker_5bps` | Ex-2021 (22–25H1) | +0.024 | +0.450 | +0.4% | +2.9% / +4.2% | 15.9% | -33.9% | 2.13 | +0.01 | 57.5x | 1.06x | — | — | — |
| `ml_maker_2bps_100k` | Full (21–25H1) | +1.496 | +1.904 | +30.6% | +30.4% / +8.6% | 20.5% | -27.0% | 1.32 | +1.13 | 244.1x | 4.66x | -0.009 / -0.029 | 0.0172 | 4925/0/0/0 |
| `ml_maker_2bps_100k` | Ex-2021 (22–25H1) | +0.632 | +0.993 | +11.0% | +12.1% / +5.1% | 17.3% | -27.0% | 1.56 | +0.41 | 203.6x | 2.75x | — | — | — |
| `ml_2x_10bps_100k` | Full (21–25H1) | +0.508 | +1.670 | +9.2% | +23.6% / +6.8% | 18.2% | -44.3% | 2.44 | +0.21 | 74.6x | 1.44x | -0.014 / -0.017 | 0.0128 | 4925/0/0/0 |
| `ml_2x_10bps_100k` | Ex-2021 (22–25H1) | -0.551 | +0.061 | -7.8% | -2.1% / +3.0% | 14.1% | -40.4% | 2.86 | -0.19 | 37.4x | 0.10x | — | — | — |
| `ml_rankmad_ablation` | Full (21–25H1) | +1.242 | +1.973 | +22.8% | +29.6% / +6.6% | 18.3% | -31.3% | 1.71 | +0.73 | 101.5x | 2.69x | -0.010 / -0.015 | 0.0084 | 4925/0/0/0 |
| `ml_rankmad_ablation` | Ex-2021 (22–25H1) | +0.353 | +0.941 | +5.4% | +11.4% / +3.0% | 15.3% | -31.3% | 2.05 | +0.17 | 79.2x | 1.60x | — | — | — |
| `comp_ew_taker_5bps` | Full (21–25H1) | +1.307 | +2.187 | +25.3% | +29.7% / +12.8% | 19.4% | -33.0% | 1.70 | +0.77 | 123.4x | 2.48x | -0.000 / -0.036 | 0.0215 | 4926/0/0/0 |
| `comp_ew_taker_5bps` | Ex-2021 (22–25H1) | -0.385 | +0.264 | -5.9% | -5.7% / +9.8% | 15.4% | -31.5% | 2.04 | -0.19 | 82.1x | 0.41x | — | — | — |
| `carry_taker_5bps` | Full (21–25H1) | +1.304 | +2.062 | +20.8% | +21.5% / +11.5% | 15.9% | -32.1% | 2.02 | +0.65 | 84.6x | 2.71x | -0.004 / -0.011 | 0.0046 | 4926/0/0/0 |
| `carry_taker_5bps` | Ex-2021 (22–25H1) | -0.658 | -0.222 | -7.2% | -9.7% / +7.2% | 11.0% | -32.1% | 2.92 | -0.23 | 39.2x | -0.51x | — | — | — |
| `orderflow_taker_5bps` | Full (21–25H1) | +1.151 | +2.084 | +22.3% | +36.5% / +3.9% | 19.4% | -26.2% | 1.35 | +0.85 | 146.0x | 2.24x | +0.000 / -0.042 | 0.0282 | 4926/0/0/0 |
| `orderflow_taker_5bps` | Ex-2021 (22–25H1) | +0.484 | +1.370 | +7.9% | +19.1% / +3.1% | 16.2% | -26.2% | 1.62 | +0.30 | 126.7x | 1.55x | — | — | — |
| `ridge_no_pos_rankmad` | Full (21–25H1) | +1.205 | +1.971 | +22.6% | +29.2% / +7.7% | 18.7% | -35.7% | 1.91 | +0.63 | 108.9x | 2.57x | -0.008 / -0.015 | 0.0073 | 4925/0/0/0 |
| `ridge_no_pos_rankmad` | Ex-2021 (22–25H1) | +0.323 | +0.966 | +5.1% | +11.0% / +4.4% | 15.9% | -35.7% | 2.25 | +0.14 | 88.7x | 1.50x | — | — | — |

## 5. Year-by-Year Breakdown (`carry`, `orderflow`, `ml_taker`, `ml_rankmad`, `ridge_no_pos`)

| Scenario | Yr | Net S | Price / Fund | Vol | Max DD | DD/Vol | Ann TO |
|---|---:|---:|---|---:|---:|---:|---:|
| `carry_taker_5bps` | 2021 | +4.47 | +130.5% / +26.3% | 26.6% | -10.3% | 0.39 | 243.2x |
| `carry_taker_5bps` | 2022 | -0.41 | -6.7% / +9.3% | 12.6% | -16.3% | 1.30 | 61.5x |
| `carry_taker_5bps` | 2023 | -0.09 | -5.0% / +6.9% | 9.4% | -11.8% | 1.26 | 25.6x |
| `carry_taker_5bps` | 2024 | -0.59 | -4.5% / +1.9% | 7.7% | -12.3% | 1.59 | 15.8x |
| `carry_taker_5bps` | 2025 | -1.94 | -35.6% / +14.5% | 15.5% | -19.7% | 1.27 | 69.0x |
| `orderflow_taker_5bps` | 2021 | +2.63 | +97.3% / +6.7% | 27.7% | -13.6% | 0.49 | 213.4x |
| `orderflow_taker_5bps` | 2022 | +0.68 | +22.4% / +0.5% | 16.0% | -12.7% | 0.79 | 99.5x |
| `orderflow_taker_5bps` | 2023 | +2.37 | +41.8% / +8.9% | 15.4% | -9.0% | 0.58 | 136.8x |
| `orderflow_taker_5bps` | 2024 | -0.87 | -5.0% / +2.1% | 16.6% | -26.2% | 1.58 | 100.5x |
| `orderflow_taker_5bps` | 2025 | -0.63 | +15.5% / -1.1% | 17.4% | -17.0% | 0.98 | 214.3x |
| `ml_taker_5bps_100k` | 2021 | +2.86 | +105.7% / +20.4% | 28.4% | -25.4% | 0.90 | 280.5x |
| `ml_taker_5bps_100k` | 2022 | -0.33 | -2.8% / +5.9% | 14.0% | -21.4% | 1.53 | 61.6x |
| `ml_taker_5bps_100k` | 2023 | +1.38 | +21.9% / +10.3% | 15.4% | -9.1% | 0.59 | 102.4x |
| `ml_taker_5bps_100k` | 2024 | -1.93 | -28.4% / +3.4% | 16.9% | -31.4% | 1.85 | 66.2x |
| `ml_taker_5bps_100k` | 2025 | +1.49 | +52.6% / -9.9% | 19.7% | -10.7% | 0.55 | 107.5x |
| `ml_rankmad_ablation` | 2021 | +3.18 | +93.2% / +19.5% | 26.3% | -20.1% | 0.76 | 179.4x |
| `ml_rankmad_ablation` | 2022 | -0.06 | -1.3% / +2.2% | 6.1% | -10.1% | 1.66 | 11.5x |
| `ml_rankmad_ablation` | 2023 | +2.00 | +36.2% / +10.4% | 15.9% | -6.3% | 0.40 | 138.6x |
| `ml_rankmad_ablation` | 2024 | -1.27 | -17.6% / +2.8% | 18.1% | -31.1% | 1.72 | 71.0x |
| `ml_rankmad_ablation` | 2025 | +1.07 | +45.7% / -10.1% | 20.0% | -11.3% | 0.57 | 112.9x |
| `ridge_no_pos_rankmad` | 2021 | +3.18 | +93.2% / +19.5% | 26.3% | -20.1% | 0.76 | 179.4x |
| `ridge_no_pos_rankmad` | 2022 | +0.08 | -0.9% / +1.8% | 4.1% | -4.8% | 1.19 | 5.4x |
| `ridge_no_pos_rankmad` | 2023 | +0.43 | +7.2% / +8.7% | 14.3% | -15.6% | 1.09 | 94.5x |
| `ridge_no_pos_rankmad` | 2024 | -0.35 | +1.5% / +6.6% | 21.2% | -26.4% | 1.25 | 131.4x |
| `ridge_no_pos_rankmad` | 2025 | +1.85 | +61.6% / -3.4% | 20.6% | -8.6% | 0.42 | 158.8x |

## 6. Daily Return Correlations (Clean Archive)

### Full Dev (`2021–2025H1`)
| | `carry_taker_5bps` | `orderflow_taker_5bps` | `ml_rankmad_ablation` |
|---|---:|---:|---:|
| `carry_taker_5bps` | +1.000 | +0.272 | +0.330 |
| `orderflow_taker_5bps` | +0.272 | +1.000 | +0.373 |
| `ml_rankmad_ablation` | +0.330 | +0.373 | +1.000 |

### Ex-2021 (`2022–2025H1`)
| | `carry_taker_5bps` | `orderflow_taker_5bps` | `ml_rankmad_ablation` |
|---|---:|---:|---:|
| `carry_taker_5bps` | +1.000 | +0.071 | +0.020 |
| `orderflow_taker_5bps` | +0.071 | +1.000 | +0.369 |
| `ml_rankmad_ablation` | +0.020 | +0.369 | +1.000 |

## 7. Cumulative DSR & `positioning` Check
- Total cumulative trials logged (`docs/reports/crypto/trials.jsonl`): **`499`**.
- `ml_taker_5bps_100k`: `DSR (strat, N=9) = 0.8372` | `DSR (all trials, N=499) = 0.5170`.
- `ml_rankmad_ablation`: `DSR (all trials, N=499) = 0.7800`.
- `ridge_no_pos_rankmad` (`H=9`, 31 features, dropping 10 `positioning` features): Full Net S **`+1.205`**, Ex-2021 Net S **`+0.323`** vs `ml_rankmad_ablation` Full **`+1.242`**, Ex-2021 **`+0.353`**.

Elapsed: `259.4s`.
