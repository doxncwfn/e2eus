# Crypto `v1.1` Zero-Trial Read-Only Translation Audit: `lgbm_huber_all_h3` (`Dev 2021–2025H1`, Vault Locked)

> **Vault Guard:** `allow_vault=False` (`max(bar_open_ts) <= 2025-06-30 16:00:00+00:00`).
> **Zero Trials:** Read-only diagnostic; `docs/reports/crypto/trials.jsonl` untouched (`506` lines).
> **One-Sentence Root Cause:** `lgbm_h3_8h_5bps` loses `-2.20` Ex-2021 Gross Sharpe (`+3.683 → +1.486`) almost entirely between Step D (`c=0`) and Step E (`c_lin = 5bps + spread`) because `|mu_i| > c_i` holds on only `17.8%` of `(bar, sym)` pairs under `Rank-IC × MAD` scaling, causing Clarabel's L1 no-trade dead-zone to freeze `91%` of turnover (`678.9x → 63.0x`) and turn a `24h` alpha stale — whereas unfrozen Clarabel (`Step D`) already achieves **`+1.446` Ex-2021 Net Sharpe and `DD/Vol = 1.17`** *after* full `5 bps + spread` fees.

## 1. Year-by-Year & Leg Attribution (`lgbm_h3_8h_5bps` & `lgbm_h3_aum1m`)

| Scenario | Window | Net S | Grs S | Net Ann | Vol | Max DD | DD/Vol | Ann TO | Cov | Long / Short Gross Ann |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `lgbm_h3_8h_5bps` | 2021 | +0.740 | +1.452 | +14.0% | 18.9% | -23.0% | 1.22 | 84.1x | 2.04x | +167.2% / -139.7% |
| `lgbm_h3_8h_5bps` | 2022 | +0.824 | +1.358 | +9.6% | 11.7% | -9.0% | 0.77 | 54.9x | 2.55x | -55.8% / +71.6% |
| `lgbm_h3_8h_5bps` | 2023 | +1.138 | +1.789 | +15.3% | 13.4% | -18.3% | 1.36 | 82.9x | 2.74x | +46.6% / -22.5% |
| `lgbm_h3_8h_5bps` | 2024 | +1.375 | +1.828 | +20.0% | 14.6% | -16.8% | 1.15 | 55.6x | 4.03x | +31.0% / -4.3% |
| `lgbm_h3_8h_5bps` | 2025H1 | -0.009 | +0.455 | -0.1% | 14.3% | -8.5% | 0.59 | 53.9x | 0.98x | -81.7% / +88.2% |
| `lgbm_h3_8h_5bps` | Ex-2021 | +0.956 | +1.486 | +12.8% | 13.4% | -22.2% | 1.65 | 63.0x | 2.80x | -5.3% / +25.3% |
| `lgbm_h3_8h_5bps` | Full | +0.884 | +1.459 | +13.1% | 14.8% | -23.0% | 1.55 | 67.7x | 2.53x | +33.0% / -11.4% |
| `lgbm_h3_aum1m` | 2021 | +1.189 | +1.841 | +21.4% | 18.0% | -23.3% | 1.29 | 63.1x | 2.81x | +154.2% / -121.0% |
| `lgbm_h3_aum1m` | 2022 | -0.028 | +0.456 | -0.3% | 10.7% | -10.8% | 1.01 | 41.2x | 0.94x | -57.2% / +62.1% |
| `lgbm_h3_aum1m` | 2023 | +1.437 | +2.063 | +17.6% | 12.3% | -12.2% | 1.00 | 65.2x | 3.30x | +46.6% / -21.3% |
| `lgbm_h3_aum1m` | 2024 | +1.418 | +1.834 | +19.4% | 13.7% | -16.6% | 1.22 | 44.1x | 4.39x | +27.1% / -2.0% |
| `lgbm_h3_aum1m` | 2025H1 | +0.373 | +0.812 | +4.7% | 12.6% | -6.2% | 0.49 | 41.1x | 1.85x | -81.0% / +91.3% |
| `lgbm_h3_aum1m` | Ex-2021 | +0.906 | +1.400 | +11.2% | 12.3% | -16.8% | 1.36 | 48.9x | 2.83x | -6.7% / +24.0% |
| `lgbm_h3_aum1m` | Full | +0.975 | +1.508 | +13.4% | 13.8% | -25.4% | 1.84 | 52.0x | 2.82x | +29.0% / -8.2% |

## 2. `2025H1` Monthly Breakdown (`lgbm_huber_all_h3` & `lgbm_h3_8h_5bps`)

| Month | SpIC | PeIC | Q5–Q1 S | Net S | Net Ann | Max DD | Long / Short Gross Ann |
|---|---:|---:|---:|---:|---:|---:|---|
| 2025-01 | +0.01338 | -0.00403 | -0.81 | +1.94 | +35.2% | -4.0% | -91.9% / +140.9% |
| 2025-02 | +0.01137 | -0.00170 | +2.06 | -3.47 | -50.6% | -6.3% | -335.1% / +293.6% |
| 2025-03 | +0.02716 | +0.01893 | +2.05 | -0.02 | -0.2% | -4.2% | -151.2% / +155.3% |
| 2025-04 | +0.03305 | +0.01942 | -2.46 | -0.38 | -5.3% | -2.3% | +95.0% / -96.2% |
| 2025-05 | +0.02273 | +0.02361 | +1.89 | -0.26 | -4.0% | -6.2% | +44.9% / -43.1% |
| 2025-06 | +0.05361 | +0.02335 | +2.98 | +1.92 | +19.7% | -2.7% | -70.6% / +93.0% |

## 3. Ex-2021 Gross & Net Sharpe Waterfall (`2022-01..2025-06`, `lgbm_huber_all_h3`)

| Step | Gross S | Net S (`5bps`+sp) | Vol | Max DD | DD/Vol | Ann TO |
|---|---:|---:|---:|---:|---:|---:|
| Phase 2 ref: `Q5–Q1` `H=3` `r_res` | +2.665 | — | — | — | — | —x |
| Step A: `Q5–Q1` EW (`8h` rebal, raw `z_std`) | +3.552 | -0.687 | 45.6% | -83.7% | 1.83 | 1751.2x |
| Step A2: `Q5–Q1` EW (`8h` rebal, `3-bar EMA`) | +2.882 | +0.407 | 45.4% | -57.1% | 1.26 | 1009.6x |
| Step B: Continuous `z_std` EW (`[1,β_BTC,β_ETH]` neut, `3%` cap) | +4.254 | -0.851 | 19.7% | -51.9% | 2.64 | 917.5x |
| Step C: Vol-scaled `z_std / vol_14d` (`[1,β]` neut, `3%` cap) | +3.836 | -1.216 | 18.4% | -60.3% | 3.28 | 855.5x |
| Step D: Clarabel frictionless (`c=0, k=0, lam=4, 3%` cap) | +3.683 | +1.446 | 18.2% | -21.3% | 1.17 | 678.9x |
| Step E1: Actual `lgbm_h3_8h_5bps` (`$100k`) | +1.486 | +0.956 | 13.4% | -22.2% | 1.65 | 63.0x |
| Step E2: Actual `lgbm_h3_aum1m` (`$1M`) | +1.400 | +0.906 | 12.3% | -16.8% | 1.36 | 48.9x |

## 4. Optimizer Diagnostics & Liquidity-Tier Attribution (`Ex-2021`, `$100k` vs `$1M`)

| AUM | Avg Gross Lev | `% (bar,sym) |mu| > c_i` | Mean `w*` Realized IC (`r_res_3`) | Top-20 Gross / TC / Net Ann (Avg W) | Rank 21–78 Gross / TC / Net Ann (Avg W) |
|---|---:|---:|---:|---|---|
| `$100k` (`lgbm_h3_8h_5bps`) | 1.32 | 17.8% | +0.01212 | +5.1% / 2.1% / +3.0% (0.39) | +16.6% / 5.0% / +11.6% (0.93) |
| `$1M` (`lgbm_h3_aum1m`) | 1.21 | 17.8% | +0.01159 | +7.1% / 1.9% / +5.1% (0.37) | +11.6% / 4.1% / +7.5% (0.83) |

## 5. Top-10 Worst Single-Symbol Detractors (`lgbm_h3_8h_5bps`, `$100k`)

### Ex-2021 Full (`2022–2025H1`)
| Rank | Symbol | Total Gross | Long | Short | TC | Bars |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `MATICUSDT` | -7.49% | -4.67% | -2.82% | 0.21% | 2933 |
| 2 | `FTMUSDT` | -7.16% | -1.70% | -5.46% | 0.26% | 3110 |
| 3 | `1000PEPEUSDT` | -6.71% | +0.60% | -7.31% | 0.24% | 2272 |
| 4 | `APEUSDT` | -5.13% | -3.53% | -1.60% | 0.25% | 2676 |
| 5 | `AXSUSDT` | -4.36% | -2.38% | -1.98% | 0.22% | 2470 |
| 6 | `BCHUSDT` | -4.30% | -0.94% | -3.36% | 0.41% | 3831 |
| 7 | `FETUSDT` | -4.15% | -1.34% | -2.81% | 0.16% | 2491 |
| 8 | `ORDIUSDT` | -4.02% | -3.35% | -0.67% | 0.13% | 1715 |
| 9 | `MASKUSDT` | -3.93% | -2.94% | -0.98% | 0.20% | 1936 |
| 10 | `ETHUSDT` | -3.88% | -2.90% | -0.98% | 0.43% | 3831 |

### Worst Ex-2021 Drawdown Window (`2023-07-24 16:00:00+00:00` .. `2024-03-20 08:00:00+00:00`, `-22.18%`)
| Rank | Symbol | Total Gross |
|---:|---|---:|
| 1 | `1000PEPEUSDT` | -7.46% |
| 2 | `FETUSDT` | -4.19% |
| 3 | `NEARUSDT` | -3.55% |
| 4 | `MATICUSDT` | -2.96% |
| 5 | `FTMUSDT` | -2.95% |
| 6 | `AVAXUSDT` | -2.74% |
| 7 | `1000SHIBUSDT` | -2.59% |
| 8 | `GALAUSDT` | -2.58% |
| 9 | `OPUSDT` | -2.19% |
| 10 | `APEUSDT` | -2.00% |

### `2025H1` Only
| Rank | Symbol | Total Gross |
|---:|---|---:|
| 1 | `BCHUSDT` | -2.96% |
| 2 | `UNIUSDT` | -2.76% |
| 3 | `CHILLGUYUSDT` | -2.69% |
| 4 | `CRVUSDT` | -2.27% |
| 5 | `NEIROUSDT` | -2.26% |
| 6 | `PENGUUSDT` | -2.00% |
| 7 | `CAKEUSDT` | -1.93% |
| 8 | `AAVEUSDT` | -1.93% |
| 9 | `VIRTUALUSDT` | -1.92% |
| 10 | `TRUMPUSDT` | -1.91% |

Elapsed: `108.0s`.
