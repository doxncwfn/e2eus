# Phase 2.5 Execution Realism & Indie Tradability — Frozen `src/cn` v2.0a.1

- **Generated:** `2026-12-27 01:00:38`
- **Frozen Config Tested:** **`track2_mh_eq_e5_l16`** (`1/3 H=5 + 1/3 H=10 + 1/3 H=20`, `EMA = 5`, `lam = 16.0`, `K = 20`, `w_active_max = 0.005`, `opt_c = 1.0`, `1x` PIT `10/5 bps` sell stamp duty, `T+1`, `±5/10/20%` limits, `cash >= 0`)
- **Cumulative Logged Trials:** **`296`** (`docs/reports/cn/trials.jsonl`, +8 trials from `N = 288`)
- **Elapsed:** `5973.6s`

> **CONTAMINATION DISCLOSURE:** `2024-07-01..2026-12-21` (`602` trading days) is **Contaminated Dev** (unsealed once in `v1.1` Phase 4). Zero retraining and zero parameter tuning were performed in Phase 2.5. Forward paper trading (`2027-01+`) is the sole true untouched OOS gate.

## 1. Execution Fill-Price Stress (`10M RMB`, Continuous Weights)

| Fill Mode | Dev Ex/yr | **Dev IR** | Dev DD | Dev TO | **CtDev Ex/yr** | **CtDev IR** | CtDev TE | **CtDev DD** | CtDev TO | `2026-06` | CtDev Drag vs `open` | VWAP Fallbacks | Fails |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `open_10M_ref (frozen)` | `+15.50%` | **`+3.61`** | `-3.78%` | `11.1x` | **`+8.88%`** | **`+1.75`** | `5.07%` | **`-6.05%`** | `10.7x` | `-2.12%` | `+0.00%/yr` | `0` | `0` |
| `fill_vwap_10M` | `+13.08%` | **`+3.07`** | `-3.81%` | `11.0x` | **`+7.37%`** | **`+1.46`** | `5.06%` | **`-7.12%`** | `10.7x` | `-2.62%` | `-1.51%/yr` | `0` | `0` |
| `fill_open_slip5_10M` | `+14.41%` | **`+3.35`** | `-3.71%` | `11.1x` | **`+7.78%`** | **`+1.53`** | `5.07%` | **`-6.71%`** | `10.7x` | `-2.21%` | `-1.10%/yr` | `0` | `0` |

## 2. Indie Small-Capital Integer-Lot (`100` Shares / `1手`) Tradability Matrix

- **Rules:** Real-RMB share-level tracking on `raw_open(t+1)`. Buys floored strictly to multiples of `100` shares (`1手`). Full liquidations (`w_target == 0`) sell odd lots cleanly. Strict `T+1` share settlement and `cash >= 0.0` self-financing.
- **Verdict Criteria:** **`TRADABLE`** = `CtDev IR >= +1.30`, lot drag `>= -1.50%/yr`, avg cash `<= 5.0%`, `0` fails; **`MARGINAL`** = `CtDev IR >= +1.00`, avg cash `<= 10.0%`; else **`NOT TRADABLE`**.

| Tier | AUM (RMB) | `K_hold` | Dev Ex/yr | **Dev IR** | Dev DD | Dev Cash | Dev Hold | **CtDev Ex/yr** | **CtDev IR** | **CtDev DD** | CtDev Cash | CtDev Hold | CtDev TO | Lot Drag vs `10M` | Verdict |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `indie_500k_k100` | `500,000` | `100` | `+11.97%` | **`+2.14`** | `-8.53%` | `14.12%` | `95` | **`+5.80%`** | **`+0.82`** | **`-10.61%`** | `10.67%` | `97` | `12.3x` | `-3.08%/yr` | **NOT TRADABLE** |
| `indie_500k_k200` | `500,000` | `200` | `+14.97%` | **`+2.94`** | `-5.03%` | `13.54%` | `179` | **`+8.02%`** | **`+1.15`** | **`-9.53%`** | `9.02%` | `186` | `8.9x` | `-0.86%/yr` | **MARGINAL** |
| `indie_1M_k100` | `1,000,000` | `100` | `+12.77%` | **`+2.53`** | `-6.56%` | `6.34%` | `99` | **`+6.14%`** | **`+0.99`** | **`-9.12%`** | `4.26%` | `100` | `12.9x` | `-2.73%/yr` | **NOT TRADABLE** |
| `indie_1M_k200` | `1,000,000` | `200` | `+15.66%` | **`+3.64`** | `-3.21%` | `5.53%` | `190` | **`+8.15%`** | **`+1.44`** | **`-8.66%`** | `3.79%` | `193` | `9.7x` | `-0.73%/yr` | **TRADABLE** |
| `indie_3M_k200` | `3,000,000` | `200` | `+15.78%` | **`+3.69`** | `-3.52%` | `1.33%` | `196` | **`+8.80%`** | **`+1.70`** | **`-6.58%`** | `0.88%` | `197` | `10.0x` | `-0.08%/yr` | **TRADABLE** |
| `indie_3M_full` | `3,000,000` | `full` | `+14.17%` | **`+3.65`** | `-3.54%` | `2.45%` | `747` | **`+8.95%`** | **`+1.77`** | **`-6.20%`** | `1.66%` | `792` | `7.7x` | `+0.08%/yr` | **TRADABLE** |

## 3. Capital-Tier Tradability Summary

| Capital Tier | Best Config | Observed `CtDev IR` | Avg Residual Cash | Lot Drag vs `10M` | Verdict |
| :--- | :--- | ---: | ---: | ---: | :---: |
| `500k RMB` | `indie_500k_k200` | **`+1.15`** | `9.02%` | `-0.86%/yr` | **MARGINAL** |
| `1M RMB` | `indie_1M_k200` | **`+1.44`** | `3.79%` | `-0.73%/yr` | **TRADABLE** |
| `3M RMB` | `indie_3M_full` | **`+1.77`** | `1.66%` | `+0.08%/yr` | **TRADABLE** |
| `10M+ RMB` | `open_10M_ref / fill_vwap_10M` | **`+1.75`** (`vwap +1.46`) | `0.01%` | `0.00%/yr` | **TRADABLE** |
