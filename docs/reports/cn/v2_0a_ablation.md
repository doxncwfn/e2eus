# `src/cn` v2.0a Incremental Ablation Report (track2)

- **Generated:** `2026-12-26 21:04:48`
- **Cumulative Logged Trials (`docs/reports/cn/trials.jsonl`):** `274`
- **Contamination Disclosure:** `2024-07-01..2026-12-21` (`602` days) was unsealed once in `v1.1` Phase 4 and is permanently labeled **Contaminated Dev**. Forward paper trading (`2027-01+`) is the sole untouched OOS gate.
- **Optimizer Invariants:** `opt_c = 1.0`, `EMA = 2`, `Rank-IC x WStd`, `w_active_max = 0.005`, `lam = 8.0`, `AUM = 10M RMB`, `1x` PIT costs (`2 bps` comm + `10/5 bps` sell stamp + CS half-spread + sqrt impact), `T+1`, self-financing cash.

## Side-by-Side Ablation Table (`Dev` vs `Contaminated Dev`)

| Model | `K` | Dev Ex/yr | **Dev IR** | Dev DD | Dev TO | Dev Sp (`t`) | **CtDev Ex/yr** | **CtDev IR** | CtDev TE | **CtDev DD** | CtDev TO | `2026-06` | CtDev Sp (`t`) | Fails |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `v1.1_frozen_baseline` | `20` | `+11.26%` | **`+2.46`** | `-4.64%` | `13.4x` | `+0.0661` (`+18.0`) | **`+5.34%`** | **`+0.97`** | `5.52%` | **`-7.97%`** | `12.4x` | `-4.37%` | `+0.0781` (`+12.5`) | `0` |
| `track1a_k20` | `20` | `+11.94%` | **`+2.55`** | `-5.76%` | `13.7x` | `+0.0655` (`+17.8`) | **`+6.05%`** | **`+1.12`** | `5.42%` | **`-8.71%`** | `12.4x` | `-3.99%` | `+0.0784` (`+12.9`) | `0` |
| `track1a_k30` | `30` | `+11.90%` | **`+2.55`** | `-5.83%` | `13.7x` | `+0.0655` (`+17.8`) | **`+5.97%`** | **`+1.10`** | `5.43%` | **`-8.99%`** | `12.4x` | `-4.22%` | `+0.0784` (`+12.9`) | `0` |
| `track1a_tt_k20` | `20` | `+12.98%` | **`+2.77`** | `-5.52%` | `15.9x` | `+0.0670` (`+18.8`) | **`+7.17%`** | **`+1.29`** | `5.56%` | **`-8.61%`** | `11.2x` | `-4.30%` | `+0.0823` (`+13.6`) | `0` |
| `track1a_tt_k30` | `30` | `+12.97%` | **`+2.77`** | `-5.55%` | `15.9x` | `+0.0670` (`+18.8`) | **`+7.10%`** | **`+1.28`** | `5.55%` | **`-8.91%`** | `11.2x` | `-4.20%` | `+0.0823` (`+13.6`) | `0` |
| `track2_h5_k20` | `20` | `+15.01%` | **`+3.28`** | `-4.00%` | `21.7x` | `+0.0757` (`+22.0`) | **`+4.55%`** | **`+0.86`** | `5.32%` | **`-7.98%`** | `19.5x` | `-3.20%` | `+0.0832` (`+13.9`) | `0` |
| `track2_mh_eq_k20` | `20` | `+14.82%` | **`+3.28`** | `-4.16%` | `16.3x` | `+0.0755` (`+21.6`) | **`+6.42%`** | **`+1.20`** | `5.34%` | **`-6.48%`** | `16.0x` | `-2.30%` | `+0.0822` (`+13.5`) | `0` |
| `track2_mh_5_10_20_k20` | `20` | `+15.07%` | **`+3.31`** | `-4.03%` | `17.6x` | `+0.0760` (`+21.7`) | **`+5.58%`** | **`+1.03`** | `5.43%` | **`-7.88%`** | `16.8x` | `-2.93%` | `+0.0830` (`+13.7`) | `0` |

## Pre-Registered `v2.0a` Promotion Gates Reference

- Gate 1 (`Dev`): `13/13` PASS, `IR >= +2.20`, `DD <= -6.00%`, `1W TO <= 15.0x`, `8/8` positive years.
- Gate 2 (`Contaminated Dev`): `Net IR >= +1.30` (vs `v1.1 +0.97`).
- Gate 3 (`Contaminated Dev`): `Max Active DD <= -5.50%` (vs `v1.1 -7.97%`).
- Gate 4–5 (`2x` cost & `200M` stress, Phase 2.3): `2x IR >= +0.90`, `200M IR >= +1.00`.
- Gate 6: `0` Clarabel failures, `min_cash >= 0.0`, `opt_c = 1.0`.
- Hard Industry Active Bound (`<= 2.5%`): **DEFERRED to `v2.0b`** (requires survivorship-free PIT SW L1 feed).
