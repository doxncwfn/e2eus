# Phase 3: Dilated Causal TCN + Static Fusion Ablation (`2005–2017` Dev OOS)

- **Window:** `2005-01-01..2017-12-31` (`allow_locked_test=False`, Locked Test `2018–2023` & Vault `2024–2025` untouched).
- **Architecture:** 5-block Dilated Causal TCN (`d=32, k=3, dilations=(1,2,4,8,16), RF=63, L=60, C_seq=8`) + static fusion MLP (`C_stat=39, hidden=32, dropout=0.1`), `has_shortint` excluded.
- **Schedule (Option A):** `B_dates=8, steps/ep=64, max_ep=20, patience=5, seeds=[42, 43, 44], device=mps`.
- **Frozen Optimizer & Calibration:** Phase 2 Fix #1 (`252d->756d` prior), Clarabel `lam=2.0, rho=1.0, decay=1.0, opt_c_mult=2.0, AUM=$25M`.
- **Cumulative trials (`phase2_trials.jsonl`):** `1350 -> 1369`.
- **Prediction correlation (`z_tcn` vs `z_lgbm`):** Pearson `+0.7040`, Spearman `+0.6846`.

## Side-by-Side Comparison (`2005–2017` Dev OOS)

| Model | Rank IC | NW t | Paired ΔIC vs LGBM (NW t) | Net S (`is_htb`) | Net S (`htb_si`) | 13–17 Net S | 2W TO | Max DD | FF5 α (NW t) | R² | Solver |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---|
| LGBM Solo (Frozen P2) | +0.03016 | 20.44 | +0.00000 (+0.00) | +1.987 | +1.735 | +1.202 | 58.3x | -10.85% | +15.33% (+6.64) | 0.0678 | 3271/0/0/0 |
| TCN Solo | +0.02671 | 17.01 | -0.00345 (-3.56) | +1.687 | +1.278 | +0.277 | 47.3x | -12.69% | +11.66% (+5.42) | 0.0916 | 3271/0/0/0 |
| 50/50 Blend (LGBM+TCN) | +0.03035 | 19.23 | +0.00018 (+0.32) | +1.929 | +1.612 | +0.735 | 59.5x | -15.44% | +14.82% (+6.26) | 0.1049 | 3271/0/0/0 |

## 95% Block-Bootstrap Net Sharpe Delta (50/50 Blend − LGBM Solo, `block=20, n_boot=2000`)
- `is_htb`: **`-0.058`** `[-0.356, +0.268]`
- `htb_shortint`: **`-0.123`** `[-0.421, +0.169]`

## Explicit Verdict: **KILL**
- `TCN Solo` beats `LGBM` on paired daily IC (`t >= 2.0`): `FAIL` (`ΔIC=-0.00345, t=-3.56`)
- `50/50 Blend` 95% CI `> 0` over `LGBM Solo` (`is_htb`): `FAIL`
- `50/50 Blend` 95% CI `> 0` over `LGBM Solo` (`htb_shortint`): `FAIL`

Artifacts: `docs/reports/artifacts/phase3_tcn/daily_pnl.parquet` (`13,084` rows). Elapsed: `9667.8s`.
