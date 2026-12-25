# `e2eus` Reports & Artifacts Index

> **Status:** Frozen & stopped at **`v4.1`** (`2024–2025` Vault unsealed once / burned).
> Start here: **[FREEZE_SUMMARY.md](FREEZE_SUMMARY.md)** → **[v4_1_decay_diagnosis.md](v4_1_decay_diagnosis.md)**.

## Specs (`docs/specs/`)
- `v2.md`, `v3.md`, `v3_1.md`, `v3_2_1.md`, `v3_3.md` — Phase 1–3 (`H = 5`, `2005–2017` Dev)
- `v4_0.md` — `H = 20`, `Robust Rank-IC × MAD`, `htb_shortint`, `opt_c = 1.0x`

## Reports (`docs/reports/`)

| Phase / Version | Report | Key Window | Verdict |
|---|---|---|---|
| Phase 1 / 1.5 | `phase1_audit.json`, `phase1_5_audit.json` | `1992–2017` | PIT & hygiene verified |
| Phase 2 (Ablation) | `phase2_orthogonal_ablation.md` (+ `.json`) | `2005–2017` (*Dev*) | `OHLCV+Comp+SI` best (`+2.300` Net S) |
| Phase 2 (Freeze) | `phase2_freeze_audit.md` | `2005–2017` (*Dev*) | `pen20` `is_htb +1.987`, `htb_shortint +1.735` |
| Phase 3 (TCN) | `phase3_tcn_ablation.md` (+ `.json`) | `2005–2017` (*Dev*) | Killed (no gain vs LGBM) |
| Phase 4 (Locked) | `phase4_locked_test_2018_2023.md` (+ `.json`) | `2018–2023` | **FAIL** (`+0.138 / -0.016`) |
| Phase 4 (Post-Mortem) | `phase4_postmortem_diagnostic.md` | `2018–2023` (*Contam*) | `cal_beta=0` freeze + alpha compression |
| v4.0 (`H = 20`) | `v4_h20_report.md` (+ `.json`) | `2005–2023` | **FAIL** pre-Vault (`+0.475` Contam) |
| v4.0 (Audit) | `v4_translation_audit.md` | `2018–2023` (*Contam*) | Concentration, jitter, Sp/Pe collapse |
| v4.1 (Fix) | `v4_1_translation_fix.md` | `2005–2023` | Engine clean (`+0.856` Full, `+0.529` Contam) |
| **v4.1 (Vault)** | **[FREEZE_SUMMARY.md](FREEZE_SUMMARY.md)** | **`2024–2025` (*Burned*)** | **FAIL (`-0.659` primary, `-0.966` 2x)** |
| **Diagnosis** | **[v4_1_decay_diagnosis.md](v4_1_decay_diagnosis.md)** | **`2005–2025`** | Right-tail skew + `y_rank` blindness + 2025 SI end |

## Trial Ledgers
- `phase2_trials.jsonl` — `1,430` trials (Phase 2–4)
- `v4_trials.jsonl` — `464` lines (`v4.0`, `v4.1`, and `3` `v4_1_vault_one_shot` rows)

## Artifacts (`docs/reports/artifacts/`)
- `phase2_freeze/`, `phase3_tcn/`, `phase4_locked_test/`, `v4_h20/`, `v4_1_fix/`, `v4_1_vault/`
