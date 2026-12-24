# Read-Only Root-Cause Diagnosis: `e2eus` `v4.1` Decay (`2005–2017` → `2018–2023` → `2024–2025`)

> **Guardrail:** Strictly read-only diagnosis on cached artifacts. Zero tuning, zero `src/e2eus/` edits, zero Vault re-runs.

---

## 1. Side-by-Side Evidence Table Across All 4 Hypotheses

| Hypothesis / Metric | `2005–2017` (*Dev*) | `2018–2023` (*Contam Dev*) | `2024` (*Vault, SI 99.3%*) | `2025` (*Vault, SI 11.9%*) |
|---|---:|---:|---:|---:|
| **H1 Data: `OHLCV` null %** | 0.03% | 0.02% | 0.01% | 0.01% |
| **H1 Data: `Compustat` null %** | 2.02% | 2.63% | 2.10% | 2.19% |
| **H1 Data: `ShortInterest` null %** | 3.86% | 3.76% | 3.34% | **88.40%** |
| **H1 Data: `bad_exit_date_cnt`** | 0 | 0 | 0 | 0 |
| **H1 Data: `qhs` med / p90 (bps)** | 2.17 / 5.58 | 1.57 / 4.99 | 1.58 / 4.71 | 1.80 / 5.00 |
| **H1 Data: `htb_shortint` true %** | 15.52% | 15.97% | 16.09% | **5.23%** (fallback) |
| **H2 Regime: `r_res_20` std** | 8.35% | 10.51% | 10.61% | 11.22% |
| **H2 Regime: `r_res_20` skew** | **+0.63** | **+1.44** | **+2.02** | **+1.38** |
| **H2 Regime: `D1` `>+30%` / `>+50%` (20d)** | **1.69% / 0.40%** | **3.36% / 1.21%** | **3.94% / 1.68%** | **5.34% / 2.25%** |
| **H2 Regime: `D10–D1` Ann Grs (S)** | +10.24% (+7.49) | +4.73% (+2.07) | +4.99% (+2.70) | -5.69% (-2.13) |
| **H2 Regime: `Opt v4.1` Grs Ann (L / S)** | +7.39% (+15.50 / -8.11) | +4.57% (+13.68 / -9.11) | +3.57% (+17.36 / -13.79) | -5.51% (+13.42 / -18.94) |
| **H2 Bench: `mom_12_2` SpIC / PeIC** | +0.0092 / +0.0052 | +0.0048 / +0.0146 | +0.0433 / +0.0370 | -0.0006 / +0.0309 |
| **H2 Bench: `rev_5d` SpIC / PeIC** | +0.0060 / +0.0024 | +0.0045 / +0.0147 | -0.0046 / -0.0142 | +0.0213 / +0.0396 |
| **H3 Model: `LGBM` SpIC / PeIC** | **+0.0285 / +0.0258** | **+0.0224 / +0.0102** | **+0.0344 / +0.0099** | **+0.0217 / +0.0018** |
| **H3 Model: `PeIC / SpIC` ratio** | **90.7%** | **45.5%** | **28.7%** | **8.2%** |
| **H3 Family: `OHLCV` mean `|Sp|` / `|Pe|`** | 0.0050 / 0.0020 | 0.0096 / 0.0054 | 0.0232 / 0.0138 | 0.0219 / 0.0129 |
| **H3 Family: `Compustat` mean `|Sp|` / `|Pe|`** | 0.0070 / 0.0050 | 0.0084 / 0.0051 | 0.0196 / 0.0188 | 0.0175 / 0.0085 |
| **H3 Family: `ShortInt` mean `|Sp|` / `|Pe|`** | 0.0107 / **0.0080** | 0.0101 / **0.0039** | 0.0190 / **0.0080** | 0.0262* / 0.0238* |
| **H4 Nuance: Realized OLS slope** | **+0.00213** | **+0.00057** | **+0.00057** | **-0.00018** |
| **H4 Nuance: Used `Robust cal_beta`** | **+0.00496** (2.3×) | **+0.00232** (4.1×) | **+0.00187** (3.3×) | **+0.00223** (wrong sign!) |
| **H4 Nuance: `Grs S - Net S` drag** | 0.84 | 0.44 | 0.57 | 0.45 |
| **H4 Nuance: `Opt Grs S / D10-D1 S`** | 0.25 | 0.47 | 0.29 | n/a (both < 0) |

*\*`2025` ShortInterest univariate IC is computed only on the `Jan–Feb 2025` (~39d) slice before `compustat_shortint.parquet` ends.*

### Key Sub-Window Split: `2025` Before vs. After SI Dropout (`H1`)
| Sub-window | Days | `sir` Non-Null % | Gross Cum | Net Cum | Gross S | Net S | Spearman IC | Pearson IC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Jan–Feb 2025` (SI active)** | 39 | 76.4% | **+1.62%** | **+1.16%** | **+1.71** | **+1.23** | **+0.0626** | **+0.0253** |
| **`Mar–Dec 2025` (SI = `NaN`)** | 211 | **0.0%** | **-7.03%** | **-9.28%** | **-1.28** | **-1.72** | **+0.0133** | **-0.0031** |

### Forward IC Decay Curve (`v4.1 z_std` vs compounded close-to-close forward return)
| Period | `H = 1` | `H = 5` | `H = 10` | `H = 20` | `H = 60` |
|---|---:|---:|---:|---:|---:|
| `2005–2017` | +0.0147 | +0.0231 | +0.0274 | +0.0315 | +0.0364 |
| `2018–2023` | +0.0209 | +0.0244 | +0.0274 | +0.0324 | +0.0389 |
| `2024–2025` | **+0.0009** | +0.0299 | +0.0277 | +0.0272 | **+0.0406** |

---

## 2. Ranked Root-Cause Verdict

1. **PRIMARY (`Regime` × `Model/Target` interaction): Post-2017 Right-Tail Positive Skew / Short-Squeeze Explosion + Rank-Target (`y_rank`) Blindness.**
   - **Spearman IC never died** (`+0.0285 → +0.0224 → +0.0344` in `2024`), and **none** of the 3 univariate feature families died (`OHLCV`, `Compustat`, `Short Interest` all have equal or higher `|SpIC|` post-2017).
   - What collapsed was **`Pearson IC / Spearman IC`: `91% → 46% → 29% → 8%`**. Cross-sectional `r_res_20` skewness jumped **2.3×–3.2×** (`+0.63 → +1.44 → +2.02`), and bottom-decile (`D1`) `20d` squeeze blowups (`>+50%`) jumped **3×–5.6×** (`0.40% → 1.21% → 1.68% → 2.25%`).
   - Because `y_rank_20` (GaussRank) treats `+5%` and `+150%` identically, `LGBM` keeps shorting high-convexity/crowded growth & squeeze names that generate strong rank accuracy on the median stock but wipe out linear dollar P&L on the short leg (`-8.11% → -9.11% → -13.79% → -18.94%`).
2. **SECONDARY (`H1 Data` — specifically `2025` only): `compustat_shortint.parquet` Ended `2024-12-31`.**
   - `Jan–Feb 2025` (SI still active) delivered **`+1.23` Net Sharpe** (`SpIC +0.0626, PeIC +0.0253`). Once SI went `100% NaN` in `Mar–Dec 2025` (and `htb_shortint` dropped `16.1% → 5.2%`), performance collapsed to **`-1.72` Net Sharpe** (`PeIC -0.0031`).
   - **Crucial caveat:** This explains why `2025` was catastrophically worse than `2024`, **not** the secular `2005–2017 → 2018–2023 → 2024` decay (where SI coverage was `96–99.3%`).
3. **SECONDARY (`H4 Calibration Nuance`): `Robust Rank-IC × MAD` Over-Estimated Linear Slope `2.3×–4.1×`.**
   - Because `Rank-IC × MAD` discards extreme right-tail returns, `cal_beta` stayed stubbornly high (`+0.00187` to `+0.00232`) while the true realized OLS slope crashed (`+0.00213 → +0.00057 → +0.00057 → -0.00018`). That kept the optimizer trading aggressively (`25–29x` TO) into a flat or negative dollar-weighted edge.
4. **RULED OUT (`H4 Cost Drag` & `H1 Label/Pipeline Bugs`):**
   - `qhs` median **fell** (`2.17 → 1.57–1.80 bps`), `Gross S - Net S` drag **fell** (`0.84 → 0.44–0.57` Sharpe units), `bad_exit_date_cnt == 0`, `r_res_20` mean `≈ 0`, and `OHLCV`/`Compustat` null rates were unchanged across all 21 years.

---

## 3. Actionable Implication
- **Confirm STOP on `e2eus` `v4.1` (`y_rank` + pure `OHLCV+Comp+SI` + short leg).** Even in `2024` with full `99.3%` SI coverage and `+0.0344` Spearman IC, the dollar-weighted `LGBM` edge was only `PeIC = +0.0099` / `OLS slope = +0.00057` / `Net S = +0.207` (`2x`: `-0.392`).
- **One specific untested structural change worth testing ONLY on a *new* orthogonal-data pipeline (e.g., unused `compustat_fundq_pit` + SEC Form 3/4/5 TSV) with a fresh future paper-trading holdout:**
  1. **Replace `y_rank` / `Rank-IC × MAD` with asymmetric / tail-aware targets & calibration** (e.g., `y_vol` or Huber/clipped-return target + **Huber/winsorized linear slope** instead of `Rank-IC × MAD`, plus explicit **short-side convexity / squeeze exclusion** beyond static SIR/DTC).
  2. **Long-only vs. dollar-neutral test:** Note that the **Long leg stayed `+13.4%` to `+17.4%/yr` gross across every single regime** (`2005–2017: +15.50%`, `2018–2023: +13.68%`, `2024: +17.36%`, `2025: +13.42%`) — almost 100% of the structural decay lived in the **Short leg** (`-8.11% → -9.11% → -13.79% → -18.94%`).
  3. **Fix live SI data feed** before running any model trained with SI features (`2025` proves stale SI → immediate `-1.72` collapse).
