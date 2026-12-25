# v4.0 Read-Only Signal-to-PnL Translation Audit (`2019` / `2023`) + Path B Data Inventory

> **Status:** `v4.0` pure `OHLCV + Compustat + Short Interest` **FROZEN (FAIL)**.
> **Vault:** `2024–2025` **STRICTLY LOCKED** (`max_dt <= 2023-12-31`). Zero retraining, zero parameter tuning.
> **Contamination Notice:** `2018–2023` is *Contaminated Dev / Post-Mortem Window (NOT untouched OOS)*.

---

## 1. Equal-Weight vs. Portfolio-Weight Attribution (`2018–2023`, `lgbm_h20_primary`)

Frozen `lam_lgbm`: `2018: 0.25`, `2019: 0.25`, `2020: 0.25`, `2021: 1.0`, `2022: 1.0`, `2023: 0.5`.
Replay (`2017-12-01..2023-12-31`, `record_weights=True`, `0` infeasible / `0` failed) matches official `daily_pnl.parquet` closely.

| Yr | Spearman IC | Pearson IC | D10–D1 Ann Grs | Q5–Q1 Ann Grs | `w*` IC (`r_res_20`) | `w*` IC (`fwd_20`) | Official Grs Ann (arith) | Long Leg | Short Leg | Replay Grs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018 | +0.01065 | -0.00087 | -1.52% | +1.29% | +0.00231 | +0.00217 | +15.51% | +2.98% | +12.53% | +16.06% |
| **2019** | **+0.01233** | **-0.00706** | +1.03% | +0.73% | **-0.01298** | **-0.01072** | **-7.21%** | +25.46% | **-32.67%** | -6.90% |
| 2020 | +0.00929 | +0.00517 | +4.19% | -2.52% | +0.01889 | +0.01517 | +17.47% | +53.64% | -36.16% | +17.65% |
| 2021 | +0.05403 | +0.02927 | +8.21% | +9.06% | +0.01598 | +0.01377 | +16.59% | +31.03% | -14.45% | +16.60% |
| 2022 | +0.02171 | +0.02745 | +13.01% | +6.01% | +0.02010 | +0.01364 | +11.40% | -16.62% | +28.02% | +11.59% |
| **2023** | **+0.02873** | **+0.00569** | +2.60% | +3.18% | **+0.00520** | **+0.00362** | **-0.64%** | +25.85% | **-26.49%** | -0.83% |

---

## 2. Root Cause of `2019` & `2023` Negative Gross P&L

Both years suffer from **two compounding structural issues** — one **translation/optimizer flaw** we MUST fix before Path B, and one **right-tail short-leg skew problem** intrinsic to pure `OHLCV+Comp+SI` signals:

### A. Translation / Concentration Bug (`lam = 0.25–0.5` + `2.0%` Cap + Unsmoothed Daily `z_t`)
1. **Concentration near the `2.0%` max single-name cap:** Because Val `lambda` tuning chased `~9%` vol under modest calibrated `mu`, it pinned `lam = 0.25` (`2018–2020`) and `0.5` (`2023`). That concentrated weights into extreme negative-`z` names (`avg_w = -1.47%` to `-1.87%` held for `100–252` days), turning a few right-tail winners into catastrophic portfolio hits:
   - **`2019` Top-10 detractors total `-1,412.5 bps` (`-14.1%` gross)** — **9/10 are shorts** (`RETA -253.9`, `WW -166.2`, `TNDM -157.3`, `LRCX -154.5`, `RRC +LONG -153.4`, `SAGE -120.8`, `NTNX -116.4`, `SNAP -97.9`, `AXL -97.6`, `WP -94.6` bps).
   - **`2023` Top-10 detractors total `-1,345.2 bps` (`-13.5%` gross)** — **7/10 are shorts** (`SMCI -202.6`, `BBIO +LONG -164.3`, `IMVT -161.7`, `APP -139.8`, `FSLY -125.3`, `RIVN -124.6`, `U -119.4`, `PODD +LONG -106.5`, `CBAY -104.0`, `S -97.1` bps).
   - **`FF48=34 (BusSv)`** alone drove **`-221.2 bps` net** in `2019` (Long `+506.3`, **Short `-727.4`**) and **`-337.1 bps` net** in `2023` (Long `+843.6`, **Short `-1,180.7`**).
2. **Spearman-to-Pearson collapse (rank target mismatch):** `y_rank` optimizes monotonic order (Spearman), **not** dollar-weighted linear returns (Pearson). In `2019`, Spearman `+0.01233` flipped to **Pearson `-0.00706`** (`w*` IC `-0.01298`); in `2023`, Spearman `+0.02873` collapsed 5× to **Pearson `+0.00569`** (`w*` IC `+0.00520`).
3. **Day-to-day jitter / churn on an `H = 20` signal:**

| Yr | `|Δz_1d|` | `|Δz_20d|` | Signal Churn (`20d`) | Weight Churn (`20d`) | `1–5d` Trade Flip | Entry `1d` (bps) | Entry `5d` (bps) | Entry `20d` (bps) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018 | 0.161 | 0.455 | 85.8% | 44.9% | 17.5% | +3.83 | +19.69 | +22.97 |
| **2019** | 0.150 | 0.453 | **85.0%** | **42.3%** | **17.6%** | +3.23 | +2.28 | **+6.13** |
| 2020 | 0.192 | 0.598 | 84.2% | 55.3% | 24.6% | -0.11 | -3.76 | +29.71 |
| 2021 | 0.103 | 0.361 | 83.1% | 47.2% | 20.0% | +4.13 | +20.34 | +10.24 |
| 2022 | 0.131 | 0.395 | 84.8% | 53.6% | 22.0% | +0.16 | -2.98 | -17.05 |
| **2023** | 0.124 | 0.390 | **84.5%** | **49.6%** | **20.3%** | +2.98 | **-4.37** | **-7.15** |

   - **83–86%** of daily `z_t` movement is jitter rather than 20-day rank migration.
   - **42–55%** of daily optimizer trading cancels out within 20 days; **18–25%** reverses within `1–5` days.
   - In `2023`, newly entered trades earn `+2.98 bps` at `1d` (mean-reversion bounce) then **bleed `-4.37 bps` at `5d` and `-7.15 bps` at `20d`**.

### B. FF48 Worst / Best Industries (`2019` & `2023`, gross bps)
- **`2019` Worst 5:** `BusSv (-221.2; L +506.3 / S -727.4)`, `PerSv (-213.5)`, `Hlth (-167.6)`, `Oil (-165.3)`, `Steel (-103.2)`
- **`2019` Best 5:** `Util (+388.3)`, `Drugs (+219.0)`, `Rubbr (+90.5)`, `Whlsl (+56.3)`, `Comps (+35.8)`
- **`2023` Worst 5:** `BusSv (-337.1; L +843.6 / S -1180.7)`, `MedEq (-283.7)`, `Fin (-278.7)`, `Comps (-215.5)`, `LabEq (-96.6)`
- **`2023` Best 5:** `Whlsl (+345.9)`, `Drugs (+341.1)`, `Meals (+133.0)`, `Fun (+123.7)`, `Toys (+122.9)`

### Pre-Path-B Engineering Fixes Required (Before Testing New Data)
1. **Tighten single-name cap (`2.0% → 0.5%–0.75%`) & floor `lam` (avoid `0.25` corner solution):** stops single parabolic shorts (`SMCI`, `RETA`, `LRCX`, `IMVT`) from imposing `-150` to `-250 bps` hits.
2. **Smooth `z_t` causally (e.g., 5–10d EMA) or rebalance on staggered sleeves / lower frequency** to eliminate the `85%` daily signal jitter and `42–55%` canceling weight churn.
3. **Evaluate Pearson IC + dollar-weighted tail risk** alongside Spearman IC when comparing `y_rank` vs `y_vol` / winsorized return targets.

---

## 3. Local Path B Data Inventory (`/Users/doxncwfn/Quant/data/`)

**Zero Path B orthogonal datasets are currently present locally** (no I/B/E/S, OptionMetrics, Thomson/EDGAR Form 4, or 8-K/news files).

Existing files (strictly `<= 2023-12-31`):

| File | Size | Cols | Rows (`<= 2023`) | Date Col & Coverage (`<= 2023-12-31`) |
|---|---:|---:|---:|---|
| `/Users/doxncwfn/Quant/data/US.parquet` | 3,618.16 MB | 50 | 105,300,311 | `dlycaldt`: `1925-12-31..2023-12-29` |
| `/Users/doxncwfn/Quant/data/compustat_fundq_pit.parquet` | 86.63 MB | 34 | 1,621,234 | `datadate`: `1988-01-31..2023-12-31` |
| `/Users/doxncwfn/Quant/data/compustat_fundq.parquet` | 76.67 MB | 30 | 1,788,764 | `datadate`: `1961-03-31..2023-12-31` |
| `/Users/doxncwfn/Quant/data/compustat_shortint.parquet` | 38.92 MB | 9 | 4,522,227 | `datadate`: `1973-01-15..2023-12-29` |
| `/Users/doxncwfn/Quant/data/ff5.csv` | 1.15 MB | 8 | 15,229 | `date`: `1963-07-01..2023-12-29` |
| `/Users/doxncwfn/Quant/data/ccm_lnkhist.parquet` | 1.09 MB | 8 | 118,176 | `linkdt`: `1946-01-01..2023-12-31` |
| `/Users/doxncwfn/Quant/data/stkdelists.parquet` | 0.39 MB | 9 | 28,363 | `delistingdt`: `1926-02-24..2023-12-29` |

**Recommended WRDS / EDGAR Pulls for Path B (strictly `<= 2023-12-31` for dev, separate locked `2024–2025` pull only after freeze):**
1. **I/B/E/S Detail & Link (highest ROI, clean PIT timestamps):** `ibes.detu_epsus` (individual analyst EPS revisions, `anndats`/`actdats`), `ibes.actu_epsus` (actuals/surprises), `wrdsapps.ibcrsphist` (PERMNO–IBES ticker link).
2. **OptionMetrics (implied skew/IV/call-put demand):** `optionm.vsurfd` (standardized volatility surface: 30d/91d IV, skew, term structure) + `optionm.secnmd` / `wrdsapps.opcrsphist` link.
3. **Insider Trades (Form 4, WRDS Thomson or free SEC EDGAR):** `tfn.table1` (Thomson Insider) or SEC EDGAR Form 4 XML bulk (`2004–2023`).
