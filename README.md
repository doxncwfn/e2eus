# e2eus — Point-in-Time US Equity Ranking & Convex Portfolio Optimization

> **Current Status: Frozen & Stopped at `v4.1` (Vault Unsealed).**
> The untouched `2024–2025` Vault was unsealed once on the frozen `v4.1` configuration (`primary` Net Sharpe **`-0.659`**, `raw_qhs` **`-0.512`**, `2x` **`-0.966`**; `compustat_shortint` ended `2024-12-31`). Pure `OHLCV + Compustat + Short Interest` research is **closed**. See [docs/reports/FREEZE_SUMMARY.md](docs/reports/FREEZE_SUMMARY.md) for the complete final record.

End-to-end quantitative equity research pipeline built on licensed WRDS/CRSP CIZ (`dsf_v2`), Compustat quarterly fundamentals (`comp.fundq`), and short interest data (`1992–2025`), combining strict point-in-time (PIT) hygiene, purged walk-forward modeling, conic portfolio optimization (`CVXPY` + `Clarabel`), and causal sequence modeling (`PyTorch`).

> **Data Licensing Notice:** Raw WRDS/CRSP/Compustat datasets and derived daily/panel artifacts are **not** tracked in this repository and must remain local under your institutional WRDS license.

---

## Key Highlights (`2005–2017` Dev OOS, Locked Test Untouched)

- **Final Regime Summary (`v4.1` Frozen Engine, `H = 20`, `$25M` AUM, `htb_shortint`, `5 bps` floor):**
  - `2005–2017` (*Dev*): Gross S **`+1.879`**, Net S **`+1.043`**, 2W TO `30.0x`, Max DD `-12.54%`, FF5+UMD α `+3.33%` (`t=+2.94`).
  - `2018–2023` (*Contaminated Dev / Post-Mortem*): Gross S **`+0.966`**, Net S **`+0.529`**, 2W TO `17.8x`, Max DD `-7.57%`, FF5+UMD α `+2.02%` (`t=+1.10`).
  - `2024–2025` (*One-Shot Vault, now unsealed/burned*): Gross S **`-0.168`**, Net S **`-0.659`**, 2W TO `26.9x`, Max DD `-11.83%`, FF5+UMD α `-4.28%` (`t=-1.23`).
  - Root cause: post-2017 right-tail short-squeeze skew explosion + `y_rank` blindness (`PeIC/SpIC`: `91% → 46% → 29% → 8%`), compounded by `compustat_shortint` ending `2024-12-31`. See [docs/reports/v4_1_decay_diagnosis.md](docs/reports/v4_1_decay_diagnosis.md).
- **CRSP CIZ Hygiene & Universe:**
  - `dlyprcflg == 'BA'`, prior-day exchange/eligibility carry-forward on `dlydelflg == 'Y'`, and performance-only delisting return fallbacks (`-30%` NYSE/AMEX, `-55%` Nasdaq).
  - Pre-2004 Nasdaq volume adjustments (Gao & Ritter, 2010; Anderson & Dyl, 2005) and Ken French FF48 industry mapping (`Siccodes48.txt`).
  - Liquidity/price hysteresis universe (enter `<= 1,000`, exit `> 1,200`) with hard-to-borrow (HTB) short-only screens (`is_htb` and `htb_shortint`).
- **4-Way Orthogonal Data Ablation (`2005–2017`, `$25M` AUM, Quoted Costs, `Clarabel`):**

| Model | Feature Set | #Cols | Rank IC | NW t | Net Sharpe | 2W TO | Max DD | Gates |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Ridge | OHLCV + Compustat + SI | 47 | +0.02073 | 12.24 | +0.578 | 15.7x | -4.92% | FAIL (PPPPF) |
| LightGBM | OHLCV | 25 | +0.02649 | 17.70 | +1.569 | 93.0x | -7.59% | PASS (PPPPP) |
| LightGBM | OHLCV + Compustat | 39 | +0.02725 | 18.00 | +1.664 | 80.7x | -6.82% | PASS (PPPPP) |
| LightGBM | OHLCV + Short Interest | 33 | +0.02941 | 20.08 | +2.266 | 96.0x | -8.00% | PASS (PPPPP) |
| LightGBM | OHLCV + Compustat + SI | 47 | +0.03016 | 20.44 | +2.300 | 86.9x | -7.52% | PASS (PPPPP) |

- **Phase 2 Freeze Audit (Turnover-Controlled `pen20`, `lam=2.0, rho=1.0, decay=1.0, opt_c_mult=2.0`, `$25M` AUM):**
  - `is_htb`: Net Sharpe **`+1.987`**, 2W TO `58.3x`, Max DD `-10.85%`, FF5+UMD α `+15.33%` (NW `t = +6.64`), DSR (`N_strat=19`) **`0.9973`**.
  - `htb_shortint`: Net Sharpe **`+1.735`**, 2W TO `58.7x`, Max DD `-9.05%`, FF5+UMD α `+12.42%` (NW `t = +5.92`), DSR (`N_strat=19`) **`0.9683`**.
  - `3,271 / 3,271` trading days solved `OPTIMAL` with `Clarabel` (`0` infeasible, `0` failed).

---

## Repository Structure

```text
e2eus/
├── src/e2eus/
│   ├── config.py          # Frozen Phase 1/1.5/2 constants, paths, & locked-test boundary
│   ├── loader.py          # CRSP CIZ loader with >= 2018-01-01 temporal guard
│   ├── ff48.py            # Ken French FF48 SIC mapping parser
│   ├── ingestion.py       # Hygiene, Nasdaq volume divisors, delisting fallbacks
│   ├── universe.py        # Hysteresis universe & HTB short-only screens
│   ├── fundamentals.py    # Strictly PIT Compustat fundq alignment via CCM link & rdq
│   ├── short_interest.py  # Lagged short interest features & htb_shortint flag
│   ├── features.py        # Causal price/volume/microstructure & residual features
│   ├── labels.py          # Tradable forward return targets (r_res, y_rank, sigma_h_res)
│   ├── v4_labels.py       # H=20 open-to-open labels with guaranteed exit_date tracking
│   ├── pipeline.py        # End-to-end Phase 1 / 1.5 panel builder
│   ├── signals.py         # Purged walk-forward folds, feature sets, Rank IC, TrialLogger
│   ├── calibration.py     # Causal mu calibration (OLS Fix #1, Robust Rank-IC × MAD, 5d EMA)
│   ├── optimizer.py       # CVXPY + Clarabel conic optimizer (power-cone market impact)
│   ├── backtest.py        # Quoted-spread & borrow-aware daily backtest engine
│   ├── gates.py           # Newey-West t-stats, block bootstrap CIs, & DSR gates
│   └── tcn.py             # Phase 3 Dilated Causal TCN + static fusion (strictly causal)
├── scripts/
│   ├── run_phase1.py
│   ├── run_phase1_5_audit.py
│   ├── run_phase2.py
│   ├── run_phase2_ablation.py
│   ├── run_phase2_freeze_audit.py
│   ├── run_phase3_tcn.py
│   ├── run_phase4_preunseal_to_lock.py
│   ├── run_phase4_locked_test.py
│   ├── run_phase4_postmortem.py
│   ├── run_v33.py
│   ├── run_v4_h20.py
│   ├── run_v4_1_fix.py
│   └── run_v4_1_vault_oneshot.py
├── tests/
│   ├── test_hygiene.py
│   ├── test_leakage.py
│   ├── test_orthogonal_data.py
│   ├── test_ablation_hygiene.py
│   ├── test_optimizer.py
│   ├── test_backtest.py
│   ├── test_tcn.py
│   ├── test_v4.py
│   └── test_v4_1.py
├── docs/
│   ├── specs/             # Frozen methodology specs (v2 -> v4_0)
│   └── reports/           # Final reports, INDEX.md, & trial ledgers
└── reports/               # Generated summary charts
```

---

## Setup

Requires Python `3.12` and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env   # fill in local credentials if needed
```

### Local Data Prerequisites (`data/`, gitignored)

Place or symlink licensed source files under `data/`:

| Path | Description |
|---|---|
| `data/US.parquet` | CRSP CIZ `dsf_v2` daily equity data (`1992–2025`) |
| `data/Siccodes48.txt` | Ken French 48-industry SIC mapping table |
| `data/ccm_lnkhist.parquet` | CRSP/Compustat Merged link history |
| `data/compustat_fundq_pit.parquet` | Compustat quarterly fundamentals aligned by `rdq` |
| `data/compustat_shortint.parquet` | Compustat short interest panel |
| `data/stkdelists.parquet` | CRSP delisting table |

---

## Running the Pipeline & Tests

```bash
# Run verification suite (prefix-invariance, leakage, hygiene, optimizer, TCN causality)
uv run pytest

# Phase 1: CRSP hygiene, FF48, universe, causal features & labels
uv run python scripts/run_phase1.py

# Phase 1.5: Compustat & short interest PIT audit
uv run python scripts/run_phase1_5_audit.py

# Phase 2: 4-way orthogonal ablation & freeze audit (2005–2017 Dev OOS)
uv run python scripts/run_phase2_ablation.py
uv run python scripts/run_phase2_freeze_audit.py

# Phase 3: Dilated Causal TCN + static fusion (runs on Apple MPS when available)
uv run python scripts/run_phase3_tcn.py
```

---

## Methodology Notes

- **Purged Walk-Forward:** 10-year train / 2-year validation / 6-day purge window; `label_exit_date` strictly precedes validation start.
- **Anti-Overfitting Controls:** Every evaluated experiment is appended to `docs/reports/phase2_trials.jsonl` for exact Deflated Sharpe Ratio (DSR) accounting (Bailey & López de Prado, 2014).
- **Transaction Cost Realism:** Half-spread floor (`3 bps`), commission (`2 bps`), borrow (`50 bps` annualized, `150 bps` stress), and `|Δw|^(3/2)` market-impact power cone solved via `Clarabel`.
