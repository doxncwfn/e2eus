"""Phase 2.1 runner for src/cn v2.0a: CryUshio PIT valuation + dwjoeikr 1m->5m ingest + limit audit."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from cn.config import REPORTS_DIR
from cn.data.ingest_v2 import (
    audit_rule_limits_vs_dolthub,
    get_target_symbols,
    ingest_cryushio_valuation,
    ingest_dwjoeikr_intraday,
)


def _fmt_bool_pass(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def render_audit_report(
    val_audit: dict[str, Any],
    intra_audit: dict[str, Any],
    lim_audit: dict[str, Any],
    csi_count: int,
    target_count: int,
) -> str:
    val_can_ok = all(v["present"] for v in val_audit["canaries"].values())
    intra_can_ok = all(v["present"] for v in intra_audit["canaries"].values())
    val_cov_ok = val_audit["csi1000_pct"] >= 99.0
    intra_cov_ok = intra_audit["csi1000_pct"] >= 99.0
    lim_ok = lim_audit["clean_scope_within_1tick_pct"] >= 99.0
    no_bj_ok = val_audit["bj_count"] == 0 and intra_audit["bj_count"] == 0
    compact_ok = intra_audit["file_mb"] < 1000.0

    lines: list[str] = [
        "# Phase 2.1 Data Audit — `src/cn` v2.0a (Zero-Token Survivorship-Free Sources)",
        "",
        f"- **Generated:** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- **Target Universe:** `{csi_count}` CSI 1000 union symbols (`{target_count}` including delisted canaries)",
        "- **Spec Reference:** `docs/specs/cn/v2_0.md` (Option B — Zero-Token, 100% Free Public Feeds)",
        "- **Contamination Notice:** `2024-07-01..2026-12-21` is permanently labeled **Contaminated Dev**; forward paper trading (`2027-01+`) is the sole untouched OOS gate.",
        "",
        "## 1. Hygiene Gate Scorecard",
        "",
        "| Gate | Result | Metric | Threshold |",
        "| :--- | :---: | :--- | :--- |",
        f"| CryUshio delisted canaries | **{_fmt_bool_pass(val_can_ok)}** | `{sum(v['present'] for v in val_audit['canaries'].values())}/5` | `5/5` |",
        f"| CryUshio CSI 1000 coverage | **{_fmt_bool_pass(val_cov_ok)}** | `{val_audit['csi1000_hit']}/{val_audit['csi1000_total']}` (`{val_audit['csi1000_pct']}%`) | `>= 99.0%` |",
        f"| dwjoeikr delisted canaries | **{_fmt_bool_pass(intra_can_ok)}** | `{sum(v['present'] for v in intra_audit['canaries'].values())}/5` | `5/5` |",
        f"| dwjoeikr CSI 1000 coverage | **{_fmt_bool_pass(intra_cov_ok)}** | `{intra_audit['csi1000_hit']}/{intra_audit['csi1000_total']}` (`{intra_audit['csi1000_pct']}%`) | `>= 99.0%` |",
        f"| Zero Beijing Exchange (`BJ*`) | **{_fmt_bool_pass(no_bj_ok)}** | val=`{val_audit['bj_count']}`, intra=`{intra_audit['bj_count']}` | `0` |",
        f"| Compact intraday cache size | **{_fmt_bool_pass(compact_ok)}** | `{intra_audit['file_mb']} MB` (from `{intra_audit['streamed_gb']} GB` streamed) | `< 1,000 MB` |",
        f"| DoltHub rule-limit recon (Main/pre-reform, same pre) | **{_fmt_bool_pass(lim_ok)}** | `{lim_audit['clean_scope_within_1tick_pct']}%` (`n={lim_audit['clean_scope_rows']:,}`; ST `{lim_audit['st_clean_within_1tick_pct']}%`) | `>= 99.0%` |",
        "",
        "## 2. Layer 3 — `CryUshio/ashare-market-base` PIT Valuation Cache (`is_st`, `circ_mv`, `turn`)",
        "",
        f"- **Cache Path:** `{val_audit['path']}` (`{val_audit['file_mb']} MB`, downloaded `{val_audit['downloaded_mb']} MB`)",
        f"- **Rows / Symbols:** `{val_audit['rows']:,}` rows, `{val_audit['unique_symbols']}` unique symbols",
        f"- **Date Range:** `{val_audit['min_date']}` -> `{val_audit['max_date']}`",
        f"- **Total `is_st == 1` Stock-Days:** `{val_audit['st_stock_days']:,}`",
        f"- **Decimal `turn` Median:** `{val_audit['turn_median']}` | Non-positive `circ_mv` rows: `{val_audit['circ_mv_nonpos']}`",
        f"- **Null Counts:** `{json.dumps(val_audit['null_counts'])}`",
        f"- **Tail Carry-Forward vs Qlib:** `{val_audit['carry_forward_rows']}` rows on dates `{val_audit['carry_forward_dates']}` (max 1 trading day carry-forward in `v2.0a`)",
        f"- **Missing CSI 1000 Symbols (`{len(val_audit['csi1000_missing'])}`):** `{val_audit['csi1000_missing']}`",
        "- **Excluded Columns:** `pe_ttm`, `pb_mrq`, `ps_ttm` (NULL before `2021-05-17`).",
        "",
        "### Delisted Canaries (CryUshio Valuation)",
        "",
        "| Symbol | Present | Rows | First Date | Last Date | ST Days |",
        "| :--- | :---: | ---: | :--- | :--- | ---: |",
    ]
    for sym, info in val_audit["canaries"].items():
        lines.append(
            f"| `{sym}` | `{info['present']}` | `{info['rows']}` | `{info['min_date']}` | `{info['max_date']}` | `{info['st_days']}` |"
        )

    lines += [
        "",
        "## 3. Layer 5 — `dwjoeikr/cn-ashare-1min` Compact 5m Intraday Feature Cache",
        "",
        f"- **Cache Path:** `{intra_audit['path']}` (`{intra_audit['file_mb']} MB`, zero raw 1m shards retained)",
        f"- **Streamed:** `{intra_audit['streamed_gb']} GB` across `{intra_audit['shards_processed']}` processed shards (`{intra_audit['shards_skipped']}` non-CSI1000 shards skipped)",
        f"- **Repair Rows Applied:** `{intra_audit['repair_applied_rows']}`",
        f"- **Rows / Valid (`n_5m_bars >= 12`):** `{intra_audit['rows']:,}` / `{intra_audit['valid_bar_days']:,}`",
        f"- **Unique Symbols:** `{intra_audit['unique_symbols']}` | **Date Range:** `{intra_audit['min_date']}` -> `{intra_audit['max_date']}`",
        f"- **Missing CSI 1000 Symbols (`{len(intra_audit['csi1000_missing'])}`):** `{intra_audit['csi1000_missing']}`",
        "",
        "### Delisted Canaries (dwjoeikr Intraday)",
        "",
        "| Symbol | Present | Rows | Valid Days (`>=12` bars) | First Date | Last Date |",
        "| :--- | :---: | ---: | ---: | :--- | :--- |",
    ]
    for sym, info in intra_audit["canaries"].items():
        lines.append(
            f"| `{sym}` | `{info['present']}` | `{info['rows']}` | `{info['valid_days']}` | `{info['min_date']}` | `{info['max_date']}` |"
        )

    lines += [
        "",
        "### Intraday 15-Feature Distribution Summary",
        "",
        "| Feature | Null % | P01 | Median | P99 |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for col, st in intra_audit["feature_stats"].items():
        lines.append(f"| `{col}` | `{st['null_pct']}%` | `{st['p01']}` | `{st['median']}` | `{st['p99']}` |")

    lines += [
        "",
        "## 4. Layer 4 — Offline Audit of Rule-Based `±5/10/20%` Limits vs DoltHub (`final_a_stock_limit`)",
        "",
        f"- **Stratified Sample:** `{lim_audit['n_dates']}` trading dates (`{lim_audit['first_date']}` -> `{lim_audit['last_date']}`)",
        f"- **Matched Non-Suspended CSI 1000 Rows (`listing_days >= 60`):** `{lim_audit['matched_rows']:,}`",
        f"- **Overall Exact Match (`<= 1e-4`):** `{lim_audit['exact_match_pct']}%` | **Within 1 Tick (`<= 0.01 RMB`):** `{lim_audit['within_1tick_pct']}%`",
        f"- **Same Preclose Subset (`n = {lim_audit['same_preclose_rows']:,}`):** Exact `{lim_audit['same_preclose_exact_pct']}%` | Within 1 Tick (all boards): `{lim_audit['same_preclose_within_1tick_pct']}%`",
        f"- **Main Board & Pre-Reform ChiNext (`n = {lim_audit['clean_scope_rows']:,}`, excluding DoltHub's hardcoded `±10%`/`±5%` bug on `SH688` & post-`2020-08-24` `SZ300/301`):** Exact `{lim_audit['clean_scope_exact_pct']}%` | **Within 1 Tick:** **`{lim_audit['clean_scope_within_1tick_pct']}%`**",
        f"- **ST Subset (Main/pre-reform `n = {lim_audit['st_clean_rows']}` / all `n = {lim_audit['st_rows']}`):** Within 1 Tick **`{lim_audit['st_clean_within_1tick_pct']}%`** / `{lim_audit['st_within_1tick_pct']}%`",
        f"- **Discrepancies (`> 0.01 RMB`):** `{lim_audit['n_misses']}` total (`{lim_audit['miss_same_preclose']}` same preclose — all DoltHub `±10%` bug on 20% boards, `{lim_audit['miss_diff_preclose']}` differing preclose / ex-dividend adjustment)",
        "",
        "### Realized Exchange Price-Bound Audit (`2020-08-24..2026-12-21`, Full CSI 1000)",
        "",
        "| Board | `is_st` | Stock-Days | `high <= up_limit + 0.015` | `low >= dn_limit - 0.015` | Days `> +5.5%` | Days `> +11%` | Days `> +20.5%` |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *[
            f"| `{r['board']}` | `{r['is_st']}` | `{r['n']:,}` | `{r['hi_ok_pct']}%` | `{r['lo_ok_pct']}%` | `{r['days_gt_5_5pct']:,}` | `{r['days_gt_11pct']:,}` | `{r['days_gt_20_5pct']:,}` |"
            for r in lim_audit.get("realized_bounds", [])
        ],
        "",
    ]

    if lim_audit["sample_misses"]:
        lines += [
            "### Top Sample Discrepancies (up to 10)",
            "",
            "| Date | Symbol | `is_st` | Limit % | Qlib Pre | Dolt Pre | Rule Up | Dolt Up | Rule Dn | Dolt Dn |",
            "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for m in lim_audit["sample_misses"]:
            lines.append(
                f"| `{m['trade_date']}` | `{m['symbol']}` | `{m['is_st']}` | `{m['limit_pct']}` "
                f"| `{m['raw_preclose']}` | `{m['dolt_pre_close']}` | `{m['up_limit_px']}` "
                f"| `{m['dolt_up_limit']}` | `{m['down_limit_px']}` | `{m['dolt_down_limit']}` |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2.1 v2.0a Zero-Token Data Ingest & Audit")
    parser.add_argument("--workers", type=int, default=4, help="Parallel shard download/aggregate workers")
    parser.add_argument("--force-val", action="store_true", help="Re-download CryUshio valuation cache")
    parser.add_argument("--force-intra", action="store_true", help="Re-stream dwjoeikr intraday cache")
    parser.add_argument("--skip-intra", action="store_true", help="Skip intraday ingest (debug)")
    parser.add_argument("--n-limit-dates", type=int, default=24, help="Number of DoltHub audit dates")
    args = parser.parse_args()

    csi_union, target_symbols = get_target_symbols()
    print(f"[Phase 2.1] Target symbols: {len(csi_union)} CSI1000 union, {len(target_symbols)} incl. canaries", flush=True)

    val_audit = ingest_cryushio_valuation(csi_union, target_symbols, force=args.force_val)
    lim_audit = audit_rule_limits_vs_dolthub(n_dates=args.n_limit_dates)

    if args.skip_intra:
        intra_audit = {"canaries": {}, "csi1000_pct": 0.0, "csi1000_hit": 0, "csi1000_total": len(csi_union),
                       "bj_count": 0, "file_mb": 0.0, "streamed_gb": 0.0, "shards_processed": 0,
                       "shards_skipped": 0, "repair_applied_rows": 0, "rows": 0, "valid_bar_days": 0,
                       "unique_symbols": 0, "min_date": None, "max_date": None, "csi1000_missing": [],
                       "feature_stats": {}, "path": "skipped"}
    else:
        intra_audit = ingest_dwjoeikr_intraday(csi_union, target_symbols, max_workers=args.workers, force=args.force_intra)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "v2_0a_data_audit.md"
    report_path.write_text(
        render_audit_report(val_audit, intra_audit, lim_audit, len(csi_union), len(target_symbols)),
        encoding="utf-8",
    )
    print(f"[Phase 2.1] Wrote audit report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
