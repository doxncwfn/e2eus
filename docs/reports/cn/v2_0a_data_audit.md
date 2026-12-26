# Phase 2.1 Data Audit — `src/cn` v2.0a (Zero-Token Survivorship-Free Sources)

- **Generated:** `2026-12-26 20:32:20`
- **Target Universe:** `2804` CSI 1000 union symbols (`2806` including delisted canaries)
- **Spec Reference:** `docs/specs/cn/v2_0.md` (Option B — Zero-Token, 100% Free Public Feeds)
- **Contamination Notice:** `2024-07-01..2026-12-21` is permanently labeled **Contaminated Dev**; forward paper trading (`2027-01+`) is the sole untouched OOS gate.

## 1. Hygiene Gate Scorecard

| Gate | Result | Metric | Threshold |
| :--- | :---: | :--- | :--- |
| CryUshio delisted canaries | **PASS** | `5/5` | `5/5` |
| CryUshio CSI 1000 coverage | **PASS** | `2800/2804` (`99.857%`) | `>= 99.0%` |
| dwjoeikr delisted canaries | **PASS** | `5/5` | `5/5` |
| dwjoeikr CSI 1000 coverage | **PASS** | `2804/2804` (`100.0%`) | `>= 99.0%` |
| Zero Beijing Exchange (`BJ*`) | **PASS** | val=`0`, intra=`0` | `0` |
| Compact intraday cache size | **PASS** | `732.51 MB` (from `28.72 GB` streamed) | `< 1,000 MB` |
| DoltHub rule-limit recon (Main/pre-reform, same pre) | **PASS** | `99.995%` (`n=20,588`; ST `97.436%`) | `>= 99.0%` |

## 2. Layer 3 — `CryUshio/ashare-market-base` PIT Valuation Cache (`is_st`, `circ_mv`, `turn`)

- **Cache Path:** `data/cn/cache/cn_valuation_pit_2014_2026.parquet` (`77.48 MB`, downloaded `0.0 MB`)
- **Rows / Symbols:** `7,025,779` rows, `2802` unique symbols
- **Date Range:** `2014-01-02` -> `2026-12-18`
- **Total `is_st == 1` Stock-Days:** `186,277`
- **Decimal `turn` Median:** `0.016413` | Non-positive `circ_mv` rows: `0`
- **Null Counts:** `{"symbol": 0, "trade_date": 0, "is_st": 0, "circ_mv": 142939, "turn": 4690}`
- **Tail Carry-Forward vs Qlib:** `1000` rows on dates `['2026-12-21']` (max 1 trading day carry-forward in `v2.0a`)
- **Missing CSI 1000 Symbols (`4`):** `['SH601313', 'SZ000022', 'SZ000043', 'SZ300114']`
- **Excluded Columns:** `pe_ttm`, `pb_mrq`, `ps_ttm` (NULL before `2021-05-17`).

### Delisted Canaries (CryUshio Valuation)

| Symbol | Present | Rows | First Date | Last Date | ST Days |
| :--- | :---: | ---: | :--- | :--- | ---: |
| `SH600005` | `True` | `665` | `2014-01-02` | `2017-01-23` | `0` |
| `SH600074` | `True` | `1046` | `2014-05-27` | `2020-05-26` | `319` |
| `SH600614` | `True` | `1229` | `2014-01-02` | `2020-06-22` | `280` |
| `SZ000018` | `True` | `1337` | `2014-01-02` | `2020-01-06` | `165` |
| `SZ002260` | `True` | `922` | `2014-01-02` | `2019-04-26` | `218` |

## 3. Layer 5 — `dwjoeikr/cn-ashare-1min` Compact 5m Intraday Feature Cache

- **Cache Path:** `data/cn/cache/cn_intraday_5m_features_2014_2026.parquet` (`732.51 MB`, zero raw 1m shards retained)
- **Streamed:** `28.72 GB` across `241` processed shards (`0` non-CSI1000 shards skipped)
- **Repair Rows Applied:** `2266`
- **Rows / Valid (`n_5m_bars >= 12`):** `7,079,688` / `7,076,283`
- **Unique Symbols:** `2806` | **Date Range:** `2014-01-02` -> `2026-12-21`
- **Missing CSI 1000 Symbols (`0`):** `[]`

### Delisted Canaries (dwjoeikr Intraday)

| Symbol | Present | Rows | Valid Days (`>=12` bars) | First Date | Last Date |
| :--- | :---: | ---: | ---: | :--- | :--- |
| `SH600005` | `True` | `665` | `664` | `2014-01-02` | `2017-01-23` |
| `SH600074` | `True` | `1046` | `1043` | `2014-05-27` | `2020-05-26` |
| `SH600614` | `True` | `1259` | `1253` | `2014-01-02` | `2021-07-14` |
| `SZ000018` | `True` | `1337` | `1330` | `2014-01-02` | `2020-01-06` |
| `SZ002260` | `True` | `952` | `941` | `2014-01-02` | `2022-06-16` |

### Intraday 15-Feature Distribution Summary

| Feature | Null % | P01 | Median | P99 |
| :--- | ---: | ---: | ---: | ---: |
| `open_30m_ret` | `0.06%` | `-0.045833` | `0.0` | `0.060277` |
| `close_30m_ret` | `0.1%` | `-0.022478` | `0.0` | `0.023247` |
| `midday_ret` | `0.06%` | `-0.051875` | `-0.000372` | `0.067327` |
| `intraday_rv_5m` | `0.05%` | `0.007094` | `0.020493` | `0.077475` |
| `intraday_rv_jump` | `0.05%` | `0.044137` | `0.189687` | `0.670855` |
| `first_30m_vol_share` | `0.05%` | `0.067943` | `0.242183` | `0.602512` |
| `afternoon_vol_share` | `0.05%` | `0.118655` | `0.415231` | `0.72713` |
| `vwap_skew_5m` | `0.05%` | `-1.863001` | `0.234753` | `3.663602` |
| `signed_vol_imb_5m` | `0.05%` | `-0.486728` | `-0.009624` | `0.484397` |
| `close_to_vwap_last30m` | `0.1%` | `-0.009596` | `0.00029` | `0.010566` |
| `open_30m_ret_ma5` | `0.1%` | `-0.019078` | `0.000233` | `0.027342` |
| `close_30m_ret_ma5` | `0.11%` | `-0.00964` | `0.000171` | `0.009994` |
| `intraday_rv_jump_ma5` | `0.1%` | `0.103101` | `0.212656` | `0.409676` |
| `afternoon_vol_share_ma5` | `0.1%` | `0.240149` | `0.422067` | `0.579199` |
| `signed_vol_imb_5m_ma5` | `0.1%` | `-0.240674` | `-0.01072` | `0.225996` |

## 4. Layer 4 — Offline Audit of Rule-Based `±5/10/20%` Limits vs DoltHub (`final_a_stock_limit`)

- **Stratified Sample:** `24` trading dates (`2015-06-01` -> `2023-06-12`)
- **Matched Non-Suspended CSI 1000 Rows (`listing_days >= 60`):** `22,930`
- **Overall Exact Match (`<= 1e-4`):** `82.438%` | **Within 1 Tick (`<= 0.01 RMB`):** `89.782%`
- **Same Preclose Subset (`n = 22,861`):** Exact `82.687%` | Within 1 Tick (all boards): `90.053%`
- **Main Board & Pre-Reform ChiNext (`n = 20,588`, excluding DoltHub's hardcoded `±10%`/`±5%` bug on `SH688` & post-`2020-08-24` `SZ300/301`):** Exact `91.816%` | **Within 1 Tick:** **`99.995%`**
- **ST Subset (Main/pre-reform `n = 39` / all `n = 40`):** Within 1 Tick **`97.436%`** / `95.0%`
- **Discrepancies (`> 0.01 RMB`):** `2343` total (`2274` same preclose — all DoltHub `±10%` bug on 20% boards, `69` differing preclose / ex-dividend adjustment)

### Realized Exchange Price-Bound Audit (`2020-08-24..2026-12-21`, Full CSI 1000)

| Board | `is_st` | Stock-Days | `high <= up_limit + 0.015` | `low >= dn_limit - 0.015` | Days `> +5.5%` | Days `> +11%` | Days `> +20.5%` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Main (10%/5% ST)` | `0` | `1,048,365` | `100.0%` | `99.973%` | `77,328` | `0` | `0` |
| `Main (10%/5% ST)` | `1` | `1,082` | `100.0%` | `99.815%` | `0` | `0` | `0` |
| `ChiNext/STAR (20%)` | `0` | `482,382` | `100.0%` | `99.952%` | `52,549` | `10,914` | `0` |
| `ChiNext/STAR (20%)` | `1` | `204` | `100.0%` | `100.0%` | `39` | `9` | `0` |

### Top Sample Discrepancies (up to 10)

| Date | Symbol | `is_st` | Limit % | Qlib Pre | Dolt Pre | Rule Up | Dolt Up | Rule Dn | Dolt Dn |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2022-05-26` | `SH605117` | `0` | `0.1` | `260.63` | `185.31` | `286.69` | `203.84` | `234.57` | `166.78` |
| `2022-05-26` | `SZ300613` | `0` | `0.2` | `119.7` | `62.84` | `143.64` | `69.12` | `95.76` | `56.56` |
| `2022-05-26` | `SH688198` | `0` | `0.2` | `169.87` | `120.98` | `203.84` | `133.08` | `135.9` | `108.88` |
| `2020-12-25` | `SZ300751` | `0` | `0.2` | `700.1` | `700.1` | `840.12` | `770.11` | `560.08` | `630.09` |
| `2021-09-06` | `SZ300751` | `0` | `0.2` | `657.05` | `657.05` | `788.46` | `722.76` | `525.64` | `591.35` |
| `2021-05-07` | `SZ300751` | `0` | `0.2` | `599.79` | `599.79` | `719.75` | `659.77` | `479.83` | `539.81` |
| `2021-09-06` | `SH688200` | `0` | `0.2` | `541.55` | `541.55` | `649.86` | `595.71` | `433.24` | `487.4` |
| `2022-01-13` | `SZ300769` | `0` | `0.2` | `535.01` | `535.01` | `642.01` | `588.51` | `428.01` | `481.51` |
| `2021-09-06` | `SH688188` | `0` | `0.2` | `482.22` | `482.22` | `578.66` | `530.44` | `385.78` | `434.0` |
| `2022-09-26` | `SH688301` | `0` | `0.2` | `482.04` | `482.04` | `578.45` | `530.24` | `385.63` | `433.84` |
