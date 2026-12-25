# Crypto Phase 1 PIT & Survivorship Audit (`<= 2025-06-30`, Vault Locked)

- **Vault Guard:** `allow_vault=False` (`max(bar_open_ts) = 2025-06-30 16:00:00+00:00` `< 2025-07-01`).
- **Dev Rows (`2020-01..2025-06`):** `1,077,989` rows, `504` unique USDT perps.
- **Dev Universe (`2021-01..2025-06`, 60/80 hysteresis):** `354,071` rows, mean breadth `71.9` (min `60`, max `78`).
- **Survivorship Check:** `LUNAUSDT` present=`True` (terminal=1), `FTTUSDT` present=`True` (terminal=0), delist-truncated universe labels=`15`.
- **Variable Funding Bars (`funding_count > 1`):** `356,137` bars.
- **Coverage inside Dev Universe:** `premium_close = 99.61%`, `oi_usd (metrics) = 76.69%`.
- **QR Residualization (`H=3`):** `max_orth_err = 4.314e-11`, `max_dollar_err = 2.227e-12`.
- **Short-Squeeze Guard Triggered:** `0.35%` of universe bar-symbols.
- **Elapsed:** `6470.7s`.
