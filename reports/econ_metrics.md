# Phase 5 Stage 3 relative economics

Generated: 2026-12-14T14:17:24+00:00

## Table

- `models/econ_table.parquet`: 122 rows, 27 canonical crops, 16 states, 4 seasons.
- State+season rows: 95; all-India fallback rows: 27.
- Single-crop comparison groups: 10 (flagged; no within-group comparison).
- Small-sample rows: 0.
- Fallback order: state+season -> all-India crop+season -> neutral 0.5 flagged `no_data`.

| band | profit rows | risk rows |
| --- | ---: | ---: |
| Low | 27 | 27 |
| Medium | 28 | 28 |
| High | 67 | 67 |

Profit/risk percentiles are 0-100 relative ranks. Higher profit is better; higher risk is worse. The table contains no absolute rupee values.

## Optional yield model

- Status: **dropped_weak_signal** - out-of-fold R2 0.0450 does not clear the pre-registered 0.05 gate.
- Target: yield z-score within crop; GroupKFold by district, 5 folds.
- OOF MAE (z): 0.7865; R2: 0.0450; baseline crop-mean MAE (z): 0.8061.
- Raw yield MAE: 1.5408 t/ha (not a currency value).
- Gate: R2 >= 0.05. A dropped model is not saved.

## Output contract

- User-facing output is **Indicative profit: High/Medium/Low**; risk is Low/Medium/High.
- Absolute currency values are never exported: no rupee profit, revenue, cost or margin in the table, API or report.
- The neutral 0.5 percentile is a `no_data` placeholder, not an estimate.
- Percentiles are relative to the comparison group; they are not prices or bankable returns.

## Honesty note

Stage 3 is a relative-economics layer, not a farm budget. C is synthetic: median profit margins are about 99.6%, implied price units are ambiguous, and some profit identities are inconsistent. The table therefore stores only percentile ranks, sample counts and High/Medium/Low bands; it never stores or returns absolute rupee profit, revenue, cost or margin. Percentiles compare crops within the same state+season. Missing state rows fall back to all-India crop+season ranks, then to a neutral 0.5 percentile explicitly flagged no_data; the neutral value is a placeholder, not an estimate. A single-crop state+season group has no within-group comparison and is flagged. The optional yield regressor uses GroupKFold by district on yield z-scored within crop; it is reported with MAE and R2 and is dropped if its R2 does not clear the pre-registered gate. These outputs are not a recommendation to plant a crop and must not be presented as bankable returns or price forecasts.
