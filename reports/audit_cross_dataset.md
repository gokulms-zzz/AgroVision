# Cross-dataset feature comparison and merge decisions

Generated: **2026-12-13T05:27:13+00:00**

## Distribution comparison

| Feature | Source | Source column | n | Min | p05 | Median | Mean | p95 | Max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| N | K | N | 2,200 | 0 | 4.000 | 37.000 | 50.552 | 116.000 | 140 |
| N | B | N | 57,000 | 20.000 | 32.000 | 80.500 | 81.284 | 142.500 | 199.900 |
| N | C | Nitrogen_kg_ha | 15,000 | 80.000 | 124.595 | 240.900 | 240.538 | 354.905 | 450.000 |
| P | K | P | 2,200 | 5 | 10.000 | 51.000 | 53.363 | 133.000 | 145 |
| P | B | P | 57,000 | 20.000 | 22.700 | 47.700 | 48.198 | 78.800 | 100.000 |
| P | C | Phosphorus_kg_ha | 15,000 | 5.000 | 9.200 | 21.900 | 22.062 | 35.100 | 55.000 |
| K | K | K | 2,200 | 5 | 15.000 | 32.000 | 48.149 | 199.000 | 205 |
| K | B | K | 57,000 | 20.000 | 22.700 | 50.500 | 56.605 | 109.500 | 149.900 |
| K | C | Potassium_kg_ha | 15,000 | 70.000 | 95.600 | 211.050 | 211.270 | 325.800 | 473.600 |
| ph | K | ph | 2,200 | 3.505 | 5.435 | 6.425 | 6.469 | 7.748 | 9.935 |
| ph | B | SOIL_PH | 57,000 | 5.000 | 5.700 | 6.600 | 6.624 | 7.800 | 9.000 |
| ph | C | Soil_pH | 15,000 | 5.000 | 5.990 | 7.000 | 6.991 | 7.970 | 8.800 |
| temperature | K | temperature | 2,200 | 8.826 | 17.915 | 25.599 | 25.616 | 34.057 | 43.675 |
| temperature | B | TEMP | 57,000 | 5.000 | 15.200 | 24.800 | 24.758 | 34.800 | 47.000 |
| temperature | C | Temperature_C | 15,000 | 10.000 | 12.600 | 27.000 | 26.032 | 36.400 | 39.000 |
| humidity | K | humidity | 2,200 | 14.258 | 19.375 | 80.473 | 71.482 | 94.369 | 99.982 |
| humidity | B | RELATIVE_HUMIDITY | 57,000 | 15.000 | 17.200 | 78.200 | 71.198 | 97.900 | 100.000 |
| humidity | C | Humidity_pct | 15,000 | 25.000 | 41.400 | 58.600 | 60.004 | 82.800 | 98.000 |
| rainfall | K | rainfall | 2,200 | 20.211 | 33.824 | 94.868 | 103.464 | 209.542 | 298.560 |
| rainfall | B | — | 0 | — | — | — | — | — | — |
| rainfall | C | Rainfall_mm | 15,000 | 2.500 | 18.000 | 102.750 | 156.078 | 474.005 | 1,021.200 |

## Unit and scale review

| Feature | Unit | Decision |
| --- | --- | --- |
| N, P, K | kg/ha | K and B treated as compatible soil-available nutrients. C is incompatible: its values are near-constant across crops/states and do not share the K/B generating basis. No conversion is applied. |
| pH | pH units | All three sources use the same scale. C is tightly clustered near 7.0, so it is a distribution shift, not a unit conversion. |
| temperature | °C | Same unit in K/B/C. C is warmer on average but needs no conversion. |
| humidity | % | Same unit. C's median humidity is much lower than K/B's (see the comparison table); this is a domain shift, not a unit conversion. |
| rainfall | mm per crop season | K and C share mm; C has a longer upper tail. B has no rainfall column. `WATERREQUIRED` is crop water demand, not rainfall, and is not mapped. |

**Core decision:** `core.parquet` contains K + B only. C rows are excluded because N/P/K cannot be made compatible without inventing a calibration. C is retained in `econ.parquet` and its row-level normalised form. B rows keep `rainfall = null` and are explicitly flagged; they are not silently filled.

### C nutrient evidence

| Statistic | N | P | K |
| --- | --- | --- | --- |
| Min of crop medians | 230.350 | 20.600 | 205.800 |
| Max of crop medians | 250.100 | 23.200 | 218.750 |
| Std of crop medians | 4.680 | 0.560 | 3.110 |

C's N/P/K medians vary by only a few kg/ha across crops, while K/B vary by tens to hundreds of kg/ha by crop. This is a semantic difference (background synthetic regime vs crop-varying soil nutrients), not a linear unit conversion.

## Canonical crop overlap

| Source | Canonical crops | Overlap with K | Overlap with B | Overlap with C |
| --- | --- | --- | --- | --- |
| K | 22 | 22 | 10 | 10 |
| B | 56 | 10 | 56 | 16 |
| C | 27 | 10 | 16 | 27 |
| D | 69 | 17 | 35 | 22 |

D is counted from `dominant_crop` plus every token in `top3_crops` and `crops_share_ge_10pct`.

## Economics coverage gaps

| Source | Canonical crops | Absent from K+B core | Absent names |
| --- | --- | --- | --- |
| C | 27 | 7 | arecanut, black pepper, cumin, mustard, potato, rubber, tea |
| D | 69 | 26 | arecanut, barley, black pepper, cardamom, cashew, coriander, garlic, ginger, grass pea, jackfruit, jute and mesta, lemon, linseed, mesta, mustard, niger seed, other spices, pineapple, pome fruits, potato, safflower, small millets, sunn hemp, tobacco, turmeric, turnip |

`econ.parquet` is built from C, so it can contain relative economics for crops that are absent from the K+B suitability core. Those rows are retained and explicitly discoverable, but the current suitability model cannot recommend a crop it never saw. This is a coverage gap, not a merge: no C row is copied into core and no crop name is renamed to force an overlap.

## Crop aliases needing review

| Source | Source name | Canonical | Note |
| --- | --- | --- | --- |
| B | kudiraivali | barnyard millet | Tamil millet name; mapped to barnyard millet. Confirm. |
| B | panivaragu | proso millet | Tamil millet name; mapped to proso millet. Confirm. |
| B | samai | little millet | Tamil millet name; mapped to little millet. Confirm. |
| B | small onion | shallot | Mapped to shallot; confirm the intended market class. |
| B | thinai | foxtail millet | Tamil millet name; mapped to foxtail millet. Confirm. |
| B | varagu | kodo millet | Tamil millet name; mapped to kodo millet. Confirm. |
| B | vegetable cowpea | cowpea | Mapped to cowpea; separate vegetable-use class may be preferred. |
| C | Arecanut | arecanut | C reports tonnes/ha; arecanut is often reported as nuts/ha. Verify unit. |
| D | Cond-spcs other | other spices | Residual spice group; mapped to an aggregate category. |
| D | Cotton(lint) | cotton | Lint cotton; mapped to cotton. Kapas is also cotton. |
| D | Jute & mesta | jute and mesta | Aggregate of two fibre crops; mapped to a separate aggregate. |
| D | Kapas | cotton | Seed cotton; mapped to cotton. |
| D | Pome Fruit | pome fruits | Aggregate fruit group; mapped to an aggregate category. |
| D | Rajmash Kholar | kidney beans | Local name; mapped to kidney beans. Confirm. |
| D | Rapeseed &Mustard | mustard | Rapeseed-mustard group; mapped to mustard. |
| D | Sannhamp | sunn hemp | Name uncertain; mapped to sunn hemp. Confirm. |
| D | Small millets | small millets | Aggregate category, not one species. Needs a grouping policy. |

## Leakage columns removed from D context

`dominant_crop`, `dominant_share`, `dominant_yield`, `top3_crops`, `crops_share_ge_10pct`, `n_crops`, `total_area_ha`

These columns describe crop dominance, yield, area or crop mix and must not be used as features. They are dropped from `context.parquet` and `district_profile.parquet`.
