# AgroVision Phase 6 — Fusion, Explanations and Fertilizer Advice

Generated: 2026-12-14T16:33:21+00:00

## Protocol and honesty note

Tuning used D's **temporal validation slice 2009–2010**. The context prior for that slice was trained only through 2008. The final ablation uses D's **temporal test slice 2011–2015** with a context prior trained only through 2010. No random row split was used. The Phase 4 core model is fixed and was trained on B/K, not D; the Stage 3 economics table is fixed and built from C. Grid constraints were `w_core >= 0.40`, `w_context >= 0.10` and `w_econ >= 0.10`.

Temporal validation rows: 3822 non-Other rows (20 Other rows excluded). Context validation fit: 23888 rows through 2008. Test context fit: 27730 rows through 2010. Grid size: 210 weight/lambda combinations.

## Selected fusion weights

| w_core | w_context | w_econ | lambda_risk | validation top-1 | validation top-3 | validation MRR |
| --- | --- | --- | --- | --- | --- | --- |
| 0.400 | 0.500 | 0.100 | 0.500 | 0.6863 | 0.8592 | 0.7795 |

The objective was top-3 hit rate with `w_core >= 0.4`. The grid also required every stage to contribute at least 0.10, so the recommender is a genuine three-stage fusion rather than a context-only ranker. Ties were broken by top-1, MRR, then a larger economics weight. The selected weights are stored in `configs/fusion.yaml`.

### Top validation candidates

| rank | w_core | w_context | w_econ | lambda | top-1 | top-3 | MRR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.400 | 0.500 | 0.100 | 0.500 | 0.6863 | 0.8592 | 0.7795 |
| 2 | 0.400 | 0.500 | 0.100 | 0.750 | 0.6871 | 0.8579 | 0.7797 |
| 3 | 0.400 | 0.500 | 0.100 | 1.000 | 0.6886 | 0.8577 | 0.7803 |
| 4 | 0.400 | 0.500 | 0.100 | 0.250 | 0.6842 | 0.8566 | 0.7781 |
| 5 | 0.400 | 0.500 | 0.100 | 0.000 | 0.6818 | 0.8496 | 0.7753 |
| 6 | 0.450 | 0.450 | 0.100 | 1.000 | 0.6321 | 0.8488 | 0.7492 |
| 7 | 0.450 | 0.450 | 0.100 | 0.750 | 0.6308 | 0.8488 | 0.7488 |
| 8 | 0.450 | 0.450 | 0.100 | 0.500 | 0.6285 | 0.8475 | 0.7474 |
| 9 | 0.400 | 0.450 | 0.150 | 1.000 | 0.6690 | 0.8467 | 0.7669 |
| 10 | 0.400 | 0.450 | 0.150 | 0.750 | 0.6669 | 0.8467 | 0.7662 |

## Ablation on D temporal test (2011–2015)

| configuration | w_core | w_context | w_econ | top-1 | top-3 | MRR | true crop filtered | rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| core_only | 1.000 | 0.000 | 0.000 | 0.2217 | 0.3643 | 0.3443 | 5 | 7104 |
| context_only | 0.000 | 1.000 | 0.000 | 0.7600 | 0.9177 | 0.8410 | 5 | 7104 |
| core_plus_context | 0.444 | 0.556 | 0.000 | 0.6871 | 0.8671 | 0.7853 | 5 | 7104 |
| core_plus_context_plus_econ | 0.400 | 0.500 | 0.100 | 0.6851 | 0.8651 | 0.7838 | 5 | 7104 |

`true crop filtered` counts rows where the season-compatibility filter removed the recorded crop. Those rows count as misses in the hit rates, which is the conservative choice. `core_only` is the fixed Phase 4 model on the candidate union; D-only crops have no core class and receive the neutral value. `context_only` is the temporal Phase 5 prior. `core_plus_context` renormalises the selected core/context weights with economics set to zero.

## Behaviour with partial inputs

| scenario | supplied fields | assumed fields | resolved season | top-3 (score, confidence) |
| --- | --- | --- | --- | --- |
| Location + season only | state+district+season | 9 | Rabi | wheat (0.697, High); peas (0.179, Low); radish (0.123, Low) |
| NPK + pH only | N+P+K+ph | 6 | Kharif | rice (0.794, Medium); maize (0.091, Low); pigeonpea (0.081, Low) |
| Climate only | temperature+humidity+rainfall | 7 | Kharif | rice (0.690, Medium); jute (0.130, Medium); sorghum (0.098, Low) |
| Location + soil only | state+district+season+soil_type | 8 | Kharif | jute (0.395, Medium); rice (0.264, Medium); castor (0.236, Medium) |
| Full explicit input | state+district+season+N+P+K+ph+temperature+humidity+rainfall+soil_type+water_source | 0 | Kharif | rice (0.675, High); pigeonpea (0.210, Low); jute (0.135, High) |

The full assumed-input list for the location+season-only case is shown in the detailed example below. Every filled value is listed with its source; N/P/K are pooled priors, not a district soil test.

## Ten hand-written sanity cases

| case | expected | top-1 | top-3 (score, confidence) | top-3 pass |
| --- | --- | --- | --- | --- |
| Warm, humid, clay — rice belt | rice, sugarcane | rice | rice (0.675, High); pigeonpea (0.210, Low); jute (0.135, High) | yes |
| Cool, dry Rabi — wheat/gram/mustard | wheat, chickpea, mustard | wheat | wheat (0.643, High); peas (0.179, Low); mustard (0.160, Medium) | yes |
| Semi-arid Kharif — pearl millet | pearl millet, sorghum, guar | pearl millet | pearl millet (0.673, High); maize (0.149, Medium); groundnut (0.110, Low) | yes |
| Irrigated subtropical — sugarcane | sugarcane, rice | sugarcane | sugarcane (0.472, Medium); rice (0.314, Medium); finger millet (0.143, Low) | yes |
| Central India Rabi — chickpea | chickpea, wheat | chickpea | chickpea (0.438, High); wheat (0.308, Medium); rice (0.209, Medium) | yes |
| Saurashtra Kharif — groundnut | groundnut, cotton | groundnut | groundnut (0.753, High); pearl millet (0.102, Low); cotton (0.092, Low) | yes |
| Humid eastern India — jute/rice | jute, rice | jute | jute (0.430, High); pigeonpea (0.226, Low); rice (0.202, High) | yes |
| Perennial garden — banana | banana, sugarcane | banana | banana (0.408, Medium); sugarcane (0.237, Medium); sesame (0.155, Low) | yes |
| Coastal humid — coconut | coconut, rice | coconut | coconut (0.381, Low); sesame (0.218, Low); rice (0.178, Medium) | yes |
| Black-soil cotton belt | cotton, sorghum, soybean | cotton | cotton (0.486, Medium); rice (0.259, Medium); castor (0.235, Medium) | yes |

Top-3 pass rate: 10/10; top-1 pass rate: 10/10. These are hand-written qualitative checks, not a benchmark.

### Warm, humid, clay — rice belt

_High rainfall, warm temperature and clay soil in eastern India._

Expected: rice, sugarcane. Top-3: rice, pigeonpea, jute.

Assumed fields: none.

### Cool, dry Rabi — wheat/gram/mustard

_Low Rabi rainfall and cool temperature in the Punjab wheat belt._

Expected: wheat, chickpea, mustard. Top-3: wheat, peas, mustard.

Assumed fields: none.

### Semi-arid Kharif — pearl millet

_Hot, dry Kharif conditions in western Rajasthan._

Expected: pearl millet, sorghum, guar. Top-3: pearl millet, maize, groundnut.

Assumed fields: none.

### Irrigated subtropical — sugarcane

_High nutrient demand and warm, humid conditions in western UP._

Expected: sugarcane, rice. Top-3: sugarcane, rice, finger millet.

Assumed fields: none.

### Central India Rabi — chickpea

_Cool, moderate Rabi with low nitrogen demand in Madhya Pradesh._

Expected: chickpea, wheat. Top-3: chickpea, wheat, rice.

Assumed fields: none.

### Saurashtra Kharif — groundnut

_Sandy loam, warm Kharif in Gujarat._

Expected: groundnut, cotton. Top-3: groundnut, pearl millet, cotton.

Assumed fields: none.

### Humid eastern India — jute/rice

_Warm, humid Kharif with moderate nutrients in West Bengal._

Expected: jute, rice. Top-3: jute, pigeonpea, rice.

Assumed fields: none.

### Perennial garden — banana

_Warm, humid year-round conditions in Tamil Nadu._

Expected: banana, sugarcane. Top-3: banana, sugarcane, sesame.

Assumed fields: none.

### Coastal humid — coconut

_High humidity and sandy soil in Kerala._

Expected: coconut, rice. Top-3: coconut, sesame, rice.

Assumed fields: none.

### Black-soil cotton belt

_Black soil and warm Kharif in Vidarbha, Maharashtra._

Expected: cotton, sorghum, soybean. Top-3: cotton, rice, castor.

Assumed fields: none.

### Detailed example: wheat

Resolved location: `PUNJAB` / `Ludhiana` / `Rabi` (profile level `district_season_profile`).

Top-3: wheat, peas, radish.

**Assumed inputs**

| field | value | source |
| --- | --- | --- |
| N | 79.9 | district_season_profile |
| P | 47.7 | district_season_profile |
| K | 49.9 | district_season_profile |
| ph | 7.7975 | district_season_profile |
| temperature | 17.268 | district_season_profile |
| humidity | 40.357 | district_season_profile |
| rainfall | 63.225 | district_season_profile |
| soil_type | Loamy soil | district_profile_texture |
| water_source | irrigated | district_profile_rainfall_rule |

**Rule-based parameter fit (top crop)**

| field | value | P10-P90 | status | message |
| --- | --- | --- | --- | --- |
| Nitrogen (N) | 79.9 | 84.2 kg/ha–116.3 kg/ha | out-of-range | Nitrogen (N) is outside this crop's typical P10-P90 range (84.2 kg/ha–116.3 kg/ha). |
| Phosphorus (P) | 47.7 | 41.9 kg/ha–58 kg/ha | in-range | Phosphorus (P) is within this crop's typical P10-P90 range (41.9 kg/ha–58 kg/ha). |
| Potassium (K) | 49.9 | 41.9 kg/ha–58.2 kg/ha | in-range | Potassium (K) is within this crop's typical P10-P90 range (41.9 kg/ha–58.2 kg/ha). |
| pH | 7.7975 | 6.10–6.90 | out-of-range | pH is outside this crop's typical P10-P90 range (6.10–6.90). |
| Temperature | 17.268 | 21.3 °C–23.7 °C | out-of-range | Temperature is outside this crop's typical P10-P90 range (21.3 °C–23.7 °C). |
| Humidity | 40.357 | 51.2 %–59 % | out-of-range | Humidity is outside this crop's typical P10-P90 range (51.2 %–59 %). |
| Rainfall | 63.225 | 8.45 mm–138.32 mm | in-range | Rainfall is within this crop's typical P10-P90 range (8.45 mm–138.32 mm). |

**Core-model SHAP top-3**

| feature | impact | direction |
| --- | --- | --- |
| humidity | 0.111341 | supports |
| season: Rabi | 0.078411 | supports |
| soil type: well-drained soil | -0.049846 | argues_against |

**Fertilizer and amendment guidance**

- Nitrogen (N) is low for this crop (typical range 84.2 kg/ha–116.3 kg/ha); consider adding a nitrogen source.
- Phosphorus (P) is within this crop's typical range (41.9 kg/ha–58 kg/ha).
- Potassium (K) is within this crop's typical range (41.9 kg/ha–58.2 kg/ha).
- pH is high for this crop (typical range 6.10–6.90); consider soil amendments such as gypsum or organic matter, based on a soil test.
- Indicative only. Confirm with a local soil testing lab / agriculture officer before applying fertilizer or amendments.


## Output and safety policy

- Economics is relative only: percentiles and `High`/`Medium`/`Low` bands, never rupees.
- Fertilizer advice is general and rule-based; no product doses are generated.
- Every fertilizer response ends with: "Confirm with a local soil testing lab / agriculture officer".
- SHAP explanations are for the core tree model only; crops absent from that model are marked `limited_data`.

## Limitations

- The protocol fixes `w_core >= 0.4` so the Phase 4 stage is always represented. Because the core model was trained on B/K, whose rainfall scale and crop mix differ from D's district panel, the validation optimizer places most weight on the temporal context prior; `core_only` is reported as an ablation, not as the final engine.
- D's rainfall is a seasonal total; the core model's training rainfall is a crop-season amount. The fusion layer does not hide this mismatch; it is visible in the ablation.
- The Stage 3 table covers only Kharif/Rabi/Year-round/Perennial seasons and 16 C states. Other state/season combinations fall back to all-India or a neutral `no_data` percentile. Whole-Year fusion requests are explicitly matched to the crop's Year-round or Perennial row when one exists.
- The sanity cases are illustrative and were written after the model was trained; they do not substitute for field validation.
- No absolute currency value is stored or returned by the fusion layer.

## Artifacts

- `configs/fusion.yaml` — selected weights, lambda, tuning protocol and test ablation.
- `reports/system_eval.md` — this report.
- `reports/fusion_metrics.json` — machine-readable metrics, sanity and partial-input results.
- `src/fusion/recommend.py` — recommendation, explanation and fertilizer API.
- `scripts/evaluate_fusion.py` — tuning/evaluation entrypoint.
