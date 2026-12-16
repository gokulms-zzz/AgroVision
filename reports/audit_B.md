# Dataset B audit — `Crop recommendation dataset.csv`

Generated: **2026-12-13T05:27:11+00:00**

## Shape and footprint

- Rows: **57,000**
- Columns: **23**
- In-memory size: **12.74 MB**
- Crop column audited: `CROPS`

## Quality notes

- Large, balanced crop recommendation table; no missing values.
- No state/district or year columns, so it cannot be geographically joined.
- No rainfall column; WATERREQUIRED is crop water demand, not rainfall.

## Duplicates and keys

- Duplicate full rows: **0**

## Missing values

No missing values in any column.

## Column inventory

| Column | dtype | Non-null | Missing | Missing % | Unique |
| --- | --- | --- | --- | --- | --- |
| CROPS | str | 57,000 | 0 | 0.000 | 57 |
| TYPE_OF_CROP | str | 57,000 | 0 | 0.000 | 10 |
| SOIL | str | 57,000 | 0 | 0.000 | 34 |
| SEASON | str | 57,000 | 0 | 0.000 | 3 |
| SOWN | str | 57,000 | 0 | 0.000 | 8 |
| HARVESTED | str | 57,000 | 0 | 0.000 | 7 |
| WATER_SOURCE | str | 57,000 | 0 | 0.000 | 2 |
| SOIL_PH | float64 | 57,000 | 0 | 0.000 | 41 |
| SOIL_PH_HIGH | float64 | 57,000 | 0 | 0.000 | 11 |
| CROPDURATION | float64 | 57,000 | 0 | 0.000 | 2,269 |
| CROPDURATION_MAX | int64 | 57,000 | 0 | 0.000 | 21 |
| TEMP | float64 | 57,000 | 0 | 0.000 | 418 |
| MAX_TEMP | int64 | 57,000 | 0 | 0.000 | 18 |
| WATERREQUIRED | float64 | 57,000 | 0 | 0.000 | 12,749 |
| WATERREQUIRED_MAX | int64 | 57,000 | 0 | 0.000 | 16 |
| RELATIVE_HUMIDITY | float64 | 57,000 | 0 | 0.000 | 552 |
| RELATIVE_HUMIDITY_MAX | int64 | 57,000 | 0 | 0.000 | 15 |
| N | float64 | 57,000 | 0 | 0.000 | 1,770 |
| N_MAX | int64 | 57,000 | 0 | 0.000 | 8 |
| P | float64 | 57,000 | 0 | 0.000 | 801 |
| P_MAX | int64 | 57,000 | 0 | 0.000 | 7 |
| K | float64 | 57,000 | 0 | 0.000 | 1,293 |
| K_MAX | int64 | 57,000 | 0 | 0.000 | 9 |

## Numeric summary and IQR outliers

| Column | n | Min | p05 | Median | Mean | p95 | Max | Std | IQR outliers | Outlier % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SOIL_PH | 57,000 | 5.000 | 5.700 | 6.600 | 6.624 | 7.800 | 9.000 | 0.650 | 1,237 | 2.170 |
| SOIL_PH_HIGH | 57,000 | 6.000 | 6.500 | 7.000 | 7.246 | 8.500 | 9.000 | 0.609 | 1,000 | 1.750 |
| CROPDURATION | 57,000 | 21.000 | 55.400 | 99.900 | 109.347 | 240.000 | 330.000 | 52.931 | 4,000 | 7.020 |
| CROPDURATION_MAX | 57,000 | 21.000 | 60.000 | 105.000 | 117.737 | 240.000 | 330.000 | 54.934 | 4,000 | 7.020 |
| TEMP | 57,000 | 5.000 | 15.200 | 24.800 | 24.758 | 34.800 | 47.000 | 5.863 | 1,838 | 3.220 |
| MAX_TEMP | 57,000 | 18.000 | 20.000 | 30.000 | 30.386 | 45.000 | 47.000 | 6.354 | 0 | 0.000 |
| WATERREQUIRED | 57,000 | 330.000 | 393.195 | 929.500 | 887.263 | 1,447.005 | 2,499.800 | 356.327 | 1,622 | 2.850 |
| WATERREQUIRED_MAX | 57,000 | 350.000 | 500.000 | 1,000.000 | 1,038.596 | 2,200.000 | 2,500.000 | 438.104 | 3,000 | 5.260 |
| RELATIVE_HUMIDITY | 57,000 | 15.000 | 17.200 | 78.200 | 71.198 | 97.900 | 100.000 | 23.159 | 7,000 | 12.280 |
| RELATIVE_HUMIDITY_MAX | 57,000 | 18.000 | 20.000 | 85.000 | 76.421 | 100.000 | 100.000 | 23.861 | 7,000 | 12.280 |
| N | 57,000 | 20.000 | 32.000 | 80.500 | 81.284 | 142.500 | 199.900 | 33.786 | 832 | 1.460 |
| N_MAX | 57,000 | 40.000 | 40.000 | 100.000 | 98.947 | 150.000 | 200.000 | 37.543 | 1,000 | 1.750 |
| P | 57,000 | 20.000 | 22.700 | 47.700 | 48.198 | 78.800 | 100.000 | 17.161 | 719 | 1.260 |
| P_MAX | 57,000 | 30.000 | 30.000 | 60.000 | 60.526 | 100.000 | 100.000 | 19.414 | 0 | 0.000 |
| K | 57,000 | 20.000 | 22.700 | 50.500 | 56.605 | 109.500 | 149.900 | 27.438 | 437 | 0.770 |
| K_MAX | 57,000 | 30.000 | 30.000 | 60.000 | 69.123 | 120.000 | 150.000 | 30.681 | 0 | 0.000 |

Outliers are values outside `Q1 - 1.5×IQR` and `Q3 + 1.5×IQR`; they are reported, not automatically removed.

## Categorical values

| Column | dtype | Unique | Top values (count) |
| --- | --- | --- | --- |
| CROPS | str | 57 | rice (1,000); wheat (1,000); maize (1,000); sorghum (1,000); Pearl millet (1,000); ragi (1,000) |
| TYPE_OF_CROP | str | 10 | vegetables (22,000); millets (9,000); pulses (7,000); Root&tuber (6,000); oil seeds (4,000); cereals (2,000) |
| SOIL | str | 34 | sandy Loamy soil (15,332); Loamy soil (10,283); well-drained soil (3,836); Laterite soil (3,500); Sandy soil (2,033); well-drained loamy soil (2,000) |
| SEASON | str | 3 | Zaid (23,000); kharif (19,000); rabi (15,000) |
| SOWN | str | 8 | Jun (14,100); Jul (14,100); Oct (5,010); Nov (4,995); Dec (4,995); Mar (4,600) |
| HARVESTED | str | 7 | Apr (9,610); May (9,595); Jun (9,595); Sep (9,500); Oct (9,500); Mar (4,600) |
| WATER_SOURCE | str | 2 | irrigated (31,500); rainfed (25,500) |

## Class counts and balance — `CROPS`

- Classes: **57**
- Smallest / largest class: **1,000 / 1,000**
- Max/min ratio: **1.000**
- Dominant class share: **1.75%**
- Normalised entropy: **1.0000** (effective classes: 57.0)
- Missing labels: **0**

| Rank | Class | Rows | Share % | Cumulative % |
| --- | --- | --- | --- | --- |
| 1 | rice | 1,000 | 1.754 | 1.754 |
| 2 | wheat | 1,000 | 1.754 | 3.509 |
| 3 | maize | 1,000 | 1.754 | 5.263 |
| 4 | sorghum | 1,000 | 1.754 | 7.018 |
| 5 | Pearl millet | 1,000 | 1.754 | 8.772 |
| 6 | ragi | 1,000 | 1.754 | 10.526 |
| 7 | panivaragu | 1,000 | 1.754 | 12.281 |
| 8 | samai | 1,000 | 1.754 | 14.035 |
| 9 | thinai | 1,000 | 1.754 | 15.789 |
| 10 | varagu | 1,000 | 1.754 | 17.544 |
| 11 | kudiraivali | 1,000 | 1.754 | 19.298 |
| 12 | blackgram | 1,000 | 1.754 | 21.053 |
| 13 | greengram | 1,000 | 1.754 | 22.807 |
| 14 | cowpea | 1,000 | 1.754 | 24.561 |
| 15 | bengalgram | 1,000 | 1.754 | 26.316 |
| 16 | horsegram | 1,000 | 1.754 | 28.070 |
| 17 | redgram | 1,000 | 1.754 | 29.825 |
| 18 | soyabean | 1,000 | 1.754 | 31.579 |
| 19 | groundnut | 1,000 | 1.754 | 33.333 |
| 20 | sunflower | 1,000 | 1.754 | 35.088 |
| 21 | gingely | 1,000 | 1.754 | 36.842 |
| 22 | castor | 1,000 | 1.754 | 38.596 |
| 23 | cotton | 1,000 | 1.754 | 40.351 |
| 24 | jute | 1,000 | 1.754 | 42.105 |
| 25 | sugarcane | 1,000 | 1.754 | 43.860 |
| 26 | sugarbeet | 1,000 | 1.754 | 45.614 |
| 27 | tomato | 1,000 | 1.754 | 47.368 |
| 28 | onion | 1,000 | 1.754 | 49.123 |
| 29 | chillies | 1,000 | 1.754 | 50.877 |
| 30 | Cabbage | 1,000 | 1.754 | 52.632 |
| 31 | bhendi | 1,000 | 1.754 | 54.386 |
| 32 | brinjal | 1,000 | 1.754 | 56.140 |
| 33 | capsicum | 1,000 | 1.754 | 57.895 |
| 34 | pumpkin | 1,000 | 1.754 | 59.649 |
| 35 | snake gourd | 1,000 | 1.754 | 61.404 |
| 36 | ribbed gourd | 1,000 | 1.754 | 63.158 |
| 37 | bottle gourd | 1,000 | 1.754 | 64.912 |
| 38 | bitter gourd | 1,000 | 1.754 | 66.667 |
| 39 | ash gourd | 1,000 | 1.754 | 68.421 |
| 40 | cucumber | 1,000 | 1.754 | 70.175 |
| 41 | watermelon | 1,000 | 1.754 | 71.930 |
| 42 | muskmelon | 1,000 | 1.754 | 73.684 |
| 43 | tinda | 1,000 | 1.754 | 75.439 |
| 44 | chowchow | 1,000 | 1.754 | 77.193 |
| 45 | cluster bean | 1,000 | 1.754 | 78.947 |
| 46 | vegetable cowpea | 1,000 | 1.754 | 80.702 |
| 47 | french bean | 1,000 | 1.754 | 82.456 |
| 48 | peas | 1,000 | 1.754 | 84.211 |
| 49 | annual moringa | 1,000 | 1.754 | 85.965 |
| 50 | carrot | 1,000 | 1.754 | 87.719 |
| 51 | beetroot | 1,000 | 1.754 | 89.474 |
| 52 | radish | 1,000 | 1.754 | 91.228 |
| 53 | sweet potato | 1,000 | 1.754 | 92.982 |
| 54 | tapoica | 1,000 | 1.754 | 94.737 |
| 55 | elephant foot yam | 1,000 | 1.754 | 96.491 |
| 56 | cauliflower | 1,000 | 1.754 | 98.246 |
| 57 | small onion | 1,000 | 1.754 | 100.000 |

## Dataset-specific findings

### Missing rainfall

B has **no rainfall column**. `WATERREQUIRED` is crop water demand (330–2,500 mm), not rainfall, so it is retained only as `water_requirement_mm` and is not mapped to the core `rainfall` feature. B's core rows therefore carry `rainfall = null` with `rainfall_available = False`.

### Soil labels

`SOIL` has **34** raw spellings for a much smaller set of soil concepts (for example `Loamy soil`, `loamy soil`, `sandy Loamy soil`, `Sandy soil`). The raw label is preserved as `soil_type`; no soil-class harmonisation is applied in this phase.

### Class balance

All 57 B crops have exactly 1,000 rows, so B is perfectly balanced before canonical aliasing. `SOIL_PH` and `SOIL_PH_HIGH` are range endpoints, not duplicates.
