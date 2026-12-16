# Dataset K audit — `Crop_recommendation.csv`

Generated: **2026-12-13T05:27:11+00:00**

## Shape and footprint

- Rows: **2,200**
- Columns: **8**
- In-memory size: **0.15 MB**
- Crop column audited: `label`

## Quality notes

- Small, balanced, fully populated Kaggle baseline.
- No rainfall/soil source metadata; values are synthetic.

## Duplicates and keys

- Duplicate full rows: **0**

## Missing values

No missing values in any column.

## Column inventory

| Column | dtype | Non-null | Missing | Missing % | Unique |
| --- | --- | --- | --- | --- | --- |
| N | int64 | 2,200 | 0 | 0.000 | 137 |
| P | int64 | 2,200 | 0 | 0.000 | 117 |
| K | int64 | 2,200 | 0 | 0.000 | 73 |
| temperature | float64 | 2,200 | 0 | 0.000 | 2,200 |
| humidity | float64 | 2,200 | 0 | 0.000 | 2,200 |
| ph | float64 | 2,200 | 0 | 0.000 | 2,200 |
| rainfall | float64 | 2,200 | 0 | 0.000 | 2,200 |
| label | str | 2,200 | 0 | 0.000 | 22 |

## Numeric summary and IQR outliers

| Column | n | Min | p05 | Median | Mean | p95 | Max | Std | IQR outliers | Outlier % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| N | 2,200 | 0.000 | 4.000 | 37.000 | 50.552 | 116.000 | 140.000 | 36.917 | 0 | 0.000 |
| P | 2,200 | 5.000 | 10.000 | 51.000 | 53.363 | 133.000 | 145.000 | 32.986 | 138 | 6.270 |
| K | 2,200 | 5.000 | 15.000 | 32.000 | 48.149 | 199.000 | 205.000 | 50.648 | 200 | 9.090 |
| temperature | 2,200 | 8.826 | 17.915 | 25.599 | 25.616 | 34.057 | 43.675 | 5.064 | 86 | 3.910 |
| humidity | 2,200 | 14.258 | 19.375 | 80.473 | 71.482 | 94.369 | 99.982 | 22.264 | 30 | 1.360 |
| ph | 2,200 | 3.505 | 5.435 | 6.425 | 6.469 | 7.748 | 9.935 | 0.774 | 57 | 2.590 |
| rainfall | 2,200 | 20.211 | 33.824 | 94.868 | 103.464 | 209.542 | 298.560 | 54.958 | 100 | 4.550 |

Outliers are values outside `Q1 - 1.5×IQR` and `Q3 + 1.5×IQR`; they are reported, not automatically removed.

## Categorical values

| Column | dtype | Unique | Top values (count) |
| --- | --- | --- | --- |
| label | str | 22 | rice (100); maize (100); chickpea (100); kidneybeans (100); pigeonpeas (100); mothbeans (100) |

## Class counts and balance — `label`

- Classes: **22**
- Smallest / largest class: **100 / 100**
- Max/min ratio: **1.000**
- Dominant class share: **4.55%**
- Normalised entropy: **1.0000** (effective classes: 22.0)
- Missing labels: **0**

| Rank | Class | Rows | Share % | Cumulative % |
| --- | --- | --- | --- | --- |
| 1 | rice | 100 | 4.545 | 4.545 |
| 2 | maize | 100 | 4.545 | 9.091 |
| 3 | chickpea | 100 | 4.545 | 13.636 |
| 4 | kidneybeans | 100 | 4.545 | 18.182 |
| 5 | pigeonpeas | 100 | 4.545 | 22.727 |
| 6 | mothbeans | 100 | 4.545 | 27.273 |
| 7 | mungbean | 100 | 4.545 | 31.818 |
| 8 | blackgram | 100 | 4.545 | 36.364 |
| 9 | lentil | 100 | 4.545 | 40.909 |
| 10 | pomegranate | 100 | 4.545 | 45.455 |
| 11 | banana | 100 | 4.545 | 50.000 |
| 12 | mango | 100 | 4.545 | 54.545 |
| 13 | grapes | 100 | 4.545 | 59.091 |
| 14 | watermelon | 100 | 4.545 | 63.636 |
| 15 | muskmelon | 100 | 4.545 | 68.182 |
| 16 | apple | 100 | 4.545 | 72.727 |
| 17 | orange | 100 | 4.545 | 77.273 |
| 18 | papaya | 100 | 4.545 | 81.818 |
| 19 | coconut | 100 | 4.545 | 86.364 |
| 20 | cotton | 100 | 4.545 | 90.909 |
| 21 | jute | 100 | 4.545 | 95.455 |
| 22 | coffee | 100 | 4.545 | 100.000 |

## Dataset-specific findings

### Baseline role

K is the 2,200-row Kaggle baseline: 22 crops × 100 rows, no missing values and no duplicate rows. Its N/P/K values are crop-varying and share the kg/ha soil-available basis used by B.

### Range note

The K pH range extends below 4 and above 9, while humidity reaches nearly 100%. These are in-range for the synthetic baseline but are more extreme than the C agronomic panel.
