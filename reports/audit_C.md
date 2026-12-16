# Dataset C audit — `indian_agriculture_realistic_dataset.csv`

Generated: **2026-12-13T05:27:11+00:00**

## Shape and footprint

- Rows: **15,000**
- Columns: **57**
- In-memory size: **8.74 MB**
- Crop column audited: `Crop`

## Quality notes

- 15,000 farm-year rows across 16 states and 81 districts.
- Crop counts are imbalanced (Rice 1,867 vs Ragi 116).
- Yield unit is mixed; economics are synthetic and economically implausible.
- N/P/K distributions do not match K/B and are excluded from core.

## Duplicates and keys

- Duplicate full rows: **0**
- Duplicate `Farm_ID`: **0**

## Missing values

| Column | Missing rows | Missing % |
| --- | --- | --- |
| Government_Support | 5,182 | 34.550 |
| Drought_Stress | 1,535 | 10.230 |

## Column inventory

| Column | dtype | Non-null | Missing | Missing % | Unique |
| --- | --- | --- | --- | --- | --- |
| Farm_ID | str | 15,000 | 0 | 0.000 | 15,000 |
| Year | int64 | 15,000 | 0 | 0.000 | 5 |
| Month | int64 | 15,000 | 0 | 0.000 | 12 |
| State | str | 15,000 | 0 | 0.000 | 16 |
| District | str | 15,000 | 0 | 0.000 | 81 |
| Agro_Climatic_Zone | str | 15,000 | 0 | 0.000 | 12 |
| Crop | str | 15,000 | 0 | 0.000 | 27 |
| Crop_Season | str | 15,000 | 0 | 0.000 | 4 |
| Farm_Size_ha | float64 | 15,000 | 0 | 0.000 | 857 |
| Soil_Type | str | 15,000 | 0 | 0.000 | 8 |
| Soil_pH | float64 | 15,000 | 0 | 0.000 | 364 |
| Organic_Carbon_pct | float64 | 15,000 | 0 | 0.000 | 114 |
| Nitrogen_kg_ha | float64 | 15,000 | 0 | 0.000 | 3,026 |
| Phosphorus_kg_ha | float64 | 15,000 | 0 | 0.000 | 419 |
| Potassium_kg_ha | float64 | 15,000 | 0 | 0.000 | 2,923 |
| Rainfall_mm | float64 | 15,000 | 0 | 0.000 | 4,386 |
| Temperature_C | float64 | 15,000 | 0 | 0.000 | 291 |
| Humidity_pct | float64 | 15,000 | 0 | 0.000 | 684 |
| Irrigation_Type | str | 15,000 | 0 | 0.000 | 5 |
| Irrigation_Applied_mm | float64 | 15,000 | 0 | 0.000 | 6,621 |
| Water_Requirement_mm | float64 | 15,000 | 0 | 0.000 | 7,910 |
| Drought_Stress | str | 13,465 | 1,535 | 10.230 | 3 |
| Fertilizer_Applied_kg_ha | float64 | 15,000 | 0 | 0.000 | 2,423 |
| Seed_Rate_kg_ha | float64 | 15,000 | 0 | 0.000 | 1,501 |
| Pest_Pressure | float64 | 15,000 | 0 | 0.000 | 363 |
| Pest_Status | str | 15,000 | 0 | 0.000 | 3 |
| Disease_Risk | float64 | 15,000 | 0 | 0.000 | 161 |
| Disease_Status | str | 15,000 | 0 | 0.000 | 2 |
| Crop_Health_Score | float64 | 15,000 | 0 | 0.000 | 334 |
| Crop_Health | str | 15,000 | 0 | 0.000 | 3 |
| Yield_tonnes_ha | float64 | 15,000 | 0 | 0.000 | 2,889 |
| Yield_Unit | str | 15,000 | 0 | 0.000 | 3 |
| Market_Price_Rs_per_unit | float64 | 15,000 | 0 | 0.000 | 14,793 |
| Labor_Cost_Rs | float64 | 15,000 | 0 | 0.000 | 14,981 |
| Fertilizer_Cost_Rs | float64 | 15,000 | 0 | 0.000 | 14,901 |
| Irrigation_Cost_Rs | float64 | 15,000 | 0 | 0.000 | 14,709 |
| Seed_Cost_Rs | float64 | 15,000 | 0 | 0.000 | 14,942 |
| Machinery_Cost_Rs | float64 | 15,000 | 0 | 0.000 | 14,960 |
| Pesticide_Cost_Rs | float64 | 15,000 | 0 | 0.000 | 14,941 |
| Total_Cost_Rs | float64 | 15,000 | 0 | 0.000 | 14,695 |
| Revenue_Rs | float64 | 15,000 | 0 | 0.000 | 14,702 |
| Profit_Rs | float64 | 15,000 | 0 | 0.000 | 14,702 |
| Mechanization_Level | str | 15,000 | 0 | 0.000 | 3 |
| Farming_Practice | str | 15,000 | 0 | 0.000 | 4 |
| Crop_Rotation_Next | str | 15,000 | 0 | 0.000 | 12 |
| Market_Distance_km | float64 | 15,000 | 0 | 0.000 | 717 |
| Market_Access | str | 15,000 | 0 | 0.000 | 4 |
| Farmer_Age | int64 | 15,000 | 0 | 0.000 | 58 |
| Farming_Experience_Years | int64 | 15,000 | 0 | 0.000 | 54 |
| Education_Level | str | 15,000 | 0 | 0.000 | 5 |
| Farm_Ownership | str | 15,000 | 0 | 0.000 | 3 |
| Government_Support | str | 9,818 | 5,182 | 34.550 | 4 |
| Profit_Margin_pct | float64 | 15,000 | 0 | 0.000 | 356 |
| Water_Use_Efficiency | float64 | 15,000 | 0 | 0.000 | 14,053 |
| Fertilizer_Productivity | float64 | 15,000 | 0 | 0.000 | 2,544 |
| Risk_Score | float64 | 15,000 | 0 | 0.000 | 3,427 |
| Risk_Level | str | 15,000 | 0 | 0.000 | 3 |

## Numeric summary and IQR outliers

| Column | n | Min | p05 | Median | Mean | p95 | Max | Std | IQR outliers | Outlier % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Year | 15,000 | 2,021.000 | 2,021.000 | 2,023.000 | 2,022.990 | 2,025.000 | 2,025.000 | 1.412 | 0 | 0.000 |
| Month | 15,000 | 1.000 | 1.000 | 7.000 | 6.505 | 12.000 | 12.000 | 3.443 | 0 | 0.000 |
| Farm_Size_ha | 15,000 | 0.400 | 0.630 | 1.820 | 2.266 | 5.380 | 25.000 | 1.658 | 762 | 5.080 |
| Soil_pH | 15,000 | 5.000 | 5.990 | 7.000 | 6.991 | 7.970 | 8.800 | 0.599 | 101 | 0.670 |
| Organic_Carbon_pct | 15,000 | 0.200 | 0.320 | 0.650 | 0.650 | 0.980 | 1.380 | 0.198 | 46 | 0.310 |
| Nitrogen_kg_ha | 15,000 | 80.000 | 124.595 | 240.900 | 240.538 | 354.905 | 450.000 | 69.151 | 28 | 0.190 |
| Phosphorus_kg_ha | 15,000 | 5.000 | 9.200 | 21.900 | 22.062 | 35.100 | 55.000 | 7.850 | 52 | 0.350 |
| Potassium_kg_ha | 15,000 | 70.000 | 95.600 | 211.050 | 211.270 | 325.800 | 473.600 | 68.550 | 55 | 0.370 |
| Rainfall_mm | 15,000 | 2.500 | 18.000 | 102.750 | 156.078 | 474.005 | 1,021.200 | 153.277 | 799 | 5.330 |
| Temperature_C | 15,000 | 10.000 | 12.600 | 27.000 | 26.032 | 36.400 | 39.000 | 6.781 | 14 | 0.090 |
| Humidity_pct | 15,000 | 25.000 | 41.400 | 58.600 | 60.004 | 82.800 | 98.000 | 12.512 | 91 | 0.610 |
| Irrigation_Applied_mm | 15,000 | 0.100 | 58.800 | 278.200 | 345.196 | 865.600 | 1,848.800 | 254.552 | 778 | 5.190 |
| Water_Requirement_mm | 15,000 | 250.000 | 302.500 | 642.300 | 737.928 | 1,439.915 | 2,199.800 | 382.096 | 718 | 4.790 |
| Fertilizer_Applied_kg_ha | 15,000 | 15.400 | 41.800 | 100.300 | 109.870 | 219.205 | 393.400 | 55.607 | 570 | 3.800 |
| Seed_Rate_kg_ha | 15,000 | 30.000 | 37.400 | 105.100 | 104.765 | 172.300 | 180.000 | 43.166 | 0 | 0.000 |
| Pest_Pressure | 15,000 | 0.010 | 0.054 | 0.146 | 0.151 | 0.265 | 0.422 | 0.064 | 106 | 0.710 |
| Disease_Risk | 15,000 | 0.010 | 0.010 | 0.030 | 0.038 | 0.097 | 0.180 | 0.030 | 173 | 1.150 |
| Crop_Health_Score | 15,000 | 61.200 | 72.395 | 84.400 | 84.436 | 98.000 | 98.000 | 7.857 | 0 | 0.000 |
| Yield_tonnes_ha | 15,000 | 0.190 | 0.670 | 2.080 | 120.560 | 64.123 | 15,025.310 | 867.574 | 2,713 | 18.090 |
| Market_Price_Rs_per_unit | 15,000 | 17.630 | 353.016 | 3,071.265 | 5,653.673 | 22,883.342 | 69,774.140 | 7,462.707 | 938 | 6.250 |
| Labor_Cost_Rs | 15,000 | 3,204.020 | 8,169.473 | 26,358.370 | 34,003.190 | 84,585.489 | 431,011.810 | 27,393.211 | 800 | 5.330 |
| Fertilizer_Cost_Rs | 15,000 | 208.990 | 1,109.687 | 4,413.590 | 6,195.236 | 17,273.521 | 80,754.310 | 5,964.822 | 965 | 6.430 |
| Irrigation_Cost_Rs | 15,000 | 0.330 | 189.980 | 1,355.815 | 2,217.919 | 6,993.816 | 56,877.580 | 2,859.334 | 1,093 | 7.290 |
| Seed_Cost_Rs | 15,000 | 300.900 | 1,476.387 | 6,415.675 | 8,884.644 | 24,666.535 | 120,464.250 | 8,480.777 | 905 | 6.030 |
| Machinery_Cost_Rs | 15,000 | 1,624.660 | 4,125.327 | 13,206.130 | 17,031.809 | 42,455.328 | 196,386.250 | 13,650.122 | 798 | 5.320 |
| Pesticide_Cost_Rs | 15,000 | 807.000 | 2,543.191 | 9,509.600 | 12,440.526 | 32,224.991 | 193,526.320 | 10,705.249 | 805 | 5.370 |
| Total_Cost_Rs | 15,000 | 14,266.106 | 21,188.403 | 64,190.100 | 79,933.181 | 194,844.094 | 308,204.316 | 56,121.044 | 771 | 5.140 |
| Revenue_Rs | 15,000 | 1,182,005.682 | 3,778,470.797 | 17,235,390.830 | 37,683,919.988 | 121,180,927.947 | 573,855,207.696 | 75,735,854.966 | 1,478 | 9.850 |
| Profit_Rs | 15,000 | 1,046,515.279 | 3,757,743.665 | 17,155,629.275 | 37,603,393.716 | 120,940,080.272 | 573,798,424.958 | 75,723,781.797 | 1,480 | 9.870 |
| Market_Distance_km | 15,000 | 2.000 | 2.000 | 28.000 | 28.260 | 54.105 | 82.900 | 15.179 | 59 | 0.390 |
| Farmer_Age | 15,000 | 21.000 | 27.000 | 46.000 | 45.702 | 64.000 | 78.000 | 11.025 | 60 | 0.400 |
| Farming_Experience_Years | 15,000 | 2.000 | 3.000 | 25.000 | 25.344 | 48.000 | 55.000 | 13.046 | 0 | 0.000 |
| Profit_Margin_pct | 15,000 | 42.610 | 99.000 | 99.600 | 99.363 | 99.920 | 100.000 | 2.127 | 568 | 3.790 |
| Water_Use_Efficiency | 15,000 | 0.206 | 1.718 | 4.961 | 231.516 | 138.488 | 90,552.137 | 1,840.156 | 2,837 | 18.910 |
| Fertilizer_Productivity | 15,000 | 0.002 | 0.009 | 0.023 | 0.878 | 0.282 | 112.924 | 6.616 | 2,690 | 17.930 |
| Risk_Score | 15,000 | 0.650 | 6.700 | 25.460 | 24.862 | 38.340 | 45.900 | 9.705 | 0 | 0.000 |

Outliers are values outside `Q1 - 1.5×IQR` and `Q3 + 1.5×IQR`; they are reported, not automatically removed.

## Categorical values

| Column | dtype | Unique | Top values (count) |
| --- | --- | --- | --- |
| Farm_ID | str | 15,000 | FARM_000217 (1); FARM_009445 (1); FARM_002514 (1); FARM_006555 (1); FARM_010408 (1); FARM_011557 (1) |
| State | str | 16 | Assam (969); Rajasthan (969); Punjab (966); Haryana (962); Gujarat (955); Uttar Pradesh (955) |
| District | str | 81 | Sirsa (221); Nadia (218); Sonitpur (215); Sri Ganganagar (212); Nagpur (211); Moga (210) |
| Agro_Climatic_Zone | str | 12 | East (2,791); North-West (1,928); South (1,776); North-East (969); West-North (969); West (955) |
| Crop | str | 27 | Rice (1,867); Wheat (1,575); Maize (1,543); Cotton (1,476); Mustard (1,061); Sugarcane (1,003) |
| Crop_Season | str | 4 | Kharif (8,224); Rabi (4,448); Year-round (1,340); Perennial (988) |
| Soil_Type | str | 8 | Alluvial (4,228); Red (2,416); Loamy (2,214); Black (2,043); Laterite (1,440); Clay Loam (1,336) |
| Irrigation_Type | str | 5 | Canal (3,463); Tube Well (3,245); Rainfed (3,064); Sprinkler (2,686); Drip (2,542) |
| Drought_Stress | str | 3 | Moderate (5,192); Severe (4,497); Mild (3,776); — (1,535) |
| Pest_Status | str | 3 | Low (7,841); Medium (6,895); High (264) |
| Disease_Status | str | 2 | Low (14,762); Medium (238) |
| Crop_Health | str | 3 | Excellent (10,088); Good (4,899); Fair (13) |
| Yield_Unit | str | 3 | tonnes/ha (14,488); kg/ha (350); nuts/ha (162) |
| Mechanization_Level | str | 3 | Medium (7,539); Low (3,803); High (3,658) |
| Farming_Practice | str | 4 | Conventional (8,780); Integrated Nutrient Management (2,928); Conservation Agriculture (1,823); Organic (1,469) |
| Crop_Rotation_Next | str | 12 | Wheat (2,868); Mustard (2,161); Cereal (1,344); Legume (1,259); Oilseed (1,249); Gram (1,232) |
| Market_Access | str | 4 | Moderate (7,340); Good (4,476); Excellent (1,942); Poor (1,242) |
| Education_Level | str | 5 | Primary (3,094); Higher Secondary (3,013); Postgraduate (2,997); Graduate (2,959); Secondary (2,937) |
| Farm_Ownership | str | 3 | Leased (5,084); Partially Owned (4,964); Owned (4,952) |
| Government_Support | str | 4 | — (5,182); PM-KISAN (4,248); Input Subsidy (2,233); Crop Insurance (1,822); Multiple (1,515) |
| Risk_Level | str | 3 | Moderate (9,958); Low (4,758); High (284) |

## Class counts and balance — `Crop`

- Classes: **27**
- Smallest / largest class: **116 / 1,867**
- Max/min ratio: **16.095**
- Dominant class share: **12.45%**
- Normalised entropy: **0.8897** (effective classes: 18.8)
- Missing labels: **0**

| Rank | Class | Rows | Share % | Cumulative % |
| --- | --- | --- | --- | --- |
| 1 | Rice | 1,867 | 12.447 | 12.447 |
| 2 | Wheat | 1,575 | 10.500 | 22.947 |
| 3 | Maize | 1,543 | 10.287 | 33.233 |
| 4 | Cotton | 1,476 | 9.840 | 43.073 |
| 5 | Mustard | 1,061 | 7.073 | 50.147 |
| 6 | Sugarcane | 1,003 | 6.687 | 56.833 |
| 7 | Potato | 699 | 4.660 | 61.493 |
| 8 | Bajra | 634 | 4.227 | 65.720 |
| 9 | Groundnut | 628 | 4.187 | 69.907 |
| 10 | Tur | 628 | 4.187 | 74.093 |
| 11 | Soybean | 426 | 2.840 | 76.933 |
| 12 | Cumin | 360 | 2.400 | 79.333 |
| 13 | Banana | 337 | 2.247 | 81.580 |
| 14 | Jute | 323 | 2.153 | 83.733 |
| 15 | Gram | 307 | 2.047 | 85.780 |
| 16 | Lentil | 280 | 1.867 | 87.647 |
| 17 | Chilli | 273 | 1.820 | 89.467 |
| 18 | Tea | 213 | 1.420 | 90.887 |
| 19 | Guar | 170 | 1.133 | 92.020 |
| 20 | Onion | 166 | 1.107 | 93.127 |
| 21 | Pepper | 164 | 1.093 | 94.220 |
| 22 | Coconut | 162 | 1.080 | 95.300 |
| 23 | Arecanut | 159 | 1.060 | 96.360 |
| 24 | Coffee | 153 | 1.020 | 97.380 |
| 25 | Castor | 140 | 0.933 | 98.313 |
| 26 | Rubber | 137 | 0.913 | 99.227 |
| 27 | Ragi | 116 | 0.773 | 100.000 |

## Dataset-specific findings

### Yield-unit and economics checks

| Yield_Unit | Rows | Min | Median | Max |
| --- | --- | --- | --- | --- |
| kg/ha | 350 | 396.470 | 1,211.265 | 2,659.850 |
| nuts/ha | 162 | 3,105.020 | 7,856.130 | 15,025.310 |
| tonnes/ha | 14,488 | 0.190 | 2.010 | 103.790 |

All values are stored in `Yield_tonnes_ha`, but the unit differs. `tonnes/ha` can be used directly; `kg/ha` must be divided by 1,000; `nuts/ha` cannot be converted to mass and is flagged non-comparable.

### Extreme raw-yield rows

| Farm_ID | Crop | Yield_Unit | Yield_tonnes_ha | Farm_Size_ha | Profit_Margin_pct |
| --- | --- | --- | --- | --- | --- |
| FARM_007031 | Coconut | nuts/ha | 15,025.310 | 11.250 | 93.770 |
| FARM_005836 | Coconut | nuts/ha | 13,697.700 | 1.410 | 84.750 |
| FARM_010633 | Coconut | nuts/ha | 13,583.320 | 0.670 | 90.180 |
| FARM_008267 | Coconut | nuts/ha | 12,684.090 | 1.050 | 82.700 |
| FARM_002316 | Coconut | nuts/ha | 11,801.830 | 2.060 | 90.890 |

- Median profit margin: **99.60%** (p05 99.00%, p95 99.92%). This is economically implausible and must not be treated as a real-world return.

- `Profit_Rs` differs from `Revenue_Rs - Total_Cost_Rs` by more than ₹1 for **591 of 15,000 rows** (3.94%). The absolute farm-level error has median ₹0, p95 ₹0 and max ₹623,161; per hectare the maximum is ₹303,061. Row-level economics keep both views as `profit_identity_error_farm_rs`, `profit_identity_error_per_ha_rs` and `profit_identity_status`; neither source column is silently corrected.

- Implied revenue per kg is about **₹3,239/kg** for tonnes/ha rows, which indicates an ambiguous price unit or synthetic economics.

### C nutrient evidence (why C is excluded from core)
C's N/P/K columns are labelled kg/ha but are nearly constant across crops, states and soil types. They look like a background fertiliser regime, not the crop-varying soil nutrients in K/B.

| Statistic | N | P | K |
| --- | --- | --- | --- |
| Min of crop medians | 230.350 | 20.600 | 205.800 |
| Max of crop medians | 250.100 | 23.200 | 218.750 |
| Std of crop medians | 4.680 | 0.560 | 3.110 |
