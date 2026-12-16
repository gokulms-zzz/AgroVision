# Dataset D audit — `india_district_crop_dataset_1997_2015.csv`

Generated: **2026-12-13T05:27:12+00:00**

## Shape and footprint

- Rows: **34,903**
- Columns: **48**
- In-memory size: **15.17 MB**
- Crop column audited: `dominant_crop`

## Quality notes

- 34,903 district-year-season rows, 652 districts, 34 states, 1997–2015.
- Crop-composition and yield columns are leakage and are dropped from context.
- Soil properties are district constants; climate is complete.
- 2015 is sparse and the panel is unbalanced.

## Duplicates and keys

- Duplicate full rows: **0**
- Duplicate `district_key + crop_year + season`: **0**

## Missing values

| Column | Missing rows | Missing % |
| --- | --- | --- |
| soil_filled_from_nearest | 34,902 | 100.000 |
| dominant_yield | 45 | 0.130 |
| crops_share_ge_10pct | 1 | 0.000 |

## Column inventory

| Column | dtype | Non-null | Missing | Missing % | Unique |
| --- | --- | --- | --- | --- | --- |
| district_key | str | 34,903 | 0 | 0.000 | 652 |
| Dist_LGD | float64 | 34,903 | 0 | 0.000 | 652 |
| state | str | 34,903 | 0 | 0.000 | 34 |
| district | str | 34,903 | 0 | 0.000 | 646 |
| crop_year | int64 | 34,903 | 0 | 0.000 | 19 |
| season | str | 34,903 | 0 | 0.000 | 6 |
| centroid_lat | float64 | 34,903 | 0 | 0.000 | 652 |
| centroid_lon | float64 | 34,903 | 0 | 0.000 | 652 |
| elevation_m | float64 | 34,903 | 0 | 0.000 | 531 |
| soil_ph_h2o_0_5cm | float64 | 34,903 | 0 | 0.000 | 652 |
| soil_ph_h2o_0_30cm | float64 | 34,903 | 0 | 0.000 | 652 |
| soil_total_n_g_kg_0_5cm | float64 | 34,903 | 0 | 0.000 | 652 |
| soil_total_n_g_kg_0_30cm | float64 | 34,903 | 0 | 0.000 | 652 |
| soil_soc_g_kg_0_5cm | float64 | 34,903 | 0 | 0.000 | 652 |
| soil_soc_g_kg_0_30cm | float64 | 34,903 | 0 | 0.000 | 652 |
| soil_cec_cmol_kg_0_5cm | float64 | 34,903 | 0 | 0.000 | 652 |
| soil_cec_cmol_kg_0_30cm | float64 | 34,903 | 0 | 0.000 | 652 |
| soil_clay_pct_0_5cm | float64 | 34,903 | 0 | 0.000 | 652 |
| soil_clay_pct_0_30cm | float64 | 34,903 | 0 | 0.000 | 652 |
| soil_sand_pct_0_5cm | float64 | 34,903 | 0 | 0.000 | 652 |
| soil_sand_pct_0_30cm | float64 | 34,903 | 0 | 0.000 | 652 |
| soil_silt_pct_0_5cm | float64 | 34,903 | 0 | 0.000 | 652 |
| soil_silt_pct_0_30cm | float64 | 34,903 | 0 | 0.000 | 652 |
| soil_bulk_density_kg_dm3_0_5cm | float64 | 34,903 | 0 | 0.000 | 652 |
| soil_bulk_density_kg_dm3_0_30cm | float64 | 34,903 | 0 | 0.000 | 652 |
| soil_org_c_density_kg_m3_0_5cm | float64 | 34,903 | 0 | 0.000 | 652 |
| soil_org_c_density_kg_m3_0_30cm | float64 | 34,903 | 0 | 0.000 | 652 |
| soil_coarse_frag_pct_0_5cm | float64 | 34,903 | 0 | 0.000 | 652 |
| soil_coarse_frag_pct_0_30cm | float64 | 34,903 | 0 | 0.000 | 652 |
| soil_filled_from_nearest | str | 1 | 34,902 | 100.000 | 1 |
| temp_mean_c | float64 | 34,903 | 0 | 0.000 | 16,927 |
| temp_max_c | float64 | 34,903 | 0 | 0.000 | 17,495 |
| temp_min_c | float64 | 34,903 | 0 | 0.000 | 17,015 |
| humidity_pct | float64 | 34,903 | 0 | 0.000 | 25,340 |
| rainfall_mm | float64 | 34,903 | 0 | 0.000 | 25,657 |
| rain_days_proxy_mm_per_day | float64 | 34,903 | 0 | 0.000 | 12,386 |
| solar_mj_m2_day | float64 | 34,903 | 0 | 0.000 | 9,790 |
| wind_m_s | float64 | 34,903 | 0 | 0.000 | 7,391 |
| annual_rainfall_mm | float64 | 34,903 | 0 | 0.000 | 8,219 |
| annual_temp_mean_c | float64 | 34,903 | 0 | 0.000 | 6,095 |
| annual_humidity_pct | float64 | 34,903 | 0 | 0.000 | 8,001 |
| dominant_crop | str | 34,903 | 0 | 0.000 | 63 |
| dominant_share | float64 | 34,903 | 0 | 0.000 | 27,155 |
| dominant_yield | float64 | 34,858 | 45 | 0.130 | 32,053 |
| top3_crops | str | 34,903 | 0 | 0.000 | 3,798 |
| crops_share_ge_10pct | str | 34,902 | 1 | 0.000 | 4,022 |
| n_crops | int64 | 34,903 | 0 | 0.000 | 39 |
| total_area_ha | float64 | 34,903 | 0 | 0.000 | 25,235 |

## Numeric summary and IQR outliers

| Column | n | Min | p05 | Median | Mean | p95 | Max | Std | IQR outliers | Outlier % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dist_LGD | 34,903 | 1.000 | 48.000 | 304.000 | 318.619 | 587.000 | 678.000 | 169.216 | 0 | 0.000 |
| crop_year | 34,903 | 1,997.000 | 1,998.000 | 2,005.000 | 2,005.444 | 2,013.000 | 2,015.000 | 5.022 | 0 | 0.000 |
| centroid_lat | 34,903 | 7.000 | 11.464 | 24.817 | 23.200 | 30.344 | 34.707 | 5.420 | 2,109 | 6.040 |
| centroid_lon | 34,903 | 69.621 | 73.556 | 80.324 | 81.865 | 93.821 | 96.842 | 6.298 | 0 | 0.000 |
| elevation_m | 34,903 | 0.410 | 27.710 | 230.320 | 390.565 | 1,224.270 | 5,243.700 | 563.654 | 2,397 | 6.870 |
| soil_ph_h2o_0_5cm | 34,903 | 5.052 | 5.306 | 6.857 | 6.694 | 7.878 | 8.771 | 0.796 | 0 | 0.000 |
| soil_ph_h2o_0_30cm | 34,903 | 5.050 | 5.298 | 6.911 | 6.725 | 7.913 | 8.808 | 0.808 | 0 | 0.000 |
| soil_total_n_g_kg_0_5cm | 34,903 | 0.422 | 1.191 | 1.679 | 2.162 | 5.072 | 8.803 | 1.241 | 4,309 | 12.350 |
| soil_total_n_g_kg_0_30cm | 34,903 | 0.416 | 0.844 | 1.266 | 1.704 | 3.697 | 10.580 | 1.200 | 2,987 | 8.560 |
| soil_soc_g_kg_0_5cm | 34,903 | 4.518 | 10.157 | 21.009 | 24.449 | 53.427 | 87.320 | 13.830 | 2,430 | 6.960 |
| soil_soc_g_kg_0_30cm | 34,903 | 3.600 | 7.517 | 13.067 | 15.630 | 33.956 | 56.727 | 8.461 | 2,664 | 7.630 |
| soil_cec_cmol_kg_0_5cm | 34,903 | 9.784 | 14.547 | 21.135 | 23.628 | 40.278 | 48.687 | 7.811 | 562 | 1.610 |
| soil_cec_cmol_kg_0_30cm | 34,903 | 9.361 | 13.357 | 19.797 | 22.888 | 40.505 | 48.471 | 8.335 | 262 | 0.750 |
| soil_clay_pct_0_5cm | 34,903 | 17.197 | 22.324 | 28.897 | 29.947 | 40.989 | 48.747 | 5.743 | 991 | 2.840 |
| soil_clay_pct_0_30cm | 34,903 | 17.493 | 24.015 | 30.828 | 31.709 | 42.421 | 47.613 | 5.633 | 49 | 0.140 |
| soil_sand_pct_0_5cm | 34,903 | 8.434 | 20.449 | 35.849 | 34.975 | 46.080 | 60.785 | 8.030 | 865 | 2.480 |
| soil_sand_pct_0_30cm | 34,903 | 7.710 | 19.589 | 34.620 | 33.867 | 45.100 | 58.299 | 7.736 | 993 | 2.850 |
| soil_silt_pct_0_5cm | 34,903 | 17.564 | 26.347 | 35.069 | 35.115 | 44.062 | 55.844 | 6.093 | 108 | 0.310 |
| soil_silt_pct_0_30cm | 34,903 | 16.635 | 25.595 | 34.609 | 34.462 | 43.386 | 55.249 | 5.992 | 285 | 0.820 |
| soil_bulk_density_kg_dm3_0_5cm | 34,903 | 1.005 | 1.107 | 1.356 | 1.358 | 1.592 | 1.649 | 0.142 | 0 | 0.000 |
| soil_bulk_density_kg_dm3_0_30cm | 34,903 | 1.046 | 1.149 | 1.389 | 1.389 | 1.616 | 1.678 | 0.136 | 84 | 0.240 |
| soil_org_c_density_kg_m3_0_5cm | 34,903 | 11.002 | 18.007 | 24.870 | 26.940 | 41.842 | 51.503 | 7.798 | 336 | 0.960 |
| soil_org_c_density_kg_m3_0_30cm | 34,903 | 9.555 | 14.819 | 20.025 | 20.759 | 29.485 | 35.213 | 4.704 | 284 | 0.810 |
| soil_coarse_frag_pct_0_5cm | 34,903 | 4.337 | 5.985 | 12.012 | 12.381 | 19.747 | 31.568 | 4.464 | 224 | 0.640 |
| soil_coarse_frag_pct_0_30cm | 34,903 | 4.172 | 5.784 | 12.245 | 12.747 | 20.820 | 33.250 | 4.878 | 352 | 1.010 |
| temp_mean_c | 34,903 | -18.258 | 16.180 | 25.279 | 24.243 | 31.117 | 35.222 | 5.425 | 727 | 2.080 |
| temp_max_c | 34,903 | -8.902 | 26.120 | 34.160 | 33.983 | 42.898 | 46.480 | 5.495 | 1,014 | 2.910 |
| temp_min_c | 34,903 | -28.950 | 5.868 | 16.823 | 15.531 | 23.206 | 27.957 | 6.306 | 413 | 1.180 |
| humidity_pct | 34,903 | 13.597 | 28.101 | 61.535 | 59.651 | 84.394 | 92.728 | 17.633 | 0 | 0.000 |
| rainfall_mm | 34,903 | 0.000 | 11.060 | 376.960 | 559.770 | 1,698.619 | 4,785.610 | 598.139 | 758 | 2.170 |
| rain_days_proxy_mm_per_day | 34,903 | 0.000 | 0.087 | 2.132 | 2.900 | 8.564 | 28.204 | 2.924 | 888 | 2.540 |
| solar_mj_m2_day | 34,903 | 8.254 | 13.690 | 17.767 | 17.848 | 23.393 | 26.430 | 2.797 | 626 | 1.790 |
| wind_m_s | 34,903 | 0.034 | 0.430 | 1.882 | 1.902 | 3.257 | 6.166 | 0.795 | 1,939 | 5.560 |
| annual_rainfall_mm | 34,903 | 52.130 | 463.390 | 1,073.220 | 1,192.272 | 2,298.620 | 4,785.610 | 592.116 | 998 | 2.860 |
| annual_temp_mean_c | 34,903 | -8.997 | 18.538 | 25.631 | 24.729 | 27.533 | 28.948 | 3.764 | 2,856 | 8.180 |
| annual_humidity_pct | 34,903 | 24.430 | 38.946 | 60.150 | 60.122 | 78.646 | 85.926 | 12.452 | 0 | 0.000 |
| dominant_share | 34,903 | 0.091 | 0.332 | 0.748 | 0.722 | 1.000 | 1.000 | 0.232 | 0 | 0.000 |
| dominant_yield | 34,858 | 0.000 | 0.354 | 1.863 | 38.468 | 53.568 | 88,000.000 | 1,491.970 | 5,642 | 16.190 |
| n_crops | 34,903 | 1.000 | 1.000 | 6.000 | 6.488 | 15.000 | 42.000 | 4.750 | 411 | 1.180 |
| total_area_ha | 34,903 | 0.280 | 153.000 | 24,189.000 | 79,544.905 | 319,357.900 | 1,337,325.000 | 122,478.109 | 2,507 | 7.180 |

Outliers are values outside `Q1 - 1.5×IQR` and `Q3 + 1.5×IQR`; they are reported, not automatically removed.

## Categorical values

| Column | dtype | Unique | Top values (count) |
| --- | --- | --- | --- |
| district_key | str | 652 | 18_300 (108); 18_301 (108); 18_302 (108); 18_303 (108); 18_304 (108); 18_305 (108) |
| state | str | 34 | UTTAR PRADESH (4,372); BIHAR (3,750); ASSAM (2,718); MADHYA PRADESH (2,364); ODISHA (2,026); MAHARASHTRA (2,002) |
| district | str | 646 | Aurangabad (159); Kokrajhar (108); Dhubri (108); Goalpara (108); Barpeta (108); Morigaon (108) |
| season | str | 6 | Kharif (9,131); Rabi (8,658); Whole Year (7,789); Summer (4,755); Winter (2,302); Autumn (2,268) |
| soil_filled_from_nearest | str | 1 | — (34,902); Mumbai Suburban (1) |
| dominant_crop | str | 63 | Rice (10,587); Wheat (4,696); Sugarcane (2,720); Maize (2,158); Potato (1,609); Rapeseed &Mustard (1,432) |
| top3_crops | str | 3,798 | Rice (3,545); Sugarcane (927); Wheat\\|Rapeseed &Mustard\\|Gram (426); Rice\\|Maize (340); Wheat\\|Gram\\|Rapeseed &Mustard (329); Wheat\\|Rapeseed &Mustard\\|Barley (324) |
| crops_share_ge_10pct | str | 4,022 | Rice (6,869); Wheat (2,332); Sugarcane (1,558); Rice\\|Maize (908); Wheat\\|Gram (614); Maize (602) |

## Class counts and balance — `dominant_crop`

- Classes: **63**
- Smallest / largest class: **1 / 10,587**
- Max/min ratio: **10587.000**
- Dominant class share: **30.33%**
- Normalised entropy: **0.6632** (effective classes: 15.6)
- Missing labels: **0**

| Rank | Class | Rows | Share % | Cumulative % |
| --- | --- | --- | --- | --- |
| 1 | Rice | 10,587 | 30.333 | 30.333 |
| 2 | Wheat | 4,696 | 13.454 | 43.787 |
| 3 | Sugarcane | 2,720 | 7.793 | 51.580 |
| 4 | Maize | 2,158 | 6.183 | 57.763 |
| 5 | Potato | 1,609 | 4.610 | 62.373 |
| 6 | Rapeseed &Mustard | 1,432 | 4.103 | 66.476 |
| 7 | Groundnut | 900 | 2.579 | 69.054 |
| 8 | Bajra | 768 | 2.200 | 71.255 |
| 9 | Gram | 752 | 2.155 | 73.409 |
| 10 | Jowar | 718 | 2.057 | 75.466 |
| 11 | Cotton(lint) | 659 | 1.888 | 77.354 |
| 12 | Jute | 649 | 1.859 | 79.214 |
| 13 | Moong(Green Gram) | 641 | 1.837 | 81.050 |
| 14 | Dry chillies | 636 | 1.822 | 82.873 |
| 15 | Soyabean | 573 | 1.642 | 84.514 |
| 16 | Urad | 532 | 1.524 | 86.038 |
| 17 | Onion | 495 | 1.418 | 87.457 |
| 18 | Guar seed | 471 | 1.349 | 88.806 |
| 19 | Sesamum | 404 | 1.157 | 89.964 |
| 20 | Banana | 397 | 1.137 | 91.101 |
| 21 | Arhar/Tur | 357 | 1.023 | 92.124 |
| 22 | Sunflower | 312 | 0.894 | 93.018 |
| 23 | Ragi | 282 | 0.808 | 93.826 |
| 24 | Coriander | 245 | 0.702 | 94.528 |
| 25 | Tobacco | 193 | 0.553 | 95.081 |
| 26 | Horse-gram | 187 | 0.536 | 95.616 |
| 27 | Khesari | 168 | 0.481 | 96.098 |
| 28 | Black pepper | 163 | 0.467 | 96.565 |
| 29 | Dry ginger | 150 | 0.430 | 96.995 |
| 30 | Garlic | 144 | 0.413 | 97.407 |
| 31 | Tapioca | 140 | 0.401 | 97.808 |
| 32 | Small millets | 132 | 0.378 | 98.186 |
| 33 | Turmeric | 93 | 0.266 | 98.453 |
| 34 | Sweet potato | 82 | 0.235 | 98.688 |
| 35 | Mango | 66 | 0.189 | 98.877 |
| 36 | Castor seed | 54 | 0.155 | 99.032 |
| 37 | Linseed | 54 | 0.155 | 99.186 |
| 38 | Niger seed | 45 | 0.129 | 99.315 |
| 39 | Barley | 29 | 0.083 | 99.398 |
| 40 | Orange | 26 | 0.074 | 99.473 |
| 41 | Cowpea(Lobia) | 20 | 0.057 | 99.530 |
| 42 | Cardamom | 20 | 0.057 | 99.587 |
| 43 | Pineapple | 19 | 0.054 | 99.642 |
| 44 | Masoor | 15 | 0.043 | 99.685 |
| 45 | Moth | 14 | 0.040 | 99.725 |
| 46 | Papaya | 14 | 0.040 | 99.765 |
| 47 | Sannhamp | 13 | 0.037 | 99.802 |
| 48 | Mesta | 12 | 0.034 | 99.837 |
| 49 | Tomato | 11 | 0.032 | 99.868 |
| 50 | Ginger | 10 | 0.029 | 99.897 |
| 51 | Samai | 10 | 0.029 | 99.926 |
| 52 | Arcanut (Processed) | 6 | 0.017 | 99.943 |
| 53 | Rajmash Kholar | 3 | 0.009 | 99.951 |
| 54 | Brinjal | 3 | 0.009 | 99.960 |
| 55 | Jack Fruit | 3 | 0.009 | 99.968 |
| 56 | Cashewnut Processed | 2 | 0.006 | 99.974 |
| 57 | Cashewnut Raw | 2 | 0.006 | 99.980 |
| 58 | Turnip | 2 | 0.006 | 99.986 |
| 59 | Cabbage | 1 | 0.003 | 99.989 |
| 60 | Jute & mesta | 1 | 0.003 | 99.991 |
| 61 | Safflower | 1 | 0.003 | 99.994 |
| 62 | Carrot | 1 | 0.003 | 99.997 |
| 63 | Cond-spcs other | 1 | 0.003 | 100.000 |

## Dataset-specific findings

### Coverage

| Season | Rows | Districts | Years |
| --- | ---: | ---: | ---: |
| Kharif | 9131 | 642 | 19 |
| Rabi | 8658 | 634 | 19 |
| Whole Year | 7789 | 619 | 18 |
| Summer | 4755 | 323 | 19 |
| Winter | 2302 | 173 | 19 |
| Autumn | 2268 | 181 | 19 |

- Latest year **2015** has only **97 rows**; the panel is unbalanced at the end.

- Soil properties are constant within each district (`1` unique value). They are averaged for the district profile.

- `soil_filled_from_nearest` is non-null for only **1** row(s); the stored value is a district name, so it is treated as a provenance note.

### Leakage review

The following columns are crop-composition or yield outcomes and are excluded from context and district-profile features: `dominant_crop`, `dominant_share`, `dominant_yield`, `top3_crops`, `crops_share_ge_10pct`, `n_crops`, `total_area_ha`.

### Climate completeness

The climate columns are complete in D. Seasonal medians across 1997–2015 are used for the district profile; no climate imputation was required.
