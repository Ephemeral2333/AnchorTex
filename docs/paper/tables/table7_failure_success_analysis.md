# Table 7: Failure / Success Analysis (Per-Object)

Sources: 171 clean-GT per-object baselines + 176/172 official per-object CSV.
Win = better on that metric (LPIPS↓ / PSNR↑ / SSIM↑).

## Aggregate counts

| pattern | count / 54 |
| --- | ---: |
| Screen-Splat beats PC on all 3 metrics | 4 |
| atlasBake beats PC on all 3 metrics | 1 |
| 176 B2 wins ≥2/3 metrics vs 172 | 18 |
| 176 B2 wins ≤1/3 metrics vs 172 | 36 |

## Where atlas / Screen still beat PC (all 3 metrics)

**Screen > PC:** Spritz_Easter_Basket_Plastic_Teal, Sterilite_Caddy_Blue_Sky_17_58_x_12_58_x_9_14, Threshold_Performance_Bath_Sheet_Sandoval_Blue_33_x_63, Victor_Reversible_Bookend

**atlasBake > PC:** Sterilite_Caddy_Blue_Sky_17_58_x_12_58_x_9_14

## Largest atlasBake − PC LPIPS gaps (porcelain / crack candidates)

| object | ΔLPIPS (atlas−PC) | atlas | PC | 176 B2 | note |
| --- | ---: | ---: | ---: | ---: | --- |
| Target_Basket_Medium | 0.0707 | 0.3568 | 0.2861 | 0.2943 | atlas_much_worse_than_pc |
| Threshold_Bead_Cereal_Bowl_White | 0.0552 | 0.1207 | 0.0655 | 0.0795 | atlas_much_worse_than_pc |
| Threshold_Porcelain_Coffee_Mug_All_Over_Bead_White | 0.0538 | 0.1220 | 0.0682 | 0.0908 | atlas_much_worse_than_pc;porcelain |
| Threshold_Porcelain_Teapot_White | 0.0473 | 0.1009 | 0.0536 | 0.0776 | atlas_much_worse_than_pc;porcelain |
| Ecoforms_Cup_B4_SAN | 0.0463 | 0.1648 | 0.1185 | 0.1251 | atlas_much_worse_than_pc |
| Threshold_Porcelain_Serving_Bowl_Coupe_White | 0.0460 | 0.0874 | 0.0413 | 0.0539 | atlas_much_worse_than_pc;porcelain |
| Threshold_Salad_Plate_Square_Rim_Porcelain | 0.0436 | 0.0943 | 0.0507 | 0.0561 | atlas_much_worse_than_pc;porcelain |
| Toysmith_Windem_Up_Flippin_Animals_Dog | 0.0430 | 0.0979 | 0.0549 | 0.0643 | atlas_much_worse_than_pc |
| Threshold_Basket_Natural_Finish_Fabric_Liner_Small | 0.0407 | 0.2067 | 0.1661 | 0.1745 | atlas_much_worse_than_pc |
| Threshold_Porcelain_Spoon_Rest_White | 0.0400 | 0.0487 | 0.0088 | 0.0390 | atlas_much_worse_than_pc;porcelain |
| Squirrel | 0.0399 | 0.1424 | 0.1025 | 0.1043 | atlas_much_worse_than_pc |
| Threshold_Hand_Towel_Blue_Medallion_16_x_27 | 0.0389 | 0.1352 | 0.0963 | 0.0966 | atlas_much_worse_than_pc |

## 176 B2 vs 172 (objects where B2 wins ≥2 metrics)

Crosley_Alarm_Clock_Vintage_Metal, Embark_Lunch_Cooler_Blue, Smith_Hawken_Woven_BasketTray_Organizer_with_3_Compartments_95_x_9_x_13, Sootheze_Cold_Therapy_Elephant, TWISTED_PUZZLE, TWIST_SHAPE, Tag_Dishtowel_18_x_26, Tag_Dishtowel_Basket_Weave_Red_18_x_26, Tag_Dishtowel_Dobby_Stripe_Blue_18_x_26, Tag_Dishtowel_Green, Tag_Dishtowel_Waffle_Gray_Checks_18_x_26, Target_Basket_Medium, Threshold_Hand_Towel_Blue_Medallion_16_x_27, Threshold_Performance_Bath_Sheet_Sandoval_Blue_33_x_63, Threshold_Textured_Damask_Bath_Towel_Pink, Top_Paw_Dog_Bow_Bone_Ceramic_13_fl_oz_total, TriStar_Products_PPC_Power_Pressure_Cooker_XL_in_Black, VEGETABLE_GARDEN

## Interpretation for paper

1. PC expert dominates most objects; Screen/atlas only win a small minority — motivating 172's rare Screen fallback.
2. Largest atlas−PC gaps concentrate on smooth / porcelain surfaces (seam & dark-crack failures).
3. 176 B2 rarely beats 172 on per-object majority vote; its paper role is principled soft fusion + ablations, unless 177/174 upgrades the deployable stack.

Full per-object table: `table7_failure_success_analysis.csv`.
