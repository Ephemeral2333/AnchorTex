# Paired significance: 195_conflict_anchor vs 185_surface_gather

Objects: 54 · bootstrap: 20000 resamples over objects · source: `output/10_大狠劲视觉补图/195_PAGather/per_object_195_vs_185.csv`

| metric | method mean | baseline mean | mean paired diff | 95% CI | wins / losses / ties | sign-test p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LPIPS (↓) | 0.092275 | 0.093878 | +0.001603 | [+0.000387, +0.003098] | 40 / 14 / 0 | 0.0005 |
| PSNR (↑) | 27.559841 | 27.422544 | +0.137296 | [+0.099714, +0.177891] | 52 / 2 / 0 | 0.0000 |
| SSIM (↑) | 0.927703 | 0.925667 | +0.002035 | [+0.001229, +0.003036] | 47 / 7 / 0 | 0.0000 |

Positive paired difference = method better. CI excluding 0 means the direction is stable across objects. Ties are objects where the two methods produce byte-identical renders; they carry no information and are excluded from the sign test, so a large tie count means the headline gap rests on a small subset of objects.

- Largest LPIPS regressions: Tag_Dishtowel_Dobby_Stripe_Blue_18_x_26 (-0.0061), TriStar_Products_PPC_Power_Pressure_Cooker_XL_in_Black (-0.0051), Toys_R_Us_Treat_Dispenser_Smart_Puzzle_Foobler (-0.0050), Tag_Dishtowel_Waffle_Gray_Checks_18_x_26 (-0.0049), Tag_Dishtowel_18_x_26 (-0.0031)
- Largest PSNR regressions: Spritz_Easter_Basket_Plastic_Teal (-0.0160), Embark_Lunch_Cooler_Blue (-0.0012), Threshold_Bamboo_Ceramic_Soap_Dish (+0.0096), Ecoforms_Cup_B4_SAN (+0.0128), Threshold_Ramekin_White_Porcelain (+0.0134)
- Largest SSIM regressions: Tag_Dishtowel_Waffle_Gray_Checks_18_x_26 (-0.0049), Tag_Dishtowel_Dobby_Stripe_Blue_18_x_26 (-0.0013), Tag_Dishtowel_18_x_26 (-0.0012), Toys_R_Us_Treat_Dispenser_Smart_Puzzle_Foobler (-0.0006), Embark_Lunch_Cooler_Blue (-0.0004)
