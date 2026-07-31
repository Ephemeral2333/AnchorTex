# Paired significance: 189_gather_router_refine12 vs 182_sync_router_refine

Objects: 54 · bootstrap: 20000 resamples over objects · source: `output/10_大狠劲视觉补图/189_GatherRouterRefine12Full54/per_object_189_vs_182.csv`

| metric | method mean | baseline mean | mean paired diff | 95% CI | wins / losses / ties | sign-test p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LPIPS (↓) | 0.081711 | 0.082223 | +0.000512 | [-0.000087, +0.001179] | 9 / 3 / 42 | 0.1460 |
| PSNR (↑) | 28.607479 | 28.542747 | +0.064732 | [+0.001835, +0.136606] | 8 / 4 / 42 | 0.3877 |
| SSIM (↑) | 0.938956 | 0.937956 | +0.001001 | [-0.000098, +0.002278] | 8 / 4 / 42 | 0.3877 |

Positive paired difference = method better. CI excluding 0 means the direction is stable across objects. Ties are objects where the two methods produce byte-identical renders; they carry no information and are excluded from the sign test, so a large tie count means the headline gap rests on a small subset of objects.

- Largest LPIPS regressions: Tag_Dishtowel_Green (-0.0067), Threshold_Bistro_Ceramic_Dinner_Plate_Ruby_Ring (-0.0026), TABLEWARE_SET_5ww1UFLuCJG (-0.0020), Crosley_Alarm_Clock_Vintage_Metal (+0.0000), Ecoforms_Cup_B4_SAN (+0.0000)
- Largest PSNR regressions: Tag_Dishtowel_Green (-0.5948), TABLEWARE_SET_5ww1UFLuCJG (-0.2443), Threshold_Bistro_Ceramic_Dinner_Plate_Ruby_Ring (-0.1615), Weisshai_Great_White_Shark (-0.0070), Crosley_Alarm_Clock_Vintage_Metal (+0.0000)
- Largest SSIM regressions: Tag_Dishtowel_Green (-0.0109), TABLEWARE_SET_5ww1UFLuCJG (-0.0028), Threshold_Bistro_Ceramic_Dinner_Plate_Ruby_Ring (-0.0018), Sterilite_Caddy_Blue_Sky_17_58_x_12_58_x_9_14 (-0.0014), Crosley_Alarm_Clock_Vintage_Metal (+0.0000)
