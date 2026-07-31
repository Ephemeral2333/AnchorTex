# Table 2: Per-Vertex Fusion Ablations (Official Metrics)

| variant | FID↓ | LPIPS↓ | PSNR↑ | SSIM↑ |
| --- | --- | --- | --- | --- |
| 176 per-vertex v1 (main) | 49.594969 | 0.09450912 | 28.37636321 | 0.93238949 |
| drop local_high_freq_score | 49.303378 | 0.09415802 | 28.35324447 | 0.93215574 |
| drop no-worse hinge | 49.711130 | 0.09458680 | 28.36871029 | 0.93213839 |
| object-level routing | 61.656351 | 0.10420451 | 26.92514821 | 0.91888222 |
| B2 diff-weighted | 48.905865 | 0.09329577 | 28.40233383 | 0.93313960 |
| B2 alpha-prior 0.03 | 47.605181 | 0.08845453 | 28.49610575 | 0.93489688 |
| B2 combined | 48.436833 | 0.08940667 | 28.45758668 | 0.93383850 |
