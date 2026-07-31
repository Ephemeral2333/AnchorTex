# Table 3: Held-Out Vertex-Level GT Diagnostics (6-Fold CV)

Vertex MSE is computed on held-out folds only; lower is better.

| variant | pred MSE↓ | PC-only | Screen-only | best-single | #worse/54 |
| --- | --- | --- | --- | --- | --- |
| 176 per-vertex v1 | 0.04269 | 0.04641 | 0.05085 | 0.04227 | 20 |
| drop local_high_freq_score | 0.04281 | 0.04641 | 0.05085 | 0.04227 | 20 |
| drop no-worse hinge | 0.04269 | 0.04641 | 0.05085 | 0.04227 | 21 |
| object-level routing | 0.04927 | 0.04641 | 0.05085 | 0.04227 | 34 |
| B2 diff-weighted | 0.04278 | 0.04641 | 0.05085 | 0.04227 | 17 |
| B2 alpha-prior 0.03 | 0.04381 | 0.04641 | 0.05085 | 0.04227 | 22 |
| B2 combined | 0.04364 | 0.04641 | 0.05085 | 0.04227 | 23 |
