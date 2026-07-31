# Method Pipeline

**Rendered paper figure (recommended):** [`figures/fig_unified_innovations.png`](figures/fig_unified_innovations.png)  
(pipeline band + qualitative Inn.1 / Inn.1+2)

Mermaid draft below (for editing the story):

```mermaid
flowchart LR
    subgraph input [Input]
        PC[Colored Point Cloud]
        MESH[GT / Reconstructed Mesh]
    end

    subgraph views [View Enhancement]
        SCN[Surface-ControlNet / Sync-DDNM views]
    end

    subgraph fusion1 [Innovation 1: Surface-Gather]
        POS[gb_pos per atlas texel]
        PULL[Project → depth → bilinear pull]
        ATLAS[Surface-aware weighted atlas]
    end

    subgraph experts [Two Color Experts]
        CS[C_screen: Gather color]
        CP[C_pc: PC-nearest color]
    end

    subgraph fusion2 [Innovation 2: Router + Local Refine]
        RT[PC-default Gather-screen router]
        LR[Auto local SD refine keep-hires]
        OUT[188 textured / vertex mesh]
    end

    PC --> SCN
    MESH --> POS
    SCN --> PULL
    POS --> PULL --> ATLAS --> CS
    PC --> CP
    CS --> RT
    CP --> RT
    RT --> LR --> OUT
```

## Feature Vector (176 ablation; no GT at inference)

| Feature | Meaning |
| --- | --- |
| `local_nn_dist` | Distance to nearest input point |
| `local_atlas_pc_diff` | \|C_screen − C_pc\| (expert disagreement) |
| `local_pc_color_std` | k-NN input color std (noise) |
| `local_point_density` | Input points within radius r |
| `local_high_freq_score` | Sobel gradient on screen/gather atlas |

Training: 6-fold object CV, direct GT vertex-color regression + no-worse hinge.
B2 fix: `--alpha-prior-pc 0.03` reduces over-trust of screen expert (v1 mean α ≈ 0.85).
176 is retained as a mechanism ablation; deployable SOTA is **188**.
