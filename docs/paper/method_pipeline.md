# Method Pipeline

**Rendered paper figure:** [`figures/fig1_method.png`](figures/fig1_method.png)

Ours = Point-Anchored Surface Texturing: the input point-cloud color re-enters UV fusion as a **conflict referee**, not as a texel blend. Surface-Gather remains the pull/fusion backbone.

```mermaid
flowchart LR
  PC[Colored PC]
  Mesh[Mesh]
  Views[Sync-DDNM views]
  Gather[Surface-Gather pull]
  Anchor[PC conflict referee]
  Atlas[UV atlas]
  PC --> Views
  Mesh --> Gather
  Views --> Gather
  Gather --> Anchor
  PC --> Anchor
  Anchor --> Atlas
```

## Mechanism (Fig. 1 bottom)

| | Conflict baseline | What happens to PC color |
| --- | --- | --- |
| Surface-Gather | Weighted mean of visible views | Unused at fusion time |
| PC color blend | — | Mixed into the texel (weaker than Surface-Gather) |
| **Ours** | kNN point-cloud color | Referee only: down-weight views that deviate; **not** blended into the texel |

## Not in the main-text figure

Vertex-protocol router + local refine, SD-refined views, and test-time atlas refine. Those are appendix / negative / protocol-contrast material. Do not label them as Ours on a UV grid.
