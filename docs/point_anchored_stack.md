# Point-Anchored Surface Texturing — implementation map

Reframe of the gather stack: the input colored point cloud is a first-class
citizen in completion, fusion, and test-time refine.

## Code

| Module | Role |
|---|---|
| [`pointdreamer/surface_gather.py`](../pointdreamer/surface_gather.py) | T0/T1/T2/T6 fusion |
| [`pointdreamer/adaptive_views.py`](../pointdreamer/adaptive_views.py) | T5 view placement |
| [`pointdreamer/ours_utils.py`](../pointdreamer/ours_utils.py) | density maps, adapter conds, optimize_color T4 |
| [`utils/camera_utils.py`](../utils/camera_utils.py) | `create_cameras_from_eyes` |
| [`demo.py`](../demo.py) | wiring + partial inpaint cache |

## Configs

`configs/194a_*.yaml` … `configs/200_*.yaml` (generated), plus
`configs/195_pa_gather_*.yaml`, `196_*.yaml`, `197_*.yaml`, `198_*.yaml`, `199_*.yaml`.

## Runners

```bash
# Pilot one object
python scripts/run_point_anchored_stack.py \
  --config configs/195_pa_gather_density.yaml \
  --objects Crosley_Alarm_Clock_Vintage_Metal --stage recon

# Full54
bash scripts/run_194_199_pipeline.sh full54

# T3 adapter
python scripts/relabel_adapter_density_channel.py --roots datasets/surface_texture_adapter/03_gso_multi_object --inplace
python scripts/train_surface_texture_adapter.py --roots datasets/surface_texture_adapter/03_gso_multi_object \
  --out output/10_大狠劲视觉补图/197_DensityAdapter/train --max-steps 2000

# T6
python scripts/export_recoverability_maps.py --recon-root <recon> --out <out>
python scripts/run_density_axis_benchmark.py --stage summary

# T7 (only if T2 says geometry dominates)
python scripts/run_joint_geo_texture.py --models-dir <models> --pc-file <ply> --out-dir <out>
```

## External baselines

See [`docs/paper/external_baselines_survey.md`](paper/external_baselines_survey.md).
