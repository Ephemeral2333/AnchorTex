#!/usr/bin/env bash
# Reproduce the P0 diagnostic in fresh output directories; not formal training.
set -euo pipefail
cd "$(dirname "$0")/.."
SD_PYTHON="${SD_PYTHON:-/home/liyh/anaconda3/envs/pointdreamer/bin/python}"
SD_DATASET="${SD_DATASET:-datasets/surface_detail_v1_p0}"
SD_OUTPUT="${SD_OUTPUT:-output/12_surface_detail_v1/p0_reproduction}"
objects=(Crosley_Alarm_Clock_Vintage_Metal Tag_Dishtowel_Basket_Weave_Red_18_x_26 Threshold_Porcelain_Teapot_White Sushi_Mat)
if [[ -e "$SD_OUTPUT" ]]; then
  echo "Choose a fresh SD_OUTPUT to preserve existing experiment artifacts." >&2
  exit 2
fi
"$SD_PYTHON" scripts/export_surface_detail_dataset.py --out-root "$SD_DATASET" --objects "${objects[@]}" --view-ids 0 4 9 14 2 5 --res 1024 --atlas-res 2048
"$SD_PYTHON" scripts/check_surface_detail_sampling.py --device cuda --out "$SD_OUTPUT/qa/sampling.json"
"$SD_PYTHON" scripts/check_surface_detail_model.py --device cuda --output "$SD_OUTPUT/qa/model.json"
for obj in "${objects[@]}"; do
  "$SD_PYTHON" scripts/train_surface_detail.py --dataset "$SD_DATASET" --object "$obj" --out "$SD_OUTPUT/$obj" --steps 4000 --log-every 500 --widths 64 128 256 384 --lr 0.0002 --residual-max 0.5 --eval-views 0 4 9 14 2 5
done
"$SD_PYTHON" scripts/render_surface_detail_results.py --dataset-root "$SD_DATASET" --run-root "$SD_OUTPUT"
"$SD_PYTHON" scripts/summarize_surface_detail_p0.py --root "$SD_OUTPUT"
