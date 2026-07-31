#!/usr/bin/env bash
# Drive the UV-protocol evaluation for 192 (Gather + nearest fill, no diffusion) and the four
# 193 Surface-Gather per-term ablations, one after another so they never contend for the GPU.
#
# 192 answers whether the no-diffusion Gather path wins on FID or only on LPIPS (191 could not
# tell, having changed three variables at once on 3 objects). 193 isolates each weighting term
# so the main contribution has a per-term ablation table.
set -u

cd "$(dirname "$0")/.." || exit 1
GT="datasets/google_scanned_objects/rendered_imgs_vflip_false"
BASE="output/10_大狠劲视觉补图"

evaluate() {  # $1 = eval root
  local root="$1"
  echo "=== render: $root"
  python -u data/render_meshes.py --rootpath "$root" --by kaolin || return 1
  echo "=== evaluate: $root"
  python -u data/run_evaluation.py \
    --pred_root_path "$root/rendered_imgs" \
    --dataset_name google_scanned_objects \
    --gt_root_path "$GT" || return 1
}

echo "########## 192 Gather + nearest fill (no diffusion), full54"
python -u scripts/run_gather_nearest_full54.py --stage evalroot || exit 1
evaluate "$BASE/192_GatherNearestFull54/official_eval" || exit 1

for variant in cos_off conflict_off sharpen_off nbf_off; do
  echo "########## 193 ablation: $variant"
  python -u scripts/run_gather_term_ablation.py --stage recon --variants "$variant" || exit 1
  python -u scripts/run_gather_term_ablation.py --stage evalroot --variants "$variant" || exit 1
  evaluate "$BASE/193_GatherTermAblation/$variant/official_eval" || exit 1
done

echo "########## pipeline complete"
