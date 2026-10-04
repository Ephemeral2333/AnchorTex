#!/usr/bin/env bash
# Orchestrate Point-Anchored Surface Texturing pilots → full54.
# Usage:
#   bash scripts/run_194_199_pipeline.sh pilot    # Alarm_Clock only, all stages
#   bash scripts/run_194_199_pipeline.sh full54   # all objects, sequential
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:-pilot}"
OBJECTS=(Alarm_Clock)
if [[ "$MODE" == "full54" ]]; then
  OBJECTS=()
fi

run_one() {
  local cfg="$1"
  echo "======== $cfg ========"
  if [[ ${#OBJECTS[@]} -gt 0 ]]; then
    python -u scripts/run_point_anchored_stack.py --config "$cfg" --objects "${OBJECTS[@]}" --stage recon
  else
    python -u scripts/run_point_anchored_stack.py --config "$cfg" --stage recon
  fi
}

# T0 signal wiring (expected small / negative result)
run_one configs/194a_gather_signal_wiring.yaml

# T1 PA-Gather ablations
run_one configs/195_pa_gather_density.yaml
run_one configs/195_pa_gather_fixed.yaml
run_one configs/195_pa_gather_conflict_anchor.yaml
run_one configs/195_pa_gather_footprint.yaml

# T2 footprint
run_one configs/196_gather_footprint.yaml
run_one configs/196_gather_footprint_plus_cos.yaml

# T4 test-time refine
run_one configs/198_pa_tt_refine.yaml

# T5 adaptive views (no seed from 180; slower)
# run_one configs/199_adaptive_views.yaml

echo "Done. Build eval roots with:"
echo "  python scripts/run_point_anchored_stack.py --config <cfg> --stage evalroot"
