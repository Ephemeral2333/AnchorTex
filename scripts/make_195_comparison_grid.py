#!/usr/bin/env python3
"""Qualitative grids for 195 PA-Gather vs 185 / 189 (and 198 negative)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.make_paper_render_comparison_grid import RenderSet, make_grid  # noqa: E402

GT = ROOT / "datasets/google_scanned_objects/rendered_imgs_vflip_false"
OUT = ROOT / "docs/paper/figures"
UV185 = ROOT / "output/10_大狠劲视觉补图/185_SurfaceGatherFull54/official_eval/rendered_imgs"
UV195 = ROOT / "output/10_大狠劲视觉补图/195_PAGather/conflict_anchor/official_eval/rendered_imgs"
VTX195 = ROOT / "output/10_大狠劲视觉补图/195_PAGather/conflict_anchor/vertex_protocol_flipv/rendered_imgs"
VTX189 = ROOT / "output/10_大狠劲视觉补图/189_GatherRouterRefine12Full54/full54_auto_local_refine_v1/rendered_imgs"
UV198 = ROOT / "output/10_大狠劲视觉补图/198_PATestTimeRefine/official_eval/rendered_imgs"

OBJECTS = [
    "Crosley_Alarm_Clock_Vintage_Metal",
    "Tag_Dishtowel_18_x_26",
    "Tag_Dishtowel_Dobby_Stripe_Blue_18_x_26",
]
VIEWS = [1, 5, 10]


def main() -> int:
    sets = [
        RenderSet("GT", GT),
        RenderSet("185 UV\nGather", UV185),
        RenderSet("195 UV\nconflict", UV195),
        RenderSet("195 vertex\natlas-only", VTX195),
        RenderSet("189 vertex\nrouter+refine", VTX189),
    ]
    make_grid(
        OUT / "fig_195_vs_185_189_overview.png",
        "195 PA-Gather conflict_anchor vs 185 (UV) and 189 (vertex). Diff = 195 UV.",
        OBJECTS,
        VIEWS,
        GT,
        sets,
        sets[2],
        160,
    )
    make_grid(
        OUT / "fig_195_vs_185_189_Crosley_Alarm_Clock_Vintage_Metal.png",
        "Clock: 185 UV / 195 UV / 195 vertex / 189 vertex",
        ["Crosley_Alarm_Clock_Vintage_Metal"],
        VIEWS,
        GT,
        sets,
        sets[2],
        240,
    )
    neg = [
        RenderSet("GT", GT),
        RenderSet("185 UV\nGather", UV185),
        RenderSet("195 UV\nconflict", UV195),
        RenderSet("198 UV\nTT refine", UV198),
    ]
    make_grid(
        OUT / "fig_198_negative_clock.png",
        "198 test-time refine is a negative: atlas hash vs 185/195 gather",
        ["Crosley_Alarm_Clock_Vintage_Metal"],
        VIEWS,
        GT,
        neg,
        neg[-1],
        240,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
