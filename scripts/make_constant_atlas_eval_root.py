#!/usr/bin/env python3
"""Create an official-eval mesh root with selected objects set to constant atlas colors."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

from PIL import Image


def parse_constant(text: str) -> tuple[str, tuple[int, int, int]]:
    name, rgb_text = text.split("=", 1)
    parts = [float(x) for x in rgb_text.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected object=r,g,b, got {text}")
    if max(parts) <= 1.0:
        parts = [x * 255.0 for x in parts]
    return name, tuple(int(round(max(0.0, min(255.0, x)))) for x in parts)


def copy_eval_meshes(source_root: Path, out_root: Path, constants: dict[str, tuple[int, int, int]], cls_id: str) -> list[dict]:
    source_meshes = source_root / "meshes" / cls_id
    if not source_meshes.exists():
        raise FileNotFoundError(source_meshes)
    rows = []
    for obj_dir in sorted(p for p in source_meshes.iterdir() if p.is_dir()):
        src_models = obj_dir / "models"
        dst_models = out_root / "meshes" / cls_id / obj_dir.name / "models"
        dst_models.mkdir(parents=True, exist_ok=True)
        for name in ["model_normalized.obj", "model_normalized.mtl"]:
            shutil.copy2(src_models / name, dst_models / name)
        src_tex = src_models / "model_normalized.png"
        dst_tex = dst_models / "model_normalized.png"
        if obj_dir.name in constants:
            with Image.open(src_tex).convert("RGB") as src_image:
                Image.new("RGB", src_image.size, constants[obj_dir.name]).save(dst_tex)
            mode = "constant"
            rgb = constants[obj_dir.name]
        else:
            shutil.copy2(src_tex, dst_tex)
            mode = "copied"
            rgb = None
        rows.append({"object": obj_dir.name, "mode": mode, "rgb": "" if rgb is None else ",".join(map(str, rgb))})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, help="Existing official eval root with meshes/<cls>/<object>/models.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--cls-id", default="google_scanned_objects")
    parser.add_argument("--constant", action="append", required=True, help="object_name=r,g,b")
    args = parser.parse_args()

    constants = dict(parse_constant(text) for text in args.constant)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    rows = copy_eval_meshes(Path(args.source_root), out_root, constants, args.cls_id)
    with (out_root / "constant_atlas_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (out_root / "constant_atlas_manifest.json").write_text(
        json.dumps({"source_root": args.source_root, "constants": constants, "rows": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps({"source_root": args.source_root, "out": args.out, "constants": constants, "objects": len(rows)}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
