#!/usr/bin/env python3
"""Create comparison grids from official rendered albedo images."""

from __future__ import annotations

import argparse
import csv
import textwrap
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


DEFAULT_GT_ROOT = Path("datasets/google_scanned_objects/rendered_imgs")
DEFAULT_R168_ROOT = Path(
    "output/10_大狠劲视觉补图/164_WriteGateBlendSweep/"
    "official_eval_full54_writegate_s1200_size256_dual_bce100_168_bicubic/rendered_imgs"
)
DEFAULT_ATLAS_ROOT = Path(
    "output/10_大狠劲视觉补图/167_VertexColorFusionFull54/"
    "full54_atlasBake_wedge_sub2_a000/rendered_imgs"
)
DEFAULT_PC_ROOT = Path(
    "output/10_大狠劲视觉补图/166_PCNearestVertexColorFull54/"
    "full54_anchorGeom_pcNearestVertex_sub2/rendered_imgs"
)
DEFAULT_ROUTER_ROOT = Path(
    "output/10_大狠劲视觉补图/168_NoGTVertexRouterFull54/"
    "full54_noGT_lowVarConsistency_v1/rendered_imgs"
)

SELECTED_PC_OBJECTS = [
    "Threshold_Bead_Cereal_Bowl_White",
    "Threshold_Porcelain_Serving_Bowl_Coupe_White",
    "Threshold_Salad_Plate_Square_Rim_Porcelain",
    "Threshold_Textured_Damask_Bath_Towel_Pink",
    "Threshold_Tray_Rectangle_Porcelain",
]

NONSELECTED_OBJECTS = [
    "Squirrel",
    "Target_Basket_Medium",
    "Threshold_Porcelain_Teapot_White",
    "Schleich_Lion_Action_Figure",
]


@dataclass(frozen=True)
class RenderSet:
    label: str
    root: Path


def find_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def object_dir(root: Path, object_name: str) -> Path:
    nested = root / "google_scanned_objects" / object_name
    if nested.exists():
        return nested
    return root / object_name


def image_path(root: Path, object_name: str, view_id: int) -> Path:
    obj_dir = object_dir(root, object_name)
    for prefix in ("albedo", "color"):
        path = obj_dir / f"{prefix}_{view_id:03d}.png"
        if path.exists():
            return path
    raise FileNotFoundError(f"No albedo/color image for {object_name} view {view_id:03d} in {root}")


def load_rgba(root: Path, object_name: str, view_id: int, thumb: int) -> Image.Image:
    path = image_path(root, object_name, view_id)
    image = Image.open(path).convert("RGBA")
    return image.resize((thumb, thumb), Image.Resampling.LANCZOS)


def composite_white(image: Image.Image) -> Image.Image:
    background = Image.new("RGBA", image.size, (255, 255, 255, 255))
    background.alpha_composite(image)
    return background.convert("RGB")


def load_rgb(root: Path, object_name: str, view_id: int, thumb: int) -> Image.Image:
    return composite_white(load_rgba(root, object_name, view_id, thumb))


def diff_image(gt_rgba: Image.Image, pred_rgba: Image.Image, gain: float = 4.0) -> Image.Image:
    gt_rgb = np.asarray(composite_white(gt_rgba)).astype(np.float32)
    pred_rgb = np.asarray(composite_white(pred_rgba)).astype(np.float32)
    gt_alpha = np.asarray(gt_rgba.getchannel("A")) > 0
    pred_alpha = np.asarray(pred_rgba.getchannel("A")) > 0
    mask = gt_alpha | pred_alpha

    error = np.abs(pred_rgb - gt_rgb).mean(axis=2) / 255.0
    heat = np.ones((*error.shape, 3), dtype=np.float32) * 238.0
    scaled = np.clip(error * gain, 0.0, 1.0)
    heat[..., 0] = 255.0
    heat[..., 1] = 255.0 * (1.0 - 0.70 * scaled)
    heat[..., 2] = 255.0 * (1.0 - scaled)
    heat[~mask] = np.array([238.0, 240.0, 243.0], dtype=np.float32)
    return Image.fromarray(np.clip(heat, 0, 255).astype(np.uint8), mode="RGB")


def mae(gt: Image.Image, pred: Image.Image) -> float:
    gt_arr = np.asarray(gt).astype(np.float32)
    pred_arr = np.asarray(pred).astype(np.float32)
    return float(np.abs(pred_arr - gt_arr).mean() / 255.0)


def draw_centered(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], text: str, font: ImageFont.ImageFont, fill=(20, 20, 20)) -> None:
    left, top, right, bottom = box
    bbox = draw.multiline_textbbox((0, 0), text, font=font, spacing=2, align="center")
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    x = left + (right - left - width) / 2
    y = top + (bottom - top - height) / 2
    draw.multiline_text((x, y), text, font=font, fill=fill, spacing=2, align="center")


def wrap_label(text: str, width: int = 28, max_lines: int = 3) -> str:
    parts = text.replace("_", " ")
    lines = textwrap.wrap(parts, width=width)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1].rstrip(".") + "..."
    return "\n".join(lines)


def make_grid(
    out_path: Path,
    title: str,
    objects: list[str],
    views: list[int],
    gt_root: Path,
    sets: list[RenderSet],
    thumb: int,
    selected_objects: set[str],
) -> list[dict[str, object]]:
    label_w = 260
    pad = 14
    cell_w = thumb + pad
    image_h = thumb
    title_h = 52
    header_h = 54
    row_h = image_h + 28
    cols = [render_set.label for render_set in sets] + ["Router\nabs diff heat x4"]
    rows = [(object_name, view_id) for object_name in objects for view_id in views]
    width = label_w + len(cols) * cell_w + pad
    height = title_h + header_h + len(rows) * row_h + pad

    canvas = Image.new("RGB", (width, height), (247, 248, 250))
    draw = ImageDraw.Draw(canvas)
    title_font = find_font(20)
    header_font = find_font(13)
    label_font = find_font(12)
    small_font = find_font(11)

    draw.rectangle((0, 0, width, title_h), fill=(31, 35, 42))
    draw.text((pad, 14), title, font=title_font, fill=(255, 255, 255))
    draw.text((pad, title_h + 18), "object / view", font=header_font, fill=(25, 30, 38))
    for col_idx, col in enumerate(cols):
        x0 = label_w + col_idx * cell_w
        draw_centered(draw, (x0, title_h, x0 + thumb, title_h + header_h), col, header_font)

    manifest_rows: list[dict[str, object]] = []
    for row_idx, (object_name, view_id) in enumerate(rows):
        y0 = title_h + header_h + row_idx * row_h
        if row_idx % 2 == 0:
            draw.rectangle((0, y0, width, y0 + row_h), fill=(255, 255, 255))
        tag = "PC expert" if object_name in selected_objects else "atlas route"
        row_label = f"{wrap_label(object_name)}\nview {view_id:03d} / {tag}"
        draw.multiline_text((pad, y0 + 14), row_label, font=label_font, fill=(32, 36, 44), spacing=2)

        gt_rgba = load_rgba(gt_root, object_name, view_id, thumb)
        gt = composite_white(gt_rgba)
        router_rgba = None
        row_metrics = {
            "object_name": object_name,
            "view_id": f"{view_id:03d}",
            "route": tag,
        }
        for col_idx, render_set in enumerate(sets):
            x0 = label_w + col_idx * cell_w
            try:
                if render_set.label == "GT":
                    image = gt
                else:
                    rgba = load_rgba(render_set.root, object_name, view_id, thumb)
                    image = composite_white(rgba)
            except FileNotFoundError as exc:
                image = Image.new("RGB", (thumb, thumb), (230, 232, 235))
                draw_centered(draw, (x0, y0 + 12, x0 + thumb, y0 + 12 + thumb), "missing", header_font, fill=(130, 35, 35))
                row_metrics[f"{render_set.label}_mae"] = ""
                print(f"[warn] {exc}")
                continue
            if render_set.label == "168 router":
                router_rgba = rgba
            if render_set.label != "GT":
                row_metrics[f"{render_set.label}_mae"] = f"{mae(gt, image):.6f}"
            canvas.paste(image, (x0, y0 + 12))

        diff_col = len(sets)
        x0 = label_w + diff_col * cell_w
        if router_rgba is not None:
            canvas.paste(diff_image(gt_rgba, router_rgba), (x0, y0 + 12))
        else:
            draw_centered(draw, (x0, y0 + 12, x0 + thumb, y0 + 12 + thumb), "missing", header_font, fill=(130, 35, 35))
        draw.text((label_w, y0 + row_h - 14), "MAE vs GT is written to visualization_manifest.csv", font=small_font, fill=(115, 120, 128))
        manifest_rows.append(row_metrics)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return manifest_rows


def write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    fields = [
        "grid",
        "object_name",
        "view_id",
        "route",
        "r168 writegate_mae",
        "167 atlasBake_mae",
        "166 PC expert_mae",
        "168 router_mae",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="output/10_大狠劲视觉补图/168_NoGTVertexRouterFull54/visualizations")
    parser.add_argument("--gt-root", default=str(DEFAULT_GT_ROOT))
    parser.add_argument("--r168-root", default=str(DEFAULT_R168_ROOT))
    parser.add_argument("--atlas-root", default=str(DEFAULT_ATLAS_ROOT))
    parser.add_argument("--pc-root", default=str(DEFAULT_PC_ROOT))
    parser.add_argument("--router-root", default=str(DEFAULT_ROUTER_ROOT))
    parser.add_argument("--views", nargs="+", type=int, default=[1, 5, 10, 15])
    parser.add_argument("--thumb", type=int, default=144)
    parser.add_argument("--selected-objects", nargs="+", default=SELECTED_PC_OBJECTS)
    parser.add_argument("--nonselected-objects", nargs="+", default=NONSELECTED_OBJECTS)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    gt_root = Path(args.gt_root)
    sets = [
        RenderSet("GT", gt_root),
        RenderSet("r168 writegate", Path(args.r168_root)),
        RenderSet("167 atlasBake", Path(args.atlas_root)),
        RenderSet("166 PC expert", Path(args.pc_root)),
        RenderSet("168 router", Path(args.router_root)),
    ]
    selected = set(args.selected_objects)
    manifest_rows: list[dict[str, object]] = []

    selected_grid = out_dir / "router_selected_pc_experts_views_001_005_010_015.png"
    rows = make_grid(
        selected_grid,
        "168 no-GT router: selected PC-expert objects",
        list(args.selected_objects),
        list(args.views),
        gt_root,
        sets,
        args.thumb,
        selected,
    )
    for row in rows:
        row["grid"] = selected_grid.name
    manifest_rows.extend(rows)

    nonselected_grid = out_dir / "router_conservative_nonselected_views_001_005_010_015.png"
    rows = make_grid(
        nonselected_grid,
        "168 no-GT router: conservative non-selected objects",
        list(args.nonselected_objects),
        list(args.views),
        gt_root,
        sets,
        args.thumb,
        selected,
    )
    for row in rows:
        row["grid"] = nonselected_grid.name
    manifest_rows.extend(rows)

    for object_name in args.selected_objects:
        object_grid = out_dir / f"{object_name}_official_render_grid.png"
        rows = make_grid(
            object_grid,
            f"168 no-GT router detail: {object_name}",
            [object_name],
            list(args.views),
            gt_root,
            sets,
            max(args.thumb, 184),
            selected,
        )
        for row in rows:
            row["grid"] = object_grid.name
        manifest_rows.extend(rows)

    manifest = out_dir / "visualization_manifest.csv"
    write_manifest(manifest, manifest_rows)
    print(f"[done] wrote {selected_grid}")
    print(f"[done] wrote {nonselected_grid}")
    print(f"[done] wrote {len(args.selected_objects)} per-object grids")
    print(f"[done] wrote {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
