#!/usr/bin/env python3
"""Official paper figures for Point-Anchored Surface Texturing.

Hard rule: no internal experiment IDs in titles, column labels, footnotes, or
output filenames. IDs may appear only in this script's data paths.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "output/10_大狠劲视觉补图"
GT = ROOT / "datasets/google_scanned_objects/rendered_imgs_vflip_false"
OUT_DEFAULT = ROOT / "docs/paper/figures"

# Data paths (internal). Labels on the canvas must not mention these IDs.
ROOT_PD = EXP / "167_VertexColorFusionFull54/full54_atlasBake_wedge_sub2_a000/rendered_imgs"
ROOT_SS = EXP / "161_ScreenSplatFull54MipmapOfficial/official_eval_full54_screen_splat_288_bicubic/rendered_imgs"
ROOT_SG = EXP / "185_SurfaceGatherFull54/official_eval/rendered_imgs"
ROOT_OURS = EXP / "195_PAGather/conflict_anchor/official_eval/rendered_imgs"
ROOT_BLEND_D = EXP / "195_PAGather/density/official_eval/rendered_imgs"
ROOT_BLEND_F = EXP / "195_PAGather/fixed/official_eval/rendered_imgs"
ROOT_COS_OFF = EXP / "193_GatherTermAblation/cos_off/official_eval/rendered_imgs"
ROOT_G30 = EXP / "191_InputDensityStudy/multi/render_pc30000/rendered_imgs"
ROOT_G500 = EXP / "191_InputDensityStudy/multi/render_pc500000/rendered_imgs"

ID_RE = re.compile(r"\b(?:16[0-9]|17[0-9]|18[0-9]|19[0-9]|200)\b")


def find_font(size: int) -> ImageFont.ImageFont:
    for name in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        "DejaVuSans.ttf",
        "Arial.ttf",
    ):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def assert_clean(*texts: str, path: Path | None = None) -> None:
    blob = " ".join(texts)
    if path is not None:
        blob += " " + path.name
    hit = ID_RE.search(blob)
    if hit:
        raise SystemExit(f"experiment id {hit.group(0)!r} leaked into official figure ({path})")


def load_rgba(root: Path, object_name: str, view_id: int) -> Image.Image:
    obj = root / "google_scanned_objects" / object_name
    for name in (f"albedo_{view_id:03d}.png", f"color_{view_id:03d}.png"):
        path = obj / name
        if path.exists():
            return Image.open(path).convert("RGBA")
    raise FileNotFoundError(f"missing render for {object_name} view {view_id} in {root}")


def composite_white(image: Image.Image, size: int | None = None) -> Image.Image:
    im = image.convert("RGBA")
    if size is not None:
        im = im.resize((size, size), Image.Resampling.LANCZOS)
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    bg.alpha_composite(im)
    return bg.convert("RGB")


def crop_frac(image: Image.Image, box: tuple[float, float, float, float], out: int) -> Image.Image:
    w, h = image.size
    l, t, r, b = box
    crop = image.crop((int(l * w), int(t * h), int(r * w), int(b * h)))
    return crop.resize((out, out), Image.Resampling.LANCZOS)


def with_zoom_box(image: Image.Image, box: tuple[float, float, float, float], color=(200, 40, 40), width: int = 4) -> Image.Image:
    out = image.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    l, t, r, b = box
    draw.rectangle((int(l * w), int(t * h), int(r * w), int(b * h)), outline=color, width=width)
    return out


def abs_diff(gt: Image.Image, pred: Image.Image, gain: float = 4.0) -> Image.Image:
    gt_rgb = np.asarray(composite_white(gt)).astype(np.float32)
    pred_rgb = np.asarray(composite_white(pred.resize(gt.size, Image.Resampling.LANCZOS))).astype(np.float32)
    gt_a = np.asarray(gt.convert("RGBA").getchannel("A")) > 0
    pred_a = np.asarray(pred.convert("RGBA").resize(gt.size, Image.Resampling.LANCZOS).getchannel("A")) > 0
    mask = gt_a | pred_a
    err = np.abs(pred_rgb - gt_rgb).mean(axis=2) / 255.0
    heat = np.ones((*err.shape, 3), dtype=np.float32) * 238.0
    scaled = np.clip(err * gain, 0.0, 1.0)
    heat[..., 0] = 255.0
    heat[..., 1] = 255.0 * (1.0 - 0.70 * scaled)
    heat[..., 2] = 255.0 * (1.0 - scaled)
    heat[~mask] = np.array([238.0, 240.0, 243.0], dtype=np.float32)
    return Image.fromarray(np.clip(heat, 0, 255).astype(np.uint8), mode="RGB")


def draw_centered(draw: ImageDraw.ImageDraw, box, text: str, font, fill=(20, 20, 20)) -> None:
    l, t, r, b = box
    bbox = draw.multiline_textbbox((0, 0), text, font=font, spacing=2, align="center")
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.multiline_text(
        (l + (r - l - tw) / 2, t + (b - t - th) / 2),
        text, font=font, fill=fill, spacing=2, align="center",
    )


def rounded(draw, box, fill, outline, radius=12, width=2) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def save_clean(canvas: Image.Image, path: Path, *texts: str) -> None:
    assert_clean(*texts, path=path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    print(f"[done] {path}  {canvas.size[0]}x{canvas.size[1]}")


# ---------------------------------------------------------------------------
# Fig 1 — method
# ---------------------------------------------------------------------------

def make_fig1(out_path: Path) -> None:
    width, height = 1600, 920
    pad = 28
    canvas = Image.new("RGB", (width, height), (247, 248, 250))
    draw = ImageDraw.Draw(canvas)
    title_f = find_font(26)
    box_f = find_font(16)
    small_f = find_font(13)
    tiny_f = find_font(12)

    draw.rectangle((0, 0, width, 56), fill=(32, 36, 42))
    title = "Point-Anchored Surface Texturing"
    draw.text((pad, 14), title, font=title_f, fill=(255, 255, 255))

    stages = [
        ("Input", "colored point cloud\n+ mesh", (70, 78, 90), (226, 228, 232)),
        ("Views", "synchronized\nmulti-view completion", (70, 78, 90), (226, 228, 232)),
        ("Surface-Gather", "texel-wise pull\n+ normal-cosine weights", (46, 110, 168), (230, 242, 255)),
        ("Ours", "point-cloud color\nas conflict referee", (180, 110, 40), (255, 240, 220)),
        ("Output", "UV-textured\nmesh", (56, 120, 72), (230, 250, 232)),
    ]
    n = len(stages)
    gap = 22
    usable = width - 2 * pad - (n - 1) * gap
    box_w = usable // n
    box_h = 92
    y_box = 76
    for i, (tag, body, edge, fill) in enumerate(stages):
        x = pad + i * (box_w + gap)
        rounded(draw, (x, y_box, x + box_w, y_box + box_h), fill=fill, outline=edge, radius=14, width=3)
        draw_centered(draw, (x, y_box + 8, x + box_w, y_box + 34), tag, box_f, fill=edge)
        draw_centered(draw, (x, y_box + 36, x + box_w, y_box + box_h - 8), body, small_f, fill=(40, 44, 52))
        if i < n - 1:
            ax0 = x + box_w + 4
            ax1 = x + box_w + gap - 4
            mid = y_box + box_h // 2
            draw.line((ax0, mid, ax1 - 8, mid), fill=(160, 166, 176), width=3)
            draw.polygon([(ax1, mid), (ax1 - 10, mid - 6), (ax1 - 10, mid + 6)], fill=(160, 166, 176))

    # Mechanism row
    y0 = 196
    draw.text((pad, y0), "How Ours uses the point cloud  (conflict referee, not a color blend)", font=box_f, fill=(32, 36, 42))

    panels = [
        (
            "Disagreement",
            "Two visible views assign different\ncolors to the same surface texel.",
            [(210, 90, 70), (70, 120, 200)],
            ["view A", "view B"],
        ),
        (
            "Surface-Gather",
            "Conflict is measured against the\nweighted mean of the views.",
            [(140, 140, 150)],
            ["view mean"],
        ),
        (
            "Ours",
            "Conflict is measured against the\nkNN point-cloud color. Deviating\nviews are down-weighted.\nPC color is not blended into the texel.",
            [(56, 140, 80)],
            ["PC color"],
        ),
    ]
    p_gap = 24
    p_w = (width - 2 * pad - 2 * p_gap) // 3
    p_h = 520
    for i, (head, body, swatches, slabels) in enumerate(panels):
        x = pad + i * (p_w + p_gap)
        y = y0 + 36
        fill = (255, 240, 220) if i == 2 else (255, 255, 255)
        outline = (180, 110, 40) if i == 2 else (200, 204, 210)
        rounded(draw, (x, y, x + p_w, y + p_h), fill=fill, outline=outline, radius=16, width=3)
        draw_centered(draw, (x, y + 16, x + p_w, y + 52), head, box_f, fill=(32, 36, 42))
        draw.multiline_text((x + 22, y + 60), body, font=small_f, fill=(60, 64, 72), spacing=4)

        cy = y + 210
        cx = x + p_w // 2
        radius = 48
        n_s = len(swatches)
        for j, (col, lab) in enumerate(zip(swatches, slabels)):
            ox = cx + (j - (n_s - 1) / 2) * 120
            draw.ellipse((ox - radius, cy - radius, ox + radius, cy + radius), fill=col, outline=(40, 44, 52), width=2)
            draw_centered(draw, (ox - 50, cy + radius + 8, ox + 50, cy + radius + 36), lab, tiny_f, fill=(40, 44, 52))

        if i == 1:
            note = "Blending PC color into the atlas\nloses to Surface-Gather.\nThe gain is arbitration."
            draw.multiline_text((x + 22, y + p_h - 90), note, font=tiny_f, fill=(90, 94, 102), spacing=3)
        if i == 2:
            note = "Referee only: suppress views that\ndisagree with observed PC color."
            draw.multiline_text((x + 22, y + p_h - 70), note, font=tiny_f, fill=(120, 70, 20), spacing=3)

    foot = (
        "Surface-Gather remains the fusion backbone (normal-cosine view weights). "
        "Ours adds a point-cloud conflict referee on top."
    )
    draw.text((pad, height - 36), foot, font=tiny_f, fill=(100, 105, 112))
    save_clean(canvas, out_path, title, foot, *[s[0] + s[1] for s in stages], *[p[0] + p[1] for p in panels])


# ---------------------------------------------------------------------------
# Fig 2 — qualitative
# ---------------------------------------------------------------------------

FIG2_CASES = [
    {
        "object": "Crosley_Alarm_Clock_Vintage_Metal",
        "view": 10,
        "zoom": (0.32, 0.28, 0.68, 0.72),
        "label": "Alarm clock",
        "note": "dial",
    },
    {
        "object": "Tag_Dishtowel_18_x_26",
        "view": 5,
        "zoom": (0.28, 0.22, 0.72, 0.62),
        "label": "Striped towel",
        "note": "weave",
    },
    {
        "object": "Threshold_Porcelain_Teapot_White",
        "view": 5,
        "zoom": (0.30, 0.18, 0.70, 0.58),
        "label": "Porcelain teapot",
        "note": "seams",
    },
]

FIG2_COLS = [
    ("GT", None),
    ("PointDreamer", ROOT_PD),
    ("Screen-Splat", ROOT_SS),
    ("Surface-Gather", ROOT_SG),
    ("Ours", ROOT_OURS),
]


def paste_with_inset(canvas, rgb: Image.Image, zoom: Image.Image, xy: tuple[int, int], inset: int) -> None:
    x, y = xy
    canvas.paste(rgb, (x, y))
    draw = ImageDraw.Draw(canvas)
    # inset at bottom-right of the cell
    ix = x + rgb.size[0] - inset - 6
    iy = y + rgb.size[1] - inset - 6
    canvas.paste(zoom, (ix, iy))
    draw.rectangle((ix - 1, iy - 1, ix + inset, iy + inset), outline=(200, 40, 40), width=2)


def make_fig2(out_path: Path, thumb: int) -> None:
    pad = 16
    label_w = 168
    header_h = 64
    inset = max(96, thumb // 3)
    n_cols = len(FIG2_COLS)
    n_rows = len(FIG2_CASES)
    cell_w = thumb + pad
    row_h = thumb + 20
    width = label_w + n_cols * cell_w + pad
    height = 52 + header_h + n_rows * row_h + 40
    canvas = Image.new("RGB", (width, height), (247, 248, 250))
    draw = ImageDraw.Draw(canvas)
    title_f = find_font(20)
    header_f = find_font(14)
    label_f = find_font(13)
    foot_f = find_font(12)

    title = "Qualitative comparison  (UV protocol)"
    draw.rectangle((0, 0, width, 52), fill=(32, 36, 42))
    draw.text((pad, 14), title, font=title_f, fill=(255, 255, 255))

    y = 52
    fills = [(235, 236, 238), (235, 236, 238), (220, 236, 250), (220, 236, 250), (255, 236, 214)]
    draw.text((pad, y + 22), "object", font=header_f, fill=(40, 44, 52))
    for i, ((name, _), fill) in enumerate(zip(FIG2_COLS, fills)):
        x0 = label_w + i * cell_w
        draw.rectangle((x0, y, x0 + thumb, y + header_h - 6), fill=fill)
        draw_centered(draw, (x0, y, x0 + thumb, y + header_h - 6), name, header_f)
    y += header_h

    texts = [title, "object"]
    for row_i, case in enumerate(FIG2_CASES):
        if row_i % 2 == 0:
            draw.rectangle((0, y, width, y + row_h), fill=(255, 255, 255))
        row_lab = f"{case['label']}\n{case['note']}"
        texts.append(row_lab)
        draw.multiline_text((pad, y + 28), row_lab, font=label_f, fill=(35, 38, 45), spacing=4)
        gt = load_rgba(GT, case["object"], case["view"])
        for col, (name, root) in enumerate(FIG2_COLS):
            texts.append(name)
            x0 = label_w + col * cell_w
            src = gt if root is None else load_rgba(root, case["object"], case["view"])
            rgb = with_zoom_box(composite_white(src, thumb), case["zoom"])
            zoom = crop_frac(composite_white(src), case["zoom"], inset)
            paste_with_inset(canvas, rgb, zoom, (x0, y + 8), inset)
            if name == "Ours":
                draw.rectangle((x0 - 1, y + 7, x0 + thumb, y + 8 + thumb), outline=(180, 110, 40), width=2)
            if name == "Surface-Gather":
                draw.rectangle((x0 - 1, y + 7, x0 + thumb, y + 8 + thumb), outline=(46, 110, 168), width=2)
        y += row_h

    foot = "Red inset = zoom.  Ours FID 40.19  ·  Surface-Gather 40.82  ·  Screen-Splat 65.23"
    draw.text((pad, height - 28), foot, font=foot_f, fill=(100, 105, 112))
    texts.append(foot)
    save_clean(canvas, out_path, *texts)


# ---------------------------------------------------------------------------
# Fig 3 — ablation
# ---------------------------------------------------------------------------

FIG3_CASES = [
    {
        "object": "Threshold_Bead_Cereal_Bowl_White",
        "view": 1,
        "zoom": (0.25, 0.20, 0.75, 0.70),
        "label": "Bead bowl",
    },
    {
        "object": "Top_Paw_Dog_Bowl_Blue_Paw_Bone_Ceramic_25_fl_oz_total",
        "view": 1,
        "zoom": (0.22, 0.18, 0.78, 0.72),
        "label": "Dog bowl",
    },
    {
        "object": "Threshold_Porcelain_Spoon_Rest_White",
        "view": 5,
        "zoom": (0.28, 0.22, 0.72, 0.68),
        "label": "Spoon rest",
    },
]

FIG3_COLS = [
    ("Surface-Gather", ROOT_SG),
    ("Ours", ROOT_OURS),
    ("PC blend\n(density)", ROOT_BLEND_D),
    ("PC blend\n(fixed)", ROOT_BLEND_F),
]


def make_fig3(out_path: Path, thumb: int) -> None:
    pad = 16
    label_w = 150
    header_h = 70
    inset = max(88, thumb // 3)
    n_cols = len(FIG3_COLS) + 1  # + abs-diff of Ours
    n_rows = len(FIG3_CASES)
    cell_w = thumb + pad
    row_h = thumb + 18
    width = label_w + n_cols * cell_w + pad
    height = 52 + header_h + n_rows * row_h + 44
    canvas = Image.new("RGB", (width, height), (247, 248, 250))
    draw = ImageDraw.Draw(canvas)
    title_f = find_font(20)
    header_f = find_font(13)
    label_f = find_font(13)
    foot_f = find_font(12)

    title = "Ablation: conflict referee vs blending point-cloud color"
    draw.rectangle((0, 0, width, 52), fill=(32, 36, 42))
    draw.text((pad, 14), title, font=title_f, fill=(255, 255, 255))

    headers = [c[0] for c in FIG3_COLS] + ["abs diff\n(Ours)"]
    fills = [(220, 236, 250), (255, 236, 214), (235, 236, 238), (235, 236, 238), (252, 232, 232)]
    y = 52
    draw.text((pad, y + 24), "object", font=header_f, fill=(40, 44, 52))
    for i, (name, fill) in enumerate(zip(headers, fills)):
        x0 = label_w + i * cell_w
        draw.rectangle((x0, y, x0 + thumb, y + header_h - 6), fill=fill)
        draw_centered(draw, (x0, y, x0 + thumb, y + header_h - 6), name, header_f)
    y += header_h

    texts = [title, "object", *headers]
    for row_i, case in enumerate(FIG3_CASES):
        if row_i % 2 == 0:
            draw.rectangle((0, y, width, y + row_h), fill=(255, 255, 255))
        texts.append(case["label"])
        draw.multiline_text((pad, y + 36), case["label"], font=label_f, fill=(35, 38, 45), spacing=3)
        gt = load_rgba(GT, case["object"], case["view"])
        ours = None
        for col, (name, root) in enumerate(FIG3_COLS):
            x0 = label_w + col * cell_w
            src = load_rgba(root, case["object"], case["view"])
            if name == "Ours":
                ours = src
            rgb = with_zoom_box(composite_white(src, thumb), case["zoom"])
            zoom = crop_frac(composite_white(src), case["zoom"], inset)
            paste_with_inset(canvas, rgb, zoom, (x0, y + 8), inset)
            if name == "Ours":
                draw.rectangle((x0 - 1, y + 7, x0 + thumb, y + 8 + thumb), outline=(180, 110, 40), width=2)
        # abs-diff of Ours vs GT
        x0 = label_w + len(FIG3_COLS) * cell_w
        heat = abs_diff(gt, ours).resize((thumb, thumb), Image.Resampling.LANCZOS)
        heat = with_zoom_box(heat, case["zoom"])
        hz = crop_frac(abs_diff(gt, ours), case["zoom"], inset)
        paste_with_inset(canvas, heat, hz, (x0, y + 8), inset)
        y += row_h

    foot = (
        "PC color blend (density-driven or fixed) is weaker than Surface-Gather. "
        "Ours only uses the point cloud as a conflict referee."
    )
    draw.text((pad, height - 30), foot, font=foot_f, fill=(100, 105, 112))
    texts.append(foot)
    save_clean(canvas, out_path, *texts)


# ---------------------------------------------------------------------------
# Fig 4 — density
# ---------------------------------------------------------------------------

FIG4_CASES = [
    {
        "object": "Crosley_Alarm_Clock_Vintage_Metal",
        "view": 10,
        "zoom": (0.32, 0.28, 0.68, 0.72),
        "label": "Alarm clock",
        "note": "glyphs",
    },
    {
        "object": "Tag_Dishtowel_18_x_26",
        "view": 5,
        "zoom": (0.28, 0.22, 0.72, 0.62),
        "label": "Striped towel",
        "note": "weave",
    },
    {
        "object": "Threshold_Porcelain_Teapot_White",
        "view": 5,
        "zoom": (0.30, 0.18, 0.70, 0.58),
        "label": "Porcelain teapot",
        "note": "smooth",
    },
]

FIG4_COLS = [
    ("GT", None),
    ("Gather 30k\n(no diffusion)", ROOT_G30),
    ("Gather 500k\n(no diffusion)", ROOT_G500),
    ("Ours", ROOT_OURS),
]


def make_fig4(out_path: Path, thumb: int) -> None:
    pad = 16
    label_w = 168
    header_h = 70
    band_h = 108
    inset = max(88, thumb // 3)
    n_cols = len(FIG4_COLS)
    n_rows = len(FIG4_CASES)
    cell_w = thumb + pad
    row_h = thumb + 18
    width = label_w + n_cols * cell_w + pad
    height = band_h + header_h + n_rows * row_h + 44
    canvas = Image.new("RGB", (width, height), (247, 248, 250))
    draw = ImageDraw.Draw(canvas)
    title_f = find_font(20)
    header_f = find_font(13)
    label_f = find_font(13)
    small_f = find_font(12)

    band = (
        "Residual blur is an input-sampling bound. Same fusion, no generative model: "
        "30k input has 0.24 points per covered pixel (no legible dial glyph); "
        "500k is analysis only, outside the benchmark budget."
    )
    title = "Input density  (analysis, not a benchmark claim)"
    draw.rectangle((0, 0, width, band_h), fill=(32, 36, 42))
    draw.text((pad, 12), title, font=title_f, fill=(255, 255, 255))
    draw.multiline_text((pad, 48), band, font=small_f, fill=(196, 202, 212), spacing=3)

    y = band_h
    fills = [(235, 236, 238), (220, 236, 250), (220, 236, 250), (255, 236, 214)]
    draw.text((pad, y + 24), "object", font=header_f, fill=(40, 44, 52))
    for i, ((name, _), fill) in enumerate(zip(FIG4_COLS, fills)):
        x0 = label_w + i * cell_w
        draw.rectangle((x0, y, x0 + thumb, y + header_h - 6), fill=fill)
        draw_centered(draw, (x0, y, x0 + thumb, y + header_h - 6), name, header_f)
    y += header_h

    texts = [title, band, "object"]
    for row_i, case in enumerate(FIG4_CASES):
        if row_i % 2 == 0:
            draw.rectangle((0, y, width, y + row_h), fill=(255, 255, 255))
        row_lab = f"{case['label']}\n{case['note']}"
        texts.append(row_lab)
        draw.multiline_text((pad, y + 28), row_lab, font=label_f, fill=(35, 38, 45), spacing=4)
        for col, (name, root) in enumerate(FIG4_COLS):
            texts.append(name)
            x0 = label_w + col * cell_w
            src = load_rgba(GT if root is None else root, case["object"], case["view"])
            rgb = with_zoom_box(composite_white(src, thumb), case["zoom"])
            zoom = crop_frac(composite_white(src), case["zoom"], inset)
            paste_with_inset(canvas, rgb, zoom, (x0, y + 8), inset)
            if name == "Ours":
                draw.rectangle((x0 - 1, y + 7, x0 + thumb, y + 8 + thumb), outline=(180, 110, 40), width=2)
            if "Gather" in name:
                draw.rectangle((x0 - 1, y + 7, x0 + thumb, y + 8 + thumb), outline=(46, 110, 168), width=2)
        y += row_h

    foot = "Blue = Gather with nearest hole-fill only (geometry fixed). Orange = Ours at the 30k benchmark budget."
    draw.text((pad, height - 30), foot, font=small_f, fill=(100, 105, 112))
    texts.append(foot)
    save_clean(canvas, out_path, *texts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(OUT_DEFAULT))
    parser.add_argument("--thumb", type=int, default=280)
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    make_fig1(out / "fig1_method.png")
    make_fig2(out / "fig2_qualitative.png", args.thumb)
    make_fig3(out / "fig3_ablation.png", max(240, args.thumb - 20))
    make_fig4(out / "fig4_density.png", args.thumb)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
