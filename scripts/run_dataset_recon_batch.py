#!/usr/bin/env python3
"""Run PointDreamer reconstruction over a directory with skip/resume support."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import yaml
from munch import Munch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import demo


def load_cfg(path: Path) -> Munch:
    with path.open("r", encoding="utf-8") as f:
        return Munch.fromDict(yaml.safe_load(f))


def is_complete(run_dir: Path) -> bool:
    return (
        (run_dir / "models" / "model_normalized.obj").exists()
        and (run_dir / "models" / "model_normalized.png").exists()
    )


def copy_external_views(views_root: Path, object_name: str, run_dir: Path, view_num: int) -> None:
    src = views_root / object_name / "views"
    if not src.exists():
        raise FileNotFoundError(f"Missing external views for {object_name}: {src}")
    dst = run_dir / "others"
    dst.mkdir(parents=True, exist_ok=True)
    for idx in range(view_num):
        inpainted = src / f"{idx}_inpainted.png"
        if not inpainted.exists():
            raise FileNotFoundError(f"Missing external view: {inpainted}")
        shutil.copy2(inpainted, dst / f"{idx}_inpainted.png")
        confidence = src / f"{idx}_confidence.png"
        if confidence.exists():
            shutil.copy2(confidence, dst / f"{idx}_confidence.png")


def make_viewer_compatible_default(run_dir: Path) -> None:
    """Keep CloudCompare-compatible exports as the default `models/` folder.

    `models_viewerCompat` is useful for this repo's nvdiffrast render helpers,
    but CloudCompare reads the original PointDreamer texture orientation.
    Preserve both variants and keep the original one as `models/`.
    """
    viewer_dir = run_dir / "models_viewerCompat"
    models_dir = run_dir / "models"
    backup_dir = run_dir / "models_internalRenderer"
    if not viewer_dir.exists():
        return
    if models_dir.exists() and not backup_dir.exists():
        models_dir.rename(backup_dir)
    if backup_dir.exists():
        if models_dir.exists():
            shutil.rmtree(models_dir)
        shutil.copytree(backup_dir, models_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch PointDreamer recon with resume support.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--pc-root", required=True)
    parser.add_argument("--external-views-root", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg_file = Path(args.config)
    cfg = load_cfg(cfg_file)
    pc_files = sorted(Path(args.pc_root).glob("*.ply"))
    if args.only:
        wanted = set(args.only)
        pc_files = [p for p in pc_files if p.stem in wanted]
    if args.limit > 0:
        pc_files = pc_files[: args.limit]

    cfg_runtime, inpainter, poco_net, camera_info, logger = demo.prepare(str(cfg_file))
    demo.logger = logger
    output_path = Path(cfg_runtime.output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    suffix = cfg_file.stem
    external_views_root = Path(args.external_views_root) if args.external_views_root else None

    done = 0
    skipped = 0
    failed = []
    for pc_file in tqdm(pc_files):
        object_name = pc_file.stem
        run_name = f"{object_name}_{suffix}"
        run_dir = output_path / run_name
        if is_complete(run_dir) and not args.force:
            if cfg_runtime.get("viewer_compatible_as_default", False):
                make_viewer_compatible_default(run_dir)
            skipped += 1
            continue
        run_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cfg_file, run_dir / "config.yaml")
        if external_views_root is not None:
            copy_external_views(external_views_root, object_name, run_dir, int(cfg_runtime.view_num))
        try:
            logger.info(f"Start Recon {pc_file} -> {run_dir}")
            if poco_net is not None:
                poco_net.to(demo.device)
                poco_net.eval()
            demo.recon_one_textured_mesh(
                cfg_runtime,
                inpainter,
                poco_net,
                camera_info,
                str(pc_file),
                run_name,
            )
            if cfg_runtime.get("viewer_compatible_as_default", False):
                make_viewer_compatible_default(run_dir)
            done += 1
        except Exception as exc:  # keep the batch resumable
            failed.append({"object": object_name, "error": repr(exc)})
            logger.exception(f"Failed Recon {object_name}: {exc}")

    summary = {
        "config": str(cfg_file),
        "pc_root": args.pc_root,
        "output_path": str(output_path),
        "external_views_root": str(external_views_root) if external_views_root else "",
        "num_requested": len(pc_files),
        "done": done,
        "skipped": skipped,
        "failed": failed,
    }
    (output_path / f"batch_summary_{suffix}.yaml").write_text(yaml.safe_dump(summary, allow_unicode=True), encoding="utf-8")
    print(summary)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
