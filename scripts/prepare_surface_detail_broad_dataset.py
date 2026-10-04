#!/usr/bin/env python3
"""Freeze 33 audited training caches and all nine validation objects.

Existing P1 object directories are linked, never rewritten. Only the five
previously uncached validation objects are exported in the new dataset root.
Test membership is read from the split protocol, but no test asset is opened.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
VIEWS = [0, 4, 9, 14, 2, 5]
TRAIN_VIEWS = [0, 4, 9, 14]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def identity_chain(entry, manifest):
    """Compare the complete correct-object 180 bundle with the saved 195 inputs."""
    name = entry["object"]
    run = Path(entry["files"]["geometry"]["path"]).parent.parent
    original = ROOT / "output/10_大狠劲视觉补图/180_SyncDDNMFull54/sync_ddnm_full54" / f"{name}_sync_ddnm_full54"
    expected_run = name + "_195_pa_gather_conflict_anchor"
    errors = []
    if run.name != expected_run:
        errors.append("195 exact run identity mismatch")
    if Path(entry["files"]["gt_mesh"]["path"]).parent.parent.name != name:
        errors.append("GT exact object directory mismatch")
    files = {
        "point_cloud": (original / "input_pc.ply", run / "input_pc.ply"),
        "untextured_geometry": (
            original / "geo" / f"{name}_sync_ddnm_full54_untextured/models/model_normalized.obj",
            run / "geo" / f"{expected_run}_untextured/models/model_normalized.obj"),
        "uv_cache": (original / "geo/xatlas_1024.pth", run / "geo/xatlas_1024.pth"),
    }
    for view in range(8):
        files[f"source_view_{view}"] = (original / f"others/{view}_inpainted.png", run / f"others/{view}_inpainted.png")
    comparison = {}
    for role, (left, right) in files.items():
        if not left.is_file() or not right.is_file():
            errors.append("missing identity asset: " + role)
            comparison[role] = {"original": str(left), "current": str(right), "equal": False}
            continue
        a, b = sha(left), sha(right)
        comparison[role] = {"original": str(left), "current": str(right), "original_sha256": a, "current_sha256": b, "equal": a == b}
        if a != b:
            errors.append("180/195 identity mismatch: " + role)
    # Export fingerprints historically contained GT OBJ only. Freeze every file
    # within this exact GT object's directory, including material and texture.
    gt_directory = Path(entry["files"]["gt_mesh"]["path"]).parent.parent
    gt_hashes = {str(p): sha(p) for p in sorted(gt_directory.rglob("*")) if p.is_file()}
    return {"passed": not errors, "errors": errors, "comparisons": comparison,
            "gt_object_dependencies_sha256": gt_hashes,
            "pc_transform_max_error": manifest["normalization"]["pc_transform_max_error"],
            "limits": "Bundle identity agreement is separate from reconstruction quality; view geometry QA remains required."}


def audit_validation(directory, manifest):
    import torch
    from pointdreamer.surface_detail_sampling import sample_atlas
    errors, views = [], []
    data = torch.load(directory / "input/object.pt", map_location="cpu", weights_only=False)
    if data["base_atlas"].shape != (3, 2048, 2048) or data["source"].shape != (8, 8, 256, 256):
        errors.append("bad input dimensions")
    for key in ["base_atlas", "source", "points_xyz", "points_rgb"]:
        if not torch.isfinite(data[key]).all():
            errors.append("nonfinite input " + key)
    for view in VIEWS:
        g = torch.load(directory / f"geometry_cache/view_{view:03d}.pt", map_location="cpu", weights_only=False)
        label = torch.load(directory / f"labels_eval/view_{view:03d}.pt", map_location="cpu", weights_only=False)
        for key in ["uv", "reference", "source_grid", "position", "depth"]:
            if not torch.isfinite(g[key]).all():
                errors.append(f"view {view}: nonfinite {key}")
        if not torch.isfinite(label["target"]).all():
            errors.append(f"view {view}: nonfinite GT")
        fraction = float(label["valid"].sum() / g["mask"].sum().clamp_min(1))
        if bool(label["accepted"]) != (fraction >= .5):
            errors.append(f"view {view}: inconsistent accepted threshold")
        sampled = sample_atlas(data["base_atlas"][None], g["uv"][None], g["mask"][None], background=(0, 0, 0), wrap_uv=True)[0]
        error = float((sampled - g["base_rgb"]).abs().max())
        if error > 1e-6:
            errors.append(f"view {view}: legacy sampling roundtrip {error}")
        views.append({"view_id": view, "label_directory": "labels_eval", "accepted": bool(label["accepted"]),
                      "reliable_foreground_fraction": fraction, "roundtrip_max_abs_error": error,
                      "foreground_pixels": int(g["mask"].sum()),
                      "source_coverage": float((g["source_valid"].bool().any(0) & g["mask"].bool()).sum() / g["mask"].sum().clamp_min(1))})
        del g, label, sampled
    return views, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=ROOT / "docs/experiments/surface_detail_split_v1.json")
    parser.add_argument("--split-audit", type=Path, default=ROOT / "docs/experiments/surface_detail_split_audit_v1/audit.json")
    parser.add_argument("--reuse-root", type=Path, default=ROOT / "datasets/surface_detail_v1_p1")
    parser.add_argument("--out-root", type=Path, default=ROOT / "datasets/surface_detail_v1_broad_v1")
    parser.add_argument("--skip-export", action="store_true", help="Re-audit an already completed new cache; never modifies object files")
    args = parser.parse_args()
    os.chdir(ROOT)
    started = time.time()
    split, split_audit = read(args.split), read(args.split_audit)
    old_qa_path = args.reuse_root / "cache_qa.json"
    old_eligible_path = args.reuse_root / "eligible_training_objects.json"
    old_qa, old_eligible = read(old_qa_path), read(old_eligible_path)
    source_records = {row["object"]: row for row in old_qa["objects"]}
    split_sha = sha(args.split)
    if not (old_qa["passed"] and split_audit["decision"]["can_proceed_p1"]):
        raise RuntimeError("A successful existing split and P1 cache audit is required")
    if any(item["split_sha256"] != split_sha for item in [split_audit, old_qa, old_eligible]):
        raise RuntimeError("Existing protocol fingerprint mismatch")
    if old_eligible["cache_qa_sha256"] != sha(old_qa_path):
        raise RuntimeError("Existing eligible list does not identify the current P1 audit")
    train, validation = old_eligible["train"], split["validation"]
    names = train + validation
    if len(train) != 33 or len(validation) != 9 or len(set(names)) != 42:
        raise RuntimeError("This frozen version requires exactly 33 train and 9 validation objects")
    if set(names) & set(split["test"]) or not set(train) <= set(split["train"]):
        raise RuntimeError("Frozen split membership violation")
    entries = {row["object"]: row for row in split["objects"] if row["object"] in names}
    reused = train + [name for name in validation if name in old_eligible["validation"]]
    new = [name for name in validation if name not in reused]
    protected = {str(p): sha(p) for p in [args.split, args.split_audit, old_qa_path, old_eligible_path]}
    args.out_root.mkdir(parents=True, exist_ok=True)
    if args.out_root.resolve() == args.reuse_root.resolve():
        raise RuntimeError("Broad output must be separate from the existing P1 cache")
    marker = args.out_root / "broad_protocol.json"
    protocol = {"schema_version": 1, "train": train, "validation": validation,
                "original_pilot_validation": old_eligible["validation"], "excluded_train_objects": old_eligible["excluded"],
                "view_ids": VIEWS, "train_view_ids": TRAIN_VIEWS, "resolution": 1024, "atlas_resolution": 2048,
                "stage": "p1", "split_sha256": split_sha, "reuse_root": str(args.reuse_root),
                "reused_objects": reused, "new_validation_objects": new,
                "full54_not_pristine_external_test": True, "test_assets_read": False}
    if marker.exists() and read(marker) != protocol:
        raise RuntimeError("Refusing to alter an existing broad dataset protocol")
    write(marker, protocol)
    for name in reused:
        source, target = args.reuse_root / name, args.out_root / name
        if target.exists() or target.is_symlink():
            if not target.is_symlink() or target.resolve() != source.resolve():
                raise RuntimeError("Refusing to replace cache path " + str(target))
        else:
            target.symlink_to(source.resolve(), target_is_directory=True)
    print(f"[reuse] {len(reused)} existing object directories linked without copying or writing source tensors", flush=True)
    if not args.skip_export:
        if shutil.disk_usage(args.out_root).free < (len(new) * 1.6 + 20) * 2**30:
            raise RuntimeError("Insufficient disk headroom for new validation caches")
        for name in new:
            if (args.out_root / name).is_symlink():
                raise RuntimeError("Exporter may not write through an object-directory symlink")
        command = [sys.executable, str(ROOT / "scripts/export_surface_detail_dataset.py"),
                   "--split", str(args.split), "--out-root", str(args.out_root), "--objects", *new,
                   "--stage", "p1", "--view-ids", *map(str, VIEWS), "--train-view-ids", *map(str, TRAIN_VIEWS),
                   "--res", "1024", "--atlas-res", "2048"]
        write(args.out_root / "export_command.json", {"argv": command, "objects": new})
        subprocess.run(command, check=True, cwd=ROOT)
        print("[GPU_EXPORT_COMPLETE] Starting CPU-only data audit", flush=True)
    import torch
    torch.set_num_threads(4)
    errors, reports = [], []
    actual = {p.name for p in args.out_root.iterdir() if p.is_dir()}
    if actual != set(names):
        errors.append("Dataset directories differ from the frozen 42 object identities")
    for index, name in enumerate(names):
        directory = args.out_root / name
        manifest = read(directory / "manifest.json")
        per_errors = []
        if not manifest.get("complete") or manifest["split_sha256"] != split_sha:
            per_errors.append("Incomplete or wrong split object manifest")
        if manifest["object"] != name or manifest["split"] != entries[name]["split"]:
            per_errors.append("Object manifest identity/split mismatch")
        if set(manifest["view_ids"]) != set(VIEWS) or manifest.get("label_role_stage") != "p1":
            per_errors.append("Wrong view or label role protocol")
        if manifest["resolution"] != 1024 or manifest["atlas_resolution"] != 2048:
            per_errors.append("Wrong resolution")
        expected_train = {f"view_{v:03d}.pt" for v in TRAIN_VIEWS} if name in train else set()
        expected_eval = {f"view_{v:03d}.pt" for v in VIEWS} - expected_train
        if {p.name for p in (directory / "labels_train").glob("view_*.pt")} != expected_train:
            per_errors.append("Training label role violation")
        if {p.name for p in (directory / "labels_eval").glob("view_*.pt")} != expected_eval:
            per_errors.append("Evaluation label role violation")
        fingerprints = {}
        for role, info in manifest["input_fingerprints"].items():
            actual_sha = sha(info["path"])
            fingerprints[role] = {"path": info["path"], "sha256": actual_sha}
            if actual_sha != info["sha256"]:
                per_errors.append("Changed raw input " + role)
        normalization = manifest["normalization"]
        if sha(normalization["raw_pc"]) != normalization["raw_pc_sha256"]:
            per_errors.append("Original input point cloud changed")
        tensor_hashes = {str(p.relative_to(directory)): sha(p) for p in sorted(directory.rglob("*.pt"))}
        if len(tensor_hashes) != 14:
            per_errors.append(f"Expected 14 tensors, found {len(tensor_hashes)}")
        if name in reused:
            old = source_records[name]
            if tensor_hashes != old["tensor_sha256"] or sha(directory / "manifest.json") != old["manifest_sha256"]:
                per_errors.append("Previously audited source cache changed")
        if name in validation:
            views, view_errors = audit_validation(directory, manifest)
            per_errors.extend(view_errors)
            identity = identity_chain(entries[name], manifest)
            per_errors.extend(identity["errors"])
        else:
            views = source_records[name]["views"]
            identity = {"passed": True, "basis": "Unchanged tensors/manifests from completed P1 audit and previously reviewed identity exclusions"}
        accepted_train = [v["view_id"] for v in views if v["accepted"] and v["view_id"] in TRAIN_VIEWS] if name in train else []
        if name in train and len(accepted_train) < 2:
            per_errors.append("Training object no longer meets accepted distinct-camera eligibility")
        accepted_eval = [v["view_id"] for v in views if v["accepted"] and v["view_id"] in (VIEWS if name in validation else [2, 5])]
        reports.append({"object": name, "split": entries[name]["split"], "passed": not per_errors,
                        "errors": per_errors, "manifest_sha256": sha(directory / "manifest.json"),
                        "tensor_sha256": tensor_hashes, "raw_input_fingerprints": fingerprints,
                        "views": views, "accepted_train_view_ids": accepted_train,
                        "accepted_eval_view_ids": accepted_eval,
                        "eligible_for_distinct_camera_training": name in train and len(accepted_train) >= 2,
                        "reused_unchanged": name in reused, "identity_qa": identity})
        errors.extend([name + ": " + error for error in per_errors])
        print(f"[qa] {index + 1}/42 {name}: train={accepted_train} eval={accepted_eval} errors={per_errors}", flush=True)
    for path, before in protected.items():
        if sha(path) != before:
            errors.append("Protected old protocol file changed: " + path)
    qa = {"passed": not errors, "errors": errors, "dataset": str(args.out_root), "split_sha256": split_sha,
          "audit_script_sha256": sha(__file__), "elapsed_seconds": time.time() - started,
          "object_count": len(reports), "tensor_file_count": sum(len(x["tensor_sha256"]) for x in reports),
          "objects": reports, "eligible_train_objects": train, "validation_objects": validation,
          "pilot_validation_objects": old_eligible["validation"], "excluded_train_objects": old_eligible["excluded"],
          "rejected_views": [{"object": r["object"], "split": r["split"], **v} for r in reports for v in r["views"] if not v["accepted"]],
          "original_cache_unchanged": not any("changed" in error.lower() for error in errors),
          "protected_protocol_sha256": protected, "test_assets_read": False,
          "notes": ["All 9 validation objects retained, including rejected views; accepted geometry masks remain the existing >=50% rule.",
                    "Training cache tensor hashes rechecked against prior full tensor QA; all validation tensors reloaded and sampling/geometry acceptance checked.",
                    "Legacy sampling roundtrip is internal compatibility QA; standard OBJ viewer export requires the separately fixed v convention.",
                    "The 54 original objects were used historically; this is a development validation protocol, not a pristine external test."]}
    qa_path = args.out_root / "cache_qa.json"
    write(qa_path, qa)
    write(args.out_root / "eligible_training_objects.json", {"split_sha256": split_sha, "cache_qa_sha256": sha(qa_path),
                                                            "train": train, "excluded": old_eligible["excluded"], "validation": validation})
    frozen = {"complete": not errors, "train": train, "validation": validation, "dataset": str(args.out_root),
              "schema_version": 1, "protocol_path": str(marker), "protocol_sha256": sha(marker),
              "cache_qa_path": str(qa_path), "cache_qa_sha256": sha(qa_path),
              "eligible_training_objects_sha256": sha(args.out_root / "eligible_training_objects.json"),
              "preparation_script_sha256": sha(__file__), "exporter_sha256": sha(ROOT / "scripts/export_surface_detail_dataset.py"),
              "split_sha256": split_sha, "source_cache_qa_sha256": protected[str(old_qa_path)],
              "counts": dict(Counter(r["split"] for r in reports)), "test_assets_read": False}
    write(args.out_root / "frozen_manifest.json", frozen)
    rows = ["# Broad surface-detail dataset QA", "", f"Passed: **{not errors}**. Frozen 33 train + complete 9 validation; 588 tensor files.",
            "", "Existing 37 object caches are linked and verified byte-for-byte. Only five validation caches are newly exported. All validation labels live in `labels_eval`; no test assets were opened.",
            "", "| Validation object | Accepted / requested evaluation views | Rejected view IDs | Minimum reliable foreground |", "|---|---:|---|---:|"]
    for r in reports:
        if r["split"] == "validation":
            rows.append(f"| {r['object']} | {len(r['accepted_eval_view_ids'])} / 6 | {','.join(str(v['view_id']) for v in r['views'] if not v['accepted']) or 'none'} | {min(v['reliable_foreground_fraction'] for v in r['views']):.4f} |")
    rows.extend(["", "Training-camera count for every validation object is zero by label role. The four cameras 0/4/9/14 remain evaluation-only for these objects.",
                 "", "QA combines exact 180→195 geometry/UV/eight-source bundle identity, original point-cloud normalization, unchanged source fingerprints, six-view geometry correspondence, finite tensors and internal atlas sampling agreement. It does not claim faithful detail recovery or independently validate the historical rasterizer.",
                 "", "Full machine-readable failures and per-file hashes are in `cache_qa.json`; the immutable protocol and readiness fingerprint are in `broad_protocol.json` and `frozen_manifest.json`."])
    if errors:
        rows.extend(["", "Errors:"] + ["- " + error for error in errors])
    (args.out_root / "README.md").write_text("\n".join(rows) + "\n")
    print("[done] " + json.dumps({"passed": not errors, "errors": errors, "objects": len(reports), "elapsed_seconds": qa["elapsed_seconds"], "manifest": str(args.out_root / "frozen_manifest.json")}), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
