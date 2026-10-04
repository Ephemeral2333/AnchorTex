#!/usr/bin/env python3
"""Read-only audit of broad-study training, evaluation and viewer artifacts.

The default JSON goes to stdout. --out may save a NEW report, never overwrite
one. This script imports no training code and never initializes CUDA. An
unfinished stage is pending, not a successful full-stage verification.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import random
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("M0", "MQ", "MB", "MQB")
VIEWS = {0, 4, 9, 14, 2, 5}
SPRITZ = "Spritz_Easter_Basket_Plastic_Teal"
PAYLOAD = tuple(f"{folder}/model_normalized.{ext}" for folder in ("models", "viewer_models") for ext in ("obj", "mtl", "png"))
METRICS = ("mae", "lpips_crop", "psnr")
TOLERANCE = 1e-7


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def close(a, b):
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= TOLERANCE


def require(condition, message, errors):
    if not condition:
        errors.append(message)


def checked_sha(path, expected, errors, label):
    if not Path(path).is_file():
        errors.append(f"{label}: missing {path}")
        return None
    actual = sha(path)
    require(actual == expected, f"{label}: SHA256 mismatch {path}", errors)
    return actual


def provenance(root, protocol, errors):
    frozen = read(root / "provenance/source_hashes.json")
    for relative, digest in frozen.items():
        checked_sha(ROOT / relative, digest, errors, "current frozen source")
        checked_sha(root / "provenance" / relative, digest, errors, "archived frozen source")
    checked_sha(protocol["manifest"], protocol["manifest_sha256"], errors, "cohort manifest")
    dataset = Path(protocol["dataset"])
    for relative, digest in protocol["dataset_control_sha256"].items():
        checked_sha(dataset / relative, digest, errors, "dataset control")
    qa_path = root / "qa/initialization.json"
    init = read(qa_path)
    files = 0
    for seed, row in init.items():
        require(row.get("source_encoder_exact_all_four") is True, f"seed {seed}: common encoder QA not passed", errors)
        for pair in ("M0_MQ", "MB_MQB"):
            require(row["common_layer_checks"][pair].get("exact") is True, f"seed {seed}: shared layer QA failed for {pair}", errors)
        for variant, digest in row["initial_state_sha256"].items():
            checked_sha(root / "initial_states" / seed / (variant + ".pt"), digest, errors, "frozen initialization")
            files += 1
    return init, {"frozen_source_files": len(frozen), "initialization_qa_sha256": sha(qa_path),
                  "initial_weight_files_verified": files, "dataset_controls_verified": len(protocol["dataset_control_sha256"]),
                  "initialization_scope": "Verify recorded common-layer QA and every initialization payload hash; this does not rerun tensor equality checks."}


def training_prefix(base, step, train, errors):
    path = base / "training/train_log.jsonl"
    expected_step = 1
    records = []
    counts = Counter()
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["step"] > step:
                break
            require(row["step"] == expected_step, f"{path}: missing/duplicate/out-of-order step {expected_step}, got {row['step']}", errors)
            expected_step = row["step"] + 1
            fields = (row["object"], tuple(row["patch_ids"]), row["requested_render_view"], row["render_view"])
            require(len(fields[1]) == 2, f"{path}: step {row['step']} does not contain two patches", errors)
            records.append(fields)
            counts[row["object"]] += 1
    require(len(records) == step and expected_step == step + 1, f"{path}: expected contiguous 1..{step} prefix, found {len(records)} rows", errors)
    require(set(counts) == set(train), f"{path}: training object membership differs", errors)
    if step in (16500, 33000, 66000):
        wanted = step // 33
        require(all(counts[name] == wanted for name in train), f"{path}: updates/object must be {wanted}; got {dict(counts)}", errors)
    encoded = json.dumps(records, separators=(",", ":")).encode()
    return records, {"rows": len(records), "object_update_counts": dict(counts),
                     "sampling_prefix_sha256": hashlib.sha256(encoded).hexdigest(),
                     "compared_fields": ["object", "patch_ids", "requested_render_view", "render_view"]}


def viewer_package(directory, errors):
    qa_path = directory / "viewer_models/viewer_export_qa.json"
    qa = read(qa_path)
    require(qa.get("passed") is True and qa.get("uv_convention") == "standard_obj_v_up", f"{directory}: standard viewer QA failed", errors)
    require(qa.get("material_files_byte_identical") is True, f"{directory}: material-copy QA failed", errors)
    for folder, key in (("models", "source_sha256"), ("viewer_models", "export_sha256")):
        for ext in ("obj", "mtl", "png"):
            name = f"model_normalized.{ext}"
            checked_sha(directory / folder / name, qa[key][name], errors, "viewer payload")
    return {"object": directory.name, "passed_flag": qa.get("passed"), "manifest_sha256": sha(qa_path), "payload_files_verified": 6}


def audit_seeds(root, protocol, step, explicit_seed=None, all_protocol_seeds=False):
    if explicit_seed is not None:
        if explicit_seed not in protocol["seeds"]:
            raise ValueError("Requested seed is outside the frozen three-seed protocol")
        return [explicit_seed]
    if all_protocol_seeds:
        return list(protocol["seeds"])
    primary = protocol["seeds"][0]
    # confirm saves 16.5k/33k checkpoints but evaluates only 66k. Discovering
    # confirmation directories must not make the primary screening incomplete.
    if step in (16500, 33000) or step is None:
        return [primary]
    return [primary] + [seed for seed in protocol["seeds"][1:] if (root/"seeds"/str(seed)).is_dir()]


def object_schedule_check(records, seed, train, block_updates, errors):
    rng = random.Random(seed + 71)
    blocks = []
    while len(blocks) * block_updates < len(records):
        cycle = list(train); rng.shuffle(cycle); blocks.extend(cycle)
    first = next((i + 1 for i, row in enumerate(records) if row[0] != blocks[i // block_updates]), None)
    require(first is None, f"seed {seed}: object log disagrees with frozen shuffle schedule at step {first}", errors)
    return {"seed": seed, "matches_frozen_object_order": first is None, "first_different_step": first}


def native_render_check(directory, validation, scheduled, errors):
    if not scheduled:
        present = [name for name in validation if (directory/name/"external_render_qa/qa.json").is_file()]
        return {"status": "not_scheduled", "required": False,
                "reason": "Frozen confirm evaluates metrics and standard exports but sets render=False for the two new seeds",
                "native_qa_objects_present": present, "native_render_verified": False}
    pending = []; files = 0
    for name in validation:
        out = directory/name/"external_render_qa"
        if not (out/"qa.json").is_file():
            pending.append({"object": name, "reason": "Native six-view render QA absent"}); continue
        qa = read(out/"qa.json")
        require(qa.get("passed") is True, f"{out}: native render QA failed", errors)
        require(qa.get("render_resolution") == 1024 and {v["view"] for v in qa["views"]} == VIEWS and len(qa["views"]) == 6,
                f"{out}: native rendering must retain six 1024 views", errors)
        require(qa.get("qa_scope") == "legacy_kaolin_mesh_reload_vs_cached_sampling", f"{out}: unexpected native QA scope", errors)
        checked_sha(directory/name/"models/model_normalized.png", qa["restored_texture_sha256"], errors, "native render texture")
        for view in VIEWS:
            for method in ("baseline", "restored", "GT"):
                for suffix in ("1024", "detail"):
                    path = out/f"view_{view:03d}_{method}_{suffix}.png"
                    if not path.is_file():
                        pending.append({"object": name, "reason": "Native display image absent", "file": path.name})
                    else: files += 1
        for filename in ("comparison.png", "detail_comparison.png"):
            if not (out/filename).is_file():
                pending.append({"object": name, "reason": "Native panel absent", "file": filename})
    return {"status": "pending" if pending else "checked", "required": True, "pending": pending,
            "requested_object_views": 54, "native_and_detail_image_files_present": files,
            "scope": "Legacy 1024 mesh/cache agreement and fixed display images; standard viewer export is checked separately"}


def optimizer_steps(checkpoint, wanted, label, errors):
    optimizer = checkpoint["optimizer"]
    ids = [value for group in optimizer["param_groups"] for value in group["params"]]
    require(len(ids) == len(set(ids)) and set(ids) == set(optimizer["state"]), f"{label}: incomplete or duplicate AdamW parameter states", errors)
    steps = []
    for value in optimizer["state"].values():
        step = value["step"]
        steps.append(float(step.item() if hasattr(step, "item") else step))
        require("exp_avg" in value and "exp_avg_sq" in value, f"{label}: AdamW moments absent", errors)
    require(bool(steps) and all(value == wanted for value in steps), f"{label}: AdamW step counters must all equal {wanted}; found range {min(steps) if steps else None}..{max(steps) if steps else None}", errors)
    return {"parameter_states": len(steps), "step_minimum": min(steps) if steps else None,
            "step_maximum": max(steps) if steps else None}


def checkpoint_state_check(root, base, checkpoint_path, step, seed, variant, protocol, init, errors):
    try:
        import torch
    except ImportError as exc:
        raise ValueError("--check-checkpoint-state requires the pointdreamer Python environment with torch; CUDA is not used") from exc
    torch.set_num_threads(4)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    require(checkpoint["step"] == step and checkpoint["seed"] == seed, f"{checkpoint_path}: saved step/seed mismatch", errors)
    require(checkpoint["training_objects"] == protocol["train"], f"{checkpoint_path}: checkpoint training order mismatch", errors)
    require(checkpoint["model_config"] == init[str(seed)]["configurations"][variant], f"{checkpoint_path}: architecture differs from initialization", errors)
    config = checkpoint["config"]
    expected_initial = root/"initial_states"/str(seed)/(variant+".pt")
    require(Path(config["initial_state"]).resolve() == expected_initial.resolve(), f"{checkpoint_path}: initialization path mismatch", errors)
    require(config["seed"] == seed and config["steps"] >= step and config["amp"] is True,
            f"{checkpoint_path}: saved precision/seed/budget mismatch", errors)
    require(step in config["snapshot_steps"], f"{checkpoint_path}: evaluated step was not preregistered", errors)
    random.Random().setstate(checkpoint["python_sampling_rng"])
    require(torch.is_tensor(checkpoint["torch_rng"]) and checkpoint["torch_rng"].dtype == torch.uint8 and checkpoint["torch_rng"].numel() > 0,
            f"{checkpoint_path}: CPU RNG state absent or invalid", errors)
    require(bool(checkpoint["cuda_rng"]) and all(torch.is_tensor(v) and v.dtype == torch.uint8 and v.numel() > 0 for v in checkpoint["cuda_rng"]),
            f"{checkpoint_path}: CUDA RNG state absent or invalid", errors)
    report = {"requested": True, "optimizer": optimizer_steps(checkpoint, step, str(checkpoint_path), errors),
              "rng_states_present": True, "cuda_initialized": False,
              "scope": "Checks serialized AdamW counters/moments, resume provenance, saved RNG schemas and archived budgets; does not replay 33k gradient updates"}
    first_seed_extension = seed == protocol["seeds"][0] and step == 66000
    if first_seed_extension:
        previous_checkpoint = base/"training/checkpoint_step_033000.pt"
        require(config.get("resume") is not None and Path(config["resume"]).resolve() == previous_checkpoint.resolve(),
                f"{checkpoint_path}: first seed 66k must resume its own 33k checkpoint", errors)
        old_summary = read(base/"step_033000/summary.json")
        checked_sha(previous_checkpoint, old_summary["checkpoint_sha256"], errors, "33k continuation source")
        old = torch.load(previous_checkpoint, map_location="cpu", weights_only=False)
        require(old["step"] == 33000 and old["seed"] == seed and old["training_objects"] == protocol["train"],
                f"{previous_checkpoint}: invalid continuation source", errors)
        report["source_33k_optimizer"] = optimizer_steps(old, 33000, str(previous_checkpoint), errors)
        archive = base/"training_stage_033000_metadata"
        for filename, digest in read(archive/"hashes.json").items():
            checked_sha(archive/filename, digest, errors, "archived 33k metadata")
        previous = read(archive/"resolved_run.json")
        require(previous["steps"] == 33000 and previous["seed"] == seed and previous.get("resume") is None,
                f"{archive}: old stage provenance mismatch", errors)
        old_schedule = read(archive/"sampling_schedule.json")["object_blocks"]
        new_schedule = read(base/"training/sampling_schedule.json")["object_blocks"]
        require(new_schedule[:len(old_schedule)] == old_schedule, f"{base}: resumed object schedule does not preserve 33k prefix", errors)
        old_runtime = read(archive/"runtime.json")
        require(old_runtime["updates_this_invocation"] == 33000 and set(old_runtime["object_update_counts_this_invocation"]) == set(protocol["train"]) and all(v == 1000 for v in old_runtime["object_update_counts_this_invocation"].values()),
                f"{archive}: 33k exposure record mismatch", errors)
        runtime = read(base/"training/runtime.json")
        require(runtime["updates_this_invocation"] == 33000 and set(runtime["object_update_counts_this_invocation"]) == set(protocol["train"]) and all(v == 1000 for v in runtime["object_update_counts_this_invocation"].values()),
                f"{base}: first-seed extension must add exactly 33k/1000 updates per object", errors)
        report["continuation"] = "own frozen 33k checkpoint plus 33k additional updates; archived first stage and schedule prefix checked"
    else:
        require(config.get("resume") is None, f"{checkpoint_path}: screening/new confirmation seed must start from its own frozen initialization", errors)
        report["continuation"] = "fresh seed-specific initialization"
        if step == 66000:
            runtime = read(base/"training/runtime.json")
            require(runtime["updates_this_invocation"] == 66000 and set(runtime["object_update_counts_this_invocation"]) == set(protocol["train"]) and all(v == 2000 for v in runtime["object_update_counts_this_invocation"].values()),
                    f"{base}: new confirmation seed must train 66k/2000 updates per object", errors)
    return report


def metrics_for_group(directory, summary, validation, errors):
    obj_rows = {r["object"]: r for r in summary["objects"]}
    require(len(obj_rows) == len(summary["objects"]), f"{directory}: duplicate summary objects", errors)
    group = summary["groups"]["unseen_object_validation"]
    require(set(group["objects"]) == set(validation) and len(group["objects"]) == 9, f"{directory}: incomplete nine-object validation group", errors)
    baseline = {}
    aggregate = {prefix + "_" + key: [] for prefix in ("baseline", "restored") for key in METRICS}
    eligible_total = 0
    packages = []
    for name in obj_rows:
        packages.append(viewer_package(directory / name, errors))
    for name in validation:
        obj = directory / name
        m = read(obj / "evaluation/metrics.json")
        require(m.get("static_atlas_saved_before_labels_loaded") is True, f"{obj}: prediction-before-labels contract missing", errors)
        require(m.get("diagnostic") == "unseen_object_validation", f"{obj}: wrong evaluation role", errors)
        rows = {r["view"]: r for r in m["views"]}
        require(set(rows) == VIEWS and len(m["views"]) == 6, f"{obj}: all six raw views must be retained", errors)
        eligible = []
        for vi, row in rows.items():
            wanted = not (name == SPRITZ and vi in (4, 5))
            require(row.get("metric_eligible") is wanted and row.get("geometry_qa_accepted") is wanted,
                    f"{obj}: view {vi} eligibility differs from frozen geometry QA", errors)
            if wanted:
                eligible.append(row)
            for prefix in ("baseline", "restored"):
                for key in METRICS:
                    require(math.isfinite(row[prefix + "_" + key]), f"{obj}: view {vi} nonfinite {prefix}_{key}", errors)
            baseline[(name, vi)] = {key: row["baseline_" + key] for key in METRICS}
            for method in ("baseline", "restored", "GT"):
                require((obj / f"evaluation/view_{vi:03d}_{method}.png").is_file(), f"{obj}: missing retained view {vi} {method}", errors)
        eligible_total += len(eligible)
        require(bool(eligible), f"{obj}: no eligible evaluation views", errors)
        for prefix in ("baseline", "restored"):
            for key in METRICS:
                field = prefix + "_" + key
                value = statistics.mean(r[field] for r in eligible)
                require(close(value, obj_rows[name][field]), f"{obj}: summary {field} does not average only eligible views", errors)
                aggregate[field].append(value)
        baseline[(name, "points")] = {"point_mae": m["point_mae_baseline"]}
    require(eligible_total == 52, f"{directory}: expected 52/54 eligible validation views, found {eligible_total}", errors)
    for field, values in aggregate.items():
        require(close(statistics.mean(values), group[field]), f"{directory}: {field} group mean is not object-macro", errors)
    return baseline, {"validation_objects": len(validation), "retained_validation_views": 54,
                      "eligible_validation_views": eligible_total, "viewer_packages": packages,
                      "aggregate_recalculation_tolerance": TOLERANCE}


def full_dataset(protocol, errors):
    root = Path(protocol["dataset"])
    qa = read(root / "cache_qa.json")
    total = 0
    names = set(protocol["train"] + protocol["validation"])
    require({r["object"] for r in qa["objects"]} == names, "Full dataset QA object identities differ from protocol", errors)
    for row in qa["objects"]:
        directory = root / row["object"]
        checked_sha(directory / "manifest.json", row["manifest_sha256"], errors, "dataset object manifest")
        actual_files = {str(p.relative_to(directory)) for p in directory.rglob("*.pt")}
        require(actual_files == set(row["tensor_sha256"]), f"{directory}: tensor inventory changed", errors)
        for relative, digest in row["tensor_sha256"].items():
            checked_sha(directory / relative, digest, errors, "full dataset tensor")
            total += 1
    require(total == 588, f"Full dataset expected 588 tensors, found {total}", errors)
    return {"requested": True, "objects": len(qa["objects"]), "tensor_files_verified": total,
            "all_tensor_hashes_match": not any("dataset" in e for e in errors), "test_assets_read": False}


def pure_candidates(root):
    paths = sorted(Path(root).rglob("no_label_audit.json"))
    found = {}
    for path in paths:
        config = path.parent / "resolved_run.json"
        if config.is_file():
            record = read(config)
            digest = record.get("checkpoint_sha256")
            if digest:
                found.setdefault(digest, []).append(path.parent)
    return found


def pure_input_check(candidates, checkpoint_sha, formal, validation, errors):
    roots = candidates.get(checkpoint_sha, [])
    if not roots:
        return {"status": "pending", "reason": "No completed input-only directory with this checkpoint SHA256"}
    checked = []
    for root in roots:
        audit = read(root / "no_label_audit.json")
        result = read(root / "result.json")
        if not result.get("completed"):
            if result.get("error") or audit.get("forbidden_read_count", 0):
                errors.append(f"{root}: input-only inference failed: {result.get('error') or 'forbidden label/GT access'}")
            continue
        require(audit.get("passed") is True and audit.get("enabled") is True and audit.get("forbidden_read_count") == 0,
                f"{root}: input-only no-label audit did not pass", errors)
        result_objects = {r["object"] for r in result["objects"]}
        require(set(validation) <= result_objects, f"{root}: pure input output lacks validation objects", errors)
        count = 0
        for name in validation:
            for relative in (*PAYLOAD, "restored_atlas.png", "coverage.png"):
                formal_file, pure_file = formal / name / relative, root / name / relative
                if not formal_file.is_file() or not pure_file.is_file():
                    errors.append(f"{root}/{name}: missing formal/pure payload {relative}")
                    continue
                require(sha(formal_file) == sha(pure_file), f"{root}/{name}: pure/formal SHA256 differs: {relative}", errors)
                count += 1
        checked.append({"root": str(root), "validation_objects": len(validation), "payload_files_compared": count,
                        "no_label_audit_sha256": sha(root / "no_label_audit.json")})
    return {"status": "checked" if checked else "pending", "directories": checked}


def audit(args):
    root = args.root.absolute()
    protocol = read(root / "protocol.json")
    errors = []
    init, provenance_report = provenance(root, protocol, errors)
    primary_seed = protocol["seeds"][0]
    seeds = audit_seeds(root, protocol, args.step, args.seed, getattr(args, "all_protocol_seeds", False))
    expected = args.require_variants
    if expected is None:
        promotion = root / "promotion.json"
        expected = read(promotion)["selected"] if args.step == 66000 and promotion.is_file() else list(VARIANTS)
    candidates = pure_candidates(args.pure_input_root) if args.pure_input_root else {}
    groups, pending, comparisons = [], [], []
    complete_total = 0
    if args.step is not None:
        for seed in seeds:
            scope = root if seed == primary_seed else root / "seeds" / str(seed)
            log_reference = None
            baseline_reference = None
            reference_variant = None
            for variant in VARIANTS:
                base = scope / variant
                directory = base / f"step_{args.step:06d}"
                summary_path = directory / "summary.json"
                if not summary_path.is_file():
                    if variant in expected:
                        pending.append({"seed": seed, "variant": variant, "step": args.step,
                                        "reason": "Final step summary is absent; training/evaluation may be unfinished"})
                    continue
                try:
                    summary = read(summary_path)
                except json.JSONDecodeError:
                    pending.append({"seed": seed, "variant": variant, "reason": "Step summary JSON is not yet complete"})
                    continue
                start_errors = len(errors)
                try:
                    require(summary["checkpoint_step"] == args.step, f"{directory}: checkpoint step mismatch", errors)
                    checkpoint = base / "training" / f"checkpoint_step_{args.step:06d}.pt"
                    checked_sha(checkpoint, summary["checkpoint_sha256"], errors, "frozen evaluated checkpoint")
                    resolved = read(base / "training/resolved_run.json")
                    require(resolved["seed"] == seed, f"{base}: seed mismatch", errors)
                    require(resolved["initial_state_sha256"] == init[str(seed)]["initial_state_sha256"][variant], f"{base}: wrong training initialization payload", errors)
                    log, log_report = training_prefix(base, args.step, protocol["train"], errors)
                    log_report["frozen_object_order"] = object_schedule_check(log, seed, protocol["train"], protocol["block_updates"], errors)
                    baseline, metric_report = metrics_for_group(directory, summary, protocol["validation"], errors)
                    if log_reference is None:
                        log_reference, baseline_reference, reference_variant = log, baseline, variant
                    else:
                        same = log == log_reference
                        first = next((i + 1 for i, (a, b) in enumerate(zip(log_reference, log)) if a != b), None)
                        require(same, f"seed {seed}: {reference_variant}/{variant} training sample prefix mismatch at {first}", errors)
                        require(set(baseline) == set(baseline_reference), f"seed {seed}: baseline index mismatch", errors)
                        max_delta = 0.
                        for index, metrics in baseline.items():
                            if index not in baseline_reference:
                                continue
                            for field, value in metrics.items():
                                other = baseline_reference[index][field]
                                max_delta = max(max_delta, abs(value - other))
                                require(close(value, other), f"seed {seed}: {reference_variant}/{variant} baseline differs at {index}/{field}: {value} vs {other}", errors)
                        comparisons.append({"seed": seed, "reference": reference_variant, "variant": variant,
                                            "sampling_prefix_equal": same, "first_different_step": first,
                                            "maximum_baseline_absolute_difference": max_delta, "baseline_tolerance": TOLERANCE})
                    record = {"seed": seed, "variant": variant, "step": args.step, "training": log_report,
                              "evaluation": metric_report, "checkpoint_sha256": summary["checkpoint_sha256"]}
                    record["native_render"] = native_render_check(directory, protocol["validation"], seed == primary_seed, errors)
                    if record["native_render"]["status"] == "pending":
                        pending.append({"seed": seed, "variant": variant, "reason": "Scheduled native rendering not complete", "details": record["native_render"]["pending"]})
                    record["checkpoint_state"] = checkpoint_state_check(root, base, checkpoint, args.step, seed, variant, protocol, init, errors) if getattr(args, "check_checkpoint_state", False) else {"requested": False}
                    if args.pure_input_root:
                        record["pure_input"] = pure_input_check(candidates, summary["checkpoint_sha256"], directory, protocol["validation"], errors)
                        if record["pure_input"]["status"] == "pending":
                            pending.append({"seed": seed, "variant": variant, "reason": "Requested pure-input audit is not complete"})
                    record["passed"] = len(errors) == start_errors
                    groups.append(record)
                    complete_total += 1
                except (OSError, KeyError, ValueError, TypeError, ZeroDivisionError) as exc:
                    errors.append(f"{directory}: {type(exc).__name__}: {exc}")
                    groups.append({"seed": seed, "variant": variant, "step": args.step, "passed": False, "error": str(exc)})
    dataset_report = full_dataset(protocol, errors) if args.check_dataset_full else {"requested": False, "note": "Only dataset control hashes checked; tensor rehash requires --check-dataset-full"}
    full = not errors and not pending and (complete_total > 0 or args.step is None)
    status = "failed" if errors else "passed" if full else "pending"
    return {"status": status, "passed_all": full, "checked_complete_artifacts_passed": (not errors) if complete_total else None,
            "root": str(root), "step": args.step, "seeds": seeds, "expected_variants": expected,
            "all_protocol_seeds_required": getattr(args, "all_protocol_seeds", False),
            "confirmation_all_three_seeds": bool(args.step == 66000 and set(seeds) == set(protocol["seeds"]) and full and (root/"promotion.json").is_file() and set(expected) == set(read(root/"promotion.json")["selected"])),
            "require_variants_explicit": args.require_variants is not None,
            "complete_groups_checked": complete_total, "groups": groups, "cross_variant_checks": comparisons,
            "pending": pending, "errors": errors, "provenance": provenance_report, "dataset_full": dataset_report,
            "audit_script_sha256": sha(__file__), "gpu_used": False, "input_artifacts_modified": False,
            "comparison_scope": "Sampling equality is required within each seed, never across different seeds. Validation remains all 9 objects / 54 images / 52 eligible camera scores.",
            "pure_payload_scope": "Legacy and standard OBJ/MTL/PNG plus restored atlas and coverage PNG; path-specific JSON metadata is intentionally not byte-compared."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--step", type=int, choices=(16500, 33000, 66000))
    seed_group = parser.add_mutually_exclusive_group()
    seed_group.add_argument("--seed", type=int, help="Audit only this frozen seed; screening defaults to primary seed only")
    seed_group.add_argument("--all-protocol-seeds", action="store_true", help="Require all three frozen seeds, including not-yet-created confirmation directories")
    parser.add_argument("--check-checkpoint-state", action="store_true", help="CPU-only torch.load checks optimizer counters, RNG schemas and 33k-to-66k continuation provenance")
    parser.add_argument("--require-variants", nargs="+", choices=VARIANTS, help="Require these variants to be complete (pending exits 2)")
    parser.add_argument("--pure-input-root", type=Path, help="Directory containing input-only audit roots, matched by checkpoint SHA256")
    parser.add_argument("--check-dataset-full", action="store_true", help="Rehash all 588 tensors and 42 object manifests without opening test assets")
    parser.add_argument("--out", type=Path, help="Optionally write a fresh report path; existing files are never overwritten")
    args = parser.parse_args()
    if args.step is None and not args.check_dataset_full:
        parser.error("Supply --step or --check-dataset-full")
    if args.require_variants and len(args.require_variants) != len(set(args.require_variants)):
        parser.error("Duplicate required variants")
    if args.step is None and (args.pure_input_root or args.require_variants or args.check_checkpoint_state or args.all_protocol_seeds):
        parser.error("Pure-input and variant checks require --step")
    if args.out and args.out.exists():
        parser.error("Choose a new report file; previous audit reports are preserved")
    try:
        result = audit(args)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        result = {"status": "failed", "passed_all": False, "errors": [f"{type(exc).__name__}: {exc}"], "gpu_used": False, "input_artifacts_modified": False}
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as stream:
            stream.write(text)
    print(text, end="")
    if result["status"] == "failed":
        raise SystemExit(1)
    if result["status"] == "pending" and args.require_variants:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
