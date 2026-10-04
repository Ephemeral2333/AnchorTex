#!/usr/bin/env python3
"""Regression checks for exact object identity; only temporary fixtures mutate."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_identity import SYNC_RUN_SUFFIX, assert_run_identity, object_from_run_name, resolve_object_run
from scripts.seed_fusion_pilot_from_sync import seed_one
from scripts import run_point_anchored_stack as runner


NAMES = [
    "TABLEWARE_SET_5ww1UFLuCJG", "TABLEWARE_SET_5CHkPjjxVpp", "TABLEWARE_SET",
    "TWISTED_PUZZLE_twb4AyFtu8Q", "TWISTED_PUZZLE",
]


def fixture(root, name, suffix=SYNC_RUN_SUFFIX):
    run = root / f"{name}_{suffix}"
    geometry = run / "geo" / f"{run.name}_untextured" / "models"
    geometry.mkdir(parents=True)
    (geometry / "model_normalized.obj").write_text("geometry of " + name)
    (run / "geo/xatlas_1024.pth").write_bytes(("UV cache of " + name).encode())
    images = run / "others"
    images.mkdir()
    for view in range(8):
        (images / f"{view}_inpainted.png").write_bytes(f"view {view} of {name}".encode())
    return run


def expect_error(exception, call):
    try:
        call()
    except exception:
        return
    raise AssertionError(f"Expected {exception.__name__}")


def run_checks():
    checks = {}
    with tempfile.TemporaryDirectory(prefix="surface_detail_identity_") as directory:
        work = Path(directory)
        sources = work / "sources"
        for name in NAMES:
            fixture(sources, name)
        for name in NAMES:
            expected = sources / f"{name}_{SYNC_RUN_SUFFIX}"
            assert resolve_object_run(sources, name) == expected
            assert object_from_run_name(expected.name, SYNC_RUN_SUFFIX) == name
        checks["base_and_underscore_variant_identities"] = True

        exact = resolve_object_run(sources, "TABLEWARE_SET")
        renamed = exact.with_name("temporarily_removed")
        exact.rename(renamed)
        expect_error(FileNotFoundError, lambda: resolve_object_run(sources, "TABLEWARE_SET"))
        renamed.rename(exact)
        checks["missing_base_never_falls_back_to_variant"] = True

        fixture(sources, "TABLEWARE_SET", "other_known_experiment")
        expect_error(ValueError, lambda: resolve_object_run(sources, "TABLEWARE_SET", [SYNC_RUN_SUFFIX, "other_known_experiment"]))
        expect_error(ValueError, lambda: object_from_run_name("TABLEWARE_SET_wrong_suffix", SYNC_RUN_SUFFIX))
        expect_error(ValueError, lambda: resolve_object_run(sources, "../TABLEWARE_SET"))
        checks["multiple_versions_bad_suffix_and_nonbasename_rejected"] = True

        repeated_name = "part_sync_ddnm_full54"
        assert object_from_run_name(f"{repeated_name}_{SYNC_RUN_SUFFIX}", SYNC_RUN_SUFFIX) == repeated_name
        checks["suffix_like_object_component_preserved"] = True

        target = work / "destinations/TABLEWARE_SET_new_experiment"
        (target / "models").mkdir(parents=True)
        sentinel = target / "models/model_normalized.png"
        sentinel.write_bytes(b"historical result must remain unchanged")
        wrong_source = resolve_object_run(sources, "TABLEWARE_SET_5ww1UFLuCJG")
        expect_error(ValueError, lambda: seed_one(wrong_source, target, "TABLEWARE_SET", "new_experiment", False))
        assert sentinel.read_bytes() == b"historical result must remain unchanged"
        assert not (target / "geo").exists()
        checks["wrong_source_rejected_before_completed_output_or_mutation"] = True

        fresh = work / "fresh/TABLEWARE_SET_new_experiment"
        status = seed_one(exact, fresh, "TABLEWARE_SET", "new_experiment", False)
        assert status == "seeded-views=8"
        expected_mesh = fresh / "geo/TABLEWARE_SET_new_experiment_untextured/models/model_normalized.obj"
        assert expected_mesh.read_text() == "geometry of TABLEWARE_SET"
        assert (fresh / "others/0_inpainted.png").read_bytes() == b"view 0 of TABLEWARE_SET"
        checks["correct_source_geometry_uv_and_views_seeded"] = True

        malformed = fixture(work / "malformed", "TWISTED_PUZZLE")
        (malformed / "geo/extra_untextured").mkdir()
        bad_destination = work / "bad/TWISTED_PUZZLE_new_experiment"
        expect_error(ValueError, lambda: seed_one(malformed, bad_destination, "TWISTED_PUZZLE", "new_experiment", True))
        assert not bad_destination.exists()
        checks["ambiguous_inner_geometry_rejected_before_write"] = True

        # Exercise the actual 195 runner while replacing the reconstruction
        # subprocess with a fixture writer. No model import/GPU/reconstruction.
        pc_root = work / "point_clouds"
        pc_root.mkdir()
        for name in NAMES:
            (pc_root / f"{name}.ply").write_bytes(name.encode())
        outputs = work / "runner_outputs"
        config = work / "identity_trial.yaml"
        calls = []

        def fake_reconstruction(command, **kwargs):
            name = Path(command[command.index("--pc_file") + 1]).stem
            calls.append(name)
            models = outputs / f"{name}_{config.stem}" / "models"
            models.mkdir()
            (models / "model_normalized.obj").write_text("reconstruction completed")
            return subprocess.CompletedProcess(command, 0, "", "")

        with patch.object(runner, "SYNC_ROOT", sources), patch.object(runner, "PC_ROOT", pc_root), patch.object(runner, "load_cfg", return_value={"output_path": str(outputs), "texture_gen_method": "nearest"}), patch.object(runner.subprocess, "run", side_effect=fake_reconstruction):
            assert runner.run_recon(config, ["TABLEWARE_SET", "TWISTED_PUZZLE"], seed=True) == 0
        assert calls == ["TABLEWARE_SET", "TWISTED_PUZZLE"]
        for name in calls:
            run_name = f"{name}_{config.stem}"
            mesh = outputs / run_name / "geo" / f"{run_name}_untextured/models/model_normalized.obj"
            assert mesh.read_text() == "geometry of " + name
        checks["195_runner_uses_exact_sources_without_gpu"] = True

        missing_cli = subprocess.run([
            sys.executable, str(ROOT / "scripts/seed_fusion_pilot_from_sync.py"),
            "--src-root", str(sources), "--out-root", str(work / "cli_outputs"),
            "--exp-name", "trial", "--objects", "TABLEWARE",
        ], capture_output=True, text=True)
        assert missing_cli.returncode == 1 and "source identity error" in missing_cli.stdout
        assert not (work / "cli_outputs").exists()
        checks["missing_identity_cli_is_nonzero_without_mutation"] = True
    return {"passed": True, "checks": checks, "historical_outputs_modified": False, "gpu_used": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = run_checks()
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
