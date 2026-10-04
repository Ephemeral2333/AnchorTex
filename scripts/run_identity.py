"""Resolve complete object identities using explicit experiment suffixes."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

SYNC_RUN_SUFFIX = "sync_ddnm_full54"


def _name_component(value: str, label: str) -> str:
    if not isinstance(value, str) or not value or value in (".", "..") or Path(value).name != value:
        raise ValueError(f"{label} must be a nonempty filename component: {value!r}")
    return value


def object_from_run_name(run_name: str, experiment_suffix: str) -> str:
    """Remove exactly one explicitly supplied suffix, preserving underscores."""
    _name_component(run_name, "run_name")
    _name_component(experiment_suffix, "experiment_suffix")
    ending = "_" + experiment_suffix
    if not run_name.endswith(ending) or len(run_name) == len(ending):
        raise ValueError(f"Run {run_name!r} does not have the known suffix {ending!r}")
    return run_name[:-len(ending)]


def assert_run_identity(run: Path, object_name: str, experiment_suffix: str) -> None:
    """Reject mismatched direct callers before copying any cache."""
    _name_component(object_name, "object_name")
    actual = object_from_run_name(Path(run).name, experiment_suffix)
    if actual != object_name:
        raise ValueError(
            f"Source run identity mismatch: requested object {object_name!r}, "
            f"but {run} belongs to {actual!r} under suffix {experiment_suffix!r}"
        )


def resolve_object_run(root: Path, object_name: str, experiment_suffix: str | Sequence[str] = SYNC_RUN_SUFFIX) -> Path:
    """Resolve exact names; missing or multiply allowed runs are errors.

    A suffix sequence is only for callers explicitly supporting several known
    experiment versions. Multiple matches require an explicit version choice.
    Nearby prefix matches never act as fallback, regardless of directory order.
    """
    root = Path(root)
    _name_component(object_name, "object_name")
    suffixes = (experiment_suffix,) if isinstance(experiment_suffix, str) else tuple(experiment_suffix)
    if not suffixes or len(suffixes) != len(set(suffixes)):
        raise ValueError("Provide one or more distinct known experiment suffixes")
    for suffix in suffixes:
        _name_component(suffix, "experiment_suffix")
    if not root.is_dir():
        raise FileNotFoundError(f"Reconstruction source root does not exist: {root}")
    candidates = [root / f"{object_name}_{suffix}" for suffix in suffixes]
    matches = [path for path in candidates if path.is_dir()]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous exact source runs for {object_name!r}: {[str(path) for path in matches]}")
    if not matches:
        nearby = sorted(path.name for path in root.iterdir() if path.is_dir() and path.name.startswith(object_name + "_"))
        raise FileNotFoundError(
            f"Missing exact source run for object {object_name!r}; expected "
            f"{[path.name for path in candidates]}; nearby ineligible runs: {nearby}"
        )
    return matches[0]
