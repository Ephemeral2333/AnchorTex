"""Detail-driven adaptive view placement (T5).

Scores candidate camera eyes using only the input colored point cloud
(no GT): high-frequency color energy that is poorly covered by the current
view set. Greedily adds K views from a Fibonacci candidate pool.
"""

from __future__ import annotations

import numpy as np
import torch


def _fibonacci_candidates(n: int, distance: float = 1.6) -> np.ndarray:
    from utils.camera_utils import fibonacci_sphere
    return np.asarray(fibonacci_sphere(n, distance), dtype=np.float64)


def _point_hf_scores(xyz: np.ndarray, rgb: np.ndarray, knn: int = 8) -> np.ndarray:
    """Local color variance as a no-GT high-frequency proxy."""
    from scipy.spatial import cKDTree
    tree = cKDTree(xyz)
    k = min(int(knn), len(xyz))
    _, idxs = tree.query(xyz, k=k, workers=-1)
    if k == 1:
        return np.zeros(len(xyz), dtype=np.float64)
    neigh = rgb[idxs]  # [N,K,3]
    return neigh.var(axis=(1, 2)).astype(np.float64)


def _coverage_weights(
    xyz: np.ndarray,
    eyes: np.ndarray,
    hf: np.ndarray,
    fov_cos: float = 0.3,
) -> np.ndarray:
    """Per-point remaining need: HF not yet well-covered by existing eyes."""
    # For each existing eye, points with positive view alignment get coverage.
    covered = np.zeros(len(xyz), dtype=np.float64)
    for eye in eyes:
        dirs = eye[None, :] - xyz  # from point toward camera
        dirs = dirs / (np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-8)
        # Approximate outward normal by PCA of local neighborhood is expensive;
        # use the camera direction itself as a visibility proxy (points facing
        # the camera roughly have positive radial component from origin).
        radial = xyz / (np.linalg.norm(xyz, axis=1, keepdims=True) + 1e-8)
        facing = (dirs * radial).sum(axis=1)
        covered += np.clip(facing - fov_cos, 0, None)
    need = hf / (hf.max() + 1e-8) * np.exp(-covered)
    return need


def score_candidate(
    xyz: np.ndarray,
    rgb: np.ndarray,
    candidate_eye: np.ndarray,
    existing_eyes: np.ndarray,
    hf: np.ndarray | None = None,
) -> float:
    if hf is None:
        hf = _point_hf_scores(xyz, rgb)
    need = _coverage_weights(xyz, existing_eyes, hf)
    dirs = candidate_eye[None, :] - xyz
    dirs = dirs / (np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-8)
    radial = xyz / (np.linalg.norm(xyz, axis=1, keepdims=True) + 1e-8)
    facing = (dirs * radial).sum(axis=1)
    visible = np.clip(facing, 0, None)
    return float((need * visible).sum())


def select_adaptive_views(
    xyz,
    rgb,
    base_eyes: np.ndarray | None = None,
    n_base: int = 8,
    n_extra: int = 4,
    n_candidates: int = 64,
    distance: float = 1.6,
) -> np.ndarray:
    """Return [n_base + n_extra, 3] eye positions.

    Starts from Fibonacci ``n_base`` (or ``base_eyes``), then greedily adds
    ``n_extra`` eyes from a denser Fibonacci candidate pool.
    """
    if torch.is_tensor(xyz):
        xyz = xyz.detach().float().cpu().numpy()
    if torch.is_tensor(rgb):
        rgb = rgb.detach().float().cpu().numpy()
    xyz = np.asarray(xyz, dtype=np.float64)
    rgb = np.asarray(rgb, dtype=np.float64)
    if rgb.max() > 1.5:
        rgb = rgb / 255.0

    if base_eyes is None:
        base_eyes = _fibonacci_candidates(n_base, distance)
    else:
        base_eyes = np.asarray(base_eyes, dtype=np.float64)

    candidates = _fibonacci_candidates(n_candidates, distance)
    # Drop candidates that are nearly identical to an already-chosen eye.
    def _too_close(eye, chosen, thresh=0.25):
        if len(chosen) == 0:
            return False
        d = np.linalg.norm(chosen - eye[None, :], axis=1)
        return bool(d.min() < thresh)

    chosen = list(base_eyes)
    hf = _point_hf_scores(xyz, rgb)
    for _ in range(int(n_extra)):
        best_eye, best_score = None, -1.0
        chosen_arr = np.asarray(chosen, dtype=np.float64)
        for eye in candidates:
            if _too_close(eye, chosen_arr):
                continue
            s = score_candidate(xyz, rgb, eye, chosen_arr, hf=hf)
            if s > best_score:
                best_score = s
                best_eye = eye
        if best_eye is None:
            break
        chosen.append(best_eye)
    return np.asarray(chosen, dtype=np.float64)
