"""
Dataset for Surface-Conditioned Texture Adapter training buffers.

Each exported sample directory contains an `adapter_training_buffers.npz` file.
This dataset flattens sample/view pairs so a training loop can read one view at
a time:

    item["cond"]   -> condition tensor, [C, H, W]
    item["target"] -> dense RGB ground truth, [3, H, W]
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


DEFAULT_COND_KEYS = (
    "sparse_rgb",
    "known_mask",
    "c_prior",
    "depth",
    "normal",
    "visibility",
    "surface_confidence",
)


class SurfaceAdapterDataset(Dataset):
    def __init__(
        self,
        roots: str | Path | Iterable[str | Path],
        cond_keys: tuple[str, ...] = DEFAULT_COND_KEYS,
        image_size: int | None = None,
        random_crop: int | None = None,
    ) -> None:
        if isinstance(roots, (str, Path)):
            roots = [roots]

        self.cond_keys = cond_keys
        self.image_size = image_size
        self.random_crop = random_crop
        self.buffer_paths = self._find_buffers([Path(root) for root in roots])
        self.index: list[tuple[int, int]] = []

        if not self.buffer_paths:
            raise FileNotFoundError(f"No adapter_training_buffers.npz found under {roots}")

        self._view_counts: list[int] = []
        for buffer_id, path in enumerate(self.buffer_paths):
            with np.load(path) as data:
                self._validate_keys(path, data)
                view_count = int(data["dense_rgb_gt"].shape[0])
            self._view_counts.append(view_count)
            self.index.extend((buffer_id, view_id) for view_id in range(view_count))

    @staticmethod
    def _find_buffers(roots: list[Path]) -> list[Path]:
        paths: list[Path] = []
        for root in roots:
            if root.is_file() and root.name == "adapter_training_buffers.npz":
                paths.append(root)
            elif root.is_dir():
                paths.extend(sorted(root.glob("**/adapter_training_buffers.npz")))
        return sorted(set(paths))

    def _validate_keys(self, path: Path, data: np.lib.npyio.NpzFile) -> None:
        required = set(self.cond_keys) | {"dense_rgb_gt", "known_mask", "foreground_mask"}
        missing = sorted(key for key in required if key not in data.files)
        if missing:
            raise KeyError(f"{path} missing keys: {missing}")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str | int]:
        buffer_id, view_id = self.index[idx]
        path = self.buffer_paths[buffer_id]

        with np.load(path) as data:
            cond_parts = [torch.from_numpy(data[key][view_id]).float() for key in self.cond_keys]
            cond = torch.cat(cond_parts, dim=0)
            target = torch.from_numpy(data["dense_rgb_gt"][view_id]).float()
            known_mask = torch.from_numpy(data["known_mask"][view_id]).float()
            foreground_mask = torch.from_numpy(data["foreground_mask"][view_id]).float()

        cond, target, known_mask, foreground_mask = self._resize_if_needed(
            cond,
            target,
            known_mask,
            foreground_mask,
        )
        cond, target, known_mask, foreground_mask = self._crop_if_needed(
            cond,
            target,
            known_mask,
            foreground_mask,
        )

        return {
            "cond": cond,
            "target": target,
            "known_mask": known_mask,
            "foreground_mask": foreground_mask,
            "buffer_path": str(path),
            "view_id": view_id,
        }

    def _resize_if_needed(
        self,
        cond: torch.Tensor,
        target: torch.Tensor,
        known_mask: torch.Tensor,
        foreground_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.image_size is None or target.shape[-1] == self.image_size:
            return cond, target, known_mask, foreground_mask

        tensors = [cond, target, known_mask, foreground_mask]
        resized = []
        for tensor in tensors:
            mode = "nearest" if tensor.shape[0] == 1 else "bilinear"
            kwargs = {} if mode == "nearest" else {"align_corners": False}
            resized_tensor = F.interpolate(
                tensor.unsqueeze(0),
                size=(self.image_size, self.image_size),
                mode=mode,
                **kwargs,
            ).squeeze(0)
            resized.append(resized_tensor)
        return tuple(resized)  # type: ignore[return-value]

    def _crop_if_needed(
        self,
        cond: torch.Tensor,
        target: torch.Tensor,
        known_mask: torch.Tensor,
        foreground_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.random_crop is None:
            return cond, target, known_mask, foreground_mask

        _, height, width = target.shape
        crop = self.random_crop
        if crop > height or crop > width:
            raise ValueError(f"random_crop={crop} is larger than image size {(height, width)}")

        top = torch.randint(0, height - crop + 1, (1,)).item()
        left = torch.randint(0, width - crop + 1, (1,)).item()
        slices = (..., slice(top, top + crop), slice(left, left + crop))
        return cond[slices], target[slices], known_mask[slices], foreground_mask[slices]


def describe_dataset(root: str | Path) -> dict[str, object]:
    dataset = SurfaceAdapterDataset(root)
    item = dataset[0]
    return {
        "num_views": len(dataset),
        "cond_shape": tuple(item["cond"].shape),  # type: ignore[index, union-attr]
        "target_shape": tuple(item["target"].shape),  # type: ignore[index, union-attr]
        "cond_keys": DEFAULT_COND_KEYS,
    }
