#!/usr/bin/env python3
"""Train SurfaceTextureAdapter (T3 density-conditioned completion).

Minimal training loop against exported NPZ buffers. Prefer running
``relabel_adapter_density_channel.py`` first so channel 12 carries real
input-density rather than a visibility copy.

Example:
  python scripts/relabel_adapter_density_channel.py \\
      --roots datasets/surface_texture_adapter --inplace
  python scripts/train_surface_texture_adapter.py \\
      --config configs/surface_texture_adapter.yaml \\
      --out output/197_DensityAdapter
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
import sys

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from models.DDNM.datasets.surface_adapter_dataset import SurfaceAdapterDataset
from models.DDNM.surface_texture_adapter import SurfaceTextureAdapter


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=REPO / "configs/surface_texture_adapter.yaml")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--roots", nargs="*", default=None, help="override data.root")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    roots = args.roots or [cfg["data"]["root"]]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    ds = SurfaceAdapterDataset(
        roots,
        cond_keys=tuple(cfg["data"]["cond_keys"]),
        image_size=cfg["data"].get("image_size"),
        random_crop=cfg["data"].get("random_crop"),
    )
    loader = DataLoader(
        ds,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=True,
        drop_last=True,
        num_workers=0,
    )
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    adapter = SurfaceTextureAdapter(
        cond_channels=int(cfg["adapter"]["cond_channels"]),
        base_channels=int(cfg["adapter"]["base_channels"]),
        zero_init=bool(cfg["adapter"].get("init_zero", True)),
    ).to(device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=float(cfg["training"]["lr"]))

    max_steps = int(args.max_steps or cfg["training"]["max_steps"])
    save_every = int(cfg["training"].get("save_every", 200))
    lambda_known = float(cfg["training"].get("lambda_known", 0.0))

    step = 0
    adapter.train()
    history = []
    while step < max_steps:
        for batch in loader:
            cond = batch["cond"].to(device).float()
            target = batch["target"].to(device).float()
            # Simple residual-to-target objective on a random noise level.
            t = torch.randint(0, 1000, (target.shape[0],), device=device)
            noise = torch.randn_like(target)
            # Cosine-ish blend: x_t = sqrt(a) x0 + sqrt(1-a) eps
            a = (1.0 - t.float() / 999.0).view(-1, 1, 1, 1)
            x_t = a.sqrt() * target + (1.0 - a).sqrt() * noise
            # Adapter predicts residual toward the clean image in noise space.
            # Supervise so that x_t - delta ≈ target  →  delta ≈ x_t - target
            delta = adapter(x_t, t, cond)
            pred = (x_t - delta).clamp(0, 1)
            loss = F.l1_loss(pred, target)
            if lambda_known > 0 and "known_mask" in batch:
                km = batch["known_mask"].to(device).float()
                if km.shape[1] == 1:
                    km = km.repeat(1, 3, 1, 1)
                loss = loss + lambda_known * F.l1_loss(pred * km, target * km)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            history.append({"step": step, "loss": float(loss.item())})
            if step % 20 == 0:
                print(f"step {step}/{max_steps} loss={loss.item():.5f}", flush=True)
            if step % save_every == 0 or step >= max_steps:
                ckpt = {
                    "adapter": adapter.state_dict(),
                    "step": step,
                    "config": cfg,
                }
                path = out / f"adapter_step{step:06d}.pt"
                torch.save(ckpt, path)
                torch.save(ckpt, out / "adapter_latest.pt")
                print(f"saved {path}", flush=True)
            if step >= max_steps:
                break

    (out / "train_history.json").write_text(json.dumps(history, indent=2))
    print(f"done. latest checkpoint: {out / 'adapter_latest.pt'}")


if __name__ == "__main__":
    main()
