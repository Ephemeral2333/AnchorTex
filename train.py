"""Fine-tune Stage 2 UVResidualRestormer with High-Detail Sampling + Strong LPIPS + PatchGAN for sharp strokes."""
import argparse
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
RUNTIME = Path('/media/data2/liyh/AnchorTex/runtime')
sys.path.insert(0, str(ROOT))

from losses import edge_l1, masked_l1, masked_perceptual
from models.restormer import UVResidualRestormer
from utils.files import save_json


class PatchDiscriminator(nn.Module):
    """Lightweight 4-layer Spectral-Norm PatchGAN discriminator (~34x34 receptive field)."""

    def __init__(self, in_ch=3, base=64):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(in_ch, base, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base, base * 2, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base * 2, base * 4, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base * 4, base * 4, 3, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base * 4, 1, 3, stride=1, padding=1)),
        )

    def forward(self, x):
        return self.net(x)


def compute_gradient_map(target, valid):
    """Compute per-pixel RGB gradient magnitude on valid UV pixels."""
    gx = F.pad((target[:, :, 1:] - target[:, :, :-1]).abs().mean(0, keepdim=True), (0, 1, 0, 0))
    gy = F.pad((target[:, 1:, :] - target[:, :-1, :]).abs().mean(0, keepdim=True), (0, 0, 0, 1))
    return ((gx + gy) * valid.float()).squeeze(0)


@torch.no_grad()
def evaluate(model, pairs, perceptual):
    model.eval()
    rows = []
    for name, pair in pairs.items():
        inputs = pair['input'][None].cuda()
        target, valid = pair['target'][None].cuda(), pair['valid'][None].cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred = model(inputs).float().clamp(0, 1)
            lp = masked_perceptual(perceptual, pred, target, valid)
        rows.append({
            'object': name,
            'masked_mae': float(masked_l1(pred, target, valid) * 255.0),
            'masked_lpips': float(lp),
        })
    return {
        'mean': {k: float(np.mean([r[k] for r in rows])) for k in ('masked_mae', 'masked_lpips')},
        'per_object': rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=RUNTIME / 'datasets/derived/uv_surface_restoration_pairs_v1')
    parser.add_argument('--init', type=Path, default=RUNTIME / 'runs/surface_uv_restoration_v1/best.pt')
    parser.add_argument('--out', type=Path, default=RUNTIME / 'runs/surface_uv_sharp_gan_v1')
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--crop', type=int, default=192)
    parser.add_argument('--lr-g', type=float, default=3e-5)
    parser.add_argument('--lr-d', type=float, default=1e-4)
    parser.add_argument('--gan-weight', type=float, default=0.04)
    parser.add_argument('--lpips-weight', type=float, default=0.35)
    parser.add_argument('--edge-weight', type=float, default=0.50)
    parser.add_argument('--flat-tv', type=float, default=0.0)
    parser.add_argument('--seed', type=int, default=417)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    split = json.loads((args.data / 'protocol.json').read_text())
    pairs = {}
    uniform_centers = {}
    detail_centers = {}

    t0 = time.monotonic()
    for name in split['train'] + split['validation']:
        pair = torch.load(args.data / name / 'pair.pt', map_location='cpu', weights_only=True)
        pairs[name] = pair
        if name in split['train']:
            valid_np = pair['valid'][0].numpy()
            uniform_centers[name] = np.flatnonzero(valid_np)
            grad = compute_gradient_map(pair['target'], pair['valid']).numpy()
            vals = grad[valid_np]
            thresh = np.quantile(vals, 0.80) if len(vals) > 0 else 0.0
            hi = np.flatnonzero(valid_np & (grad >= max(thresh, 1e-4)))
            detail_centers[name] = hi if len(hi) > 0 else uniform_centers[name]

    validation = {name: pairs[name] for name in split['validation']}
    print(f'Loaded {len(pairs)} pairs in {time.monotonic() - t0:.1f}s', flush=True)

    # Initialize from converged L1 Restormer checkpoint
    model = UVResidualRestormer(pretrained=False).cuda()
    init_state = torch.load(args.init, map_location='cpu', weights_only=True)
    model.load_state_dict(init_state['model'], strict=True)
    disc = PatchDiscriminator(in_ch=3, base=64).cuda()

    import lpips
    perceptual = lpips.LPIPS(net='vgg', verbose=False).cuda().eval().requires_grad_(False)

    opt_g = torch.optim.AdamW(model.parameters(), lr=args.lr_g, betas=(0.9, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.5, 0.99), weight_decay=1e-4)

    init_val = evaluate(model, validation, perceptual)
    print(f'[step 0] init_val={json.dumps(init_val["mean"])}', flush=True)
    best_lpips = init_val['mean']['masked_lpips']
    torch.save({'model': model.state_dict(), 'step': 0, 'validation': init_val['mean']}, args.out / 'best.pt')
    history = [{'step': 0, **init_val['mean']}]

    max_offset = 1024 - args.crop
    began = time.monotonic()

    for step in range(1, args.steps + 1):
        model.train()
        disc.train()
        batch = {k: [] for k in ('input', 'target', 'valid', 'horizontal', 'vertical')}
        for _ in range(args.batch):
            name = random.choice(split['train'])
            pair = pairs[name]
            pool = detail_centers[name] if random.random() < 0.60 else uniform_centers[name]
            row, col = divmod(int(random.choice(pool)), 1024)
            y = max(0, min(max_offset, row - random.randrange(args.crop)))
            x = max(0, min(max_offset, col - random.randrange(args.crop)))
            for k in batch:
                h = args.crop - 1 if k == 'vertical' else args.crop
                w = args.crop - 1 if k == 'horizontal' else args.crop
                batch[k].append(pair[k][:, y:y + h, x:x + w])
        batch = {k: torch.stack(v).cuda(non_blocking=True) for k, v in batch.items()}
        valid, target = batch['valid'], batch['target']

        # 1. Forward generator
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred = model(batch['input']).float()

        real_img = torch.where(valid, target, 0.5) * 2.0 - 1.0
        fake_img = torch.where(valid, pred.clamp(0.0, 1.0), 0.5) * 2.0 - 1.0

        # 2. Update Discriminator (hinge loss)
        opt_d.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            d_real = disc(real_img)
            d_fake = disc(fake_img.detach())
            loss_d = 0.5 * (F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean())
        loss_d.backward()
        torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
        opt_d.step()

        # 3. Update Generator (edge-weighted L1 + strong edge L1 + strong LPIPS + PatchGAN)
        opt_g.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            # Per-pixel gradient weight on GT so high-contrast strokes get 5x weight
            gx = F.pad((target[..., :, 1:] - target[..., :, :-1]).abs().mean(1, keepdim=True), (0, 1, 0, 0))
            gy = F.pad((target[..., 1:, :] - target[..., :-1, :]).abs().mean(1, keepdim=True), (0, 0, 0, 1))
            edge_w = (1.0 + 4.0 * ((gx + gy) * 5.0).clamp(0.0, 1.0)) * valid.float()
            l1_w = ((pred - target).abs() * edge_w).sum() / (3.0 * edge_w.sum().clamp_min(1.0))

            horiz = batch['horizontal'] & valid[..., :, 1:] & valid[..., :, :-1]
            vert = batch['vertical'] & valid[..., 1:, :] & valid[..., :-1, :]
            loss_edge = edge_l1(pred, target, horiz, vert)
            loss_lp = masked_perceptual(perceptual, pred, target, valid)

            # Warm in GAN loss after step 100 so D stabilizes first
            gan_w = args.gan_weight if step >= 100 else 0.0
            if gan_w > 0.0:
                loss_g_adv = -disc(fake_img).mean()
            else:
                loss_g_adv = pred.new_zeros(())

            # Optional flat-region TV smoothness: suppresses GAN ripples on flat areas without blurring edges
            if args.flat_tv > 0.0:
                flat_h = horiz & ((target[..., :, 1:] - target[..., :, :-1]).abs().mean(1, keepdim=True) < 0.02)
                flat_v = vert & ((target[..., 1:, :] - target[..., :-1, :]).abs().mean(1, keepdim=True) < 0.02)
                tv_h = ((pred[..., :, 1:] - pred[..., :, :-1]).abs() * flat_h).sum() / (3.0 * flat_h.sum().clamp_min(1.0))
                tv_v = ((pred[..., 1:, :] - pred[..., :-1, :]).abs() * flat_v).sum() / (3.0 * flat_v.sum().clamp_min(1.0))
                loss_flat_tv = 0.5 * (tv_h + tv_v)
            else:
                loss_flat_tv = pred.new_zeros(())

            loss_g = (
                l1_w
                + args.edge_weight * loss_edge
                + args.lpips_weight * loss_lp
                + gan_w * loss_g_adv
                + args.flat_tv * loss_flat_tv
            )

        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_g.step()

        if step % 100 == 0:
            print(
                f'[step {step:4d}/{args.steps}] l1={float(l1_w*255):.2f} edge={float(loss_edge*255):.2f} '
                f'lp={float(loss_lp):.4f} d={float(loss_d):.3f} adv={float(loss_g_adv):.3f} '
                f't={time.monotonic()-began:.0f}s',
                flush=True,
            )

        if step % 250 == 0 or step == args.steps:
            val = evaluate(model, validation, perceptual)
            m = val['mean']
            history.append({'step': step, **m})
            print(f'>>> VAL step {step}: mae={m["masked_mae"]:.3f} lpips={m["masked_lpips"]:.5f}', flush=True)
            torch.save({'model': model.state_dict(), 'step': step, 'validation': m}, args.out / 'latest.pt')
            if m['masked_lpips'] < best_lpips and m['masked_mae'] < 9.5:
                best_lpips = m['masked_lpips']
                torch.save({'model': model.state_dict(), 'step': step, 'validation': m}, args.out / 'best.pt')
                print(f'    NEW BEST lpips={best_lpips:.5f}', flush=True)
            save_json(args.out / 'history.json', {'args': {k: str(v) for k, v in vars(args).items()}, 'history': history})

    print(f'Done in {(time.monotonic()-began)/60:.1f}m. Best val LPIPS={best_lpips:.5f}', flush=True)


if __name__ == '__main__':
    main()

