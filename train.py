"""Train AnchorTex Conditional UV Flow Matching (Self-Rollout Adversarial Rectified Flow) on 173 GSO objects."""
import argparse
import json
from pathlib import Path
import random
import sys
import time

import lpips
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
RUNTIME = Path('/media/data2/liyh/AnchorTex/runtime')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from losses import edge_l1, masked_l1, masked_perceptual
from models.flow import UVBridgeFlow
from utils.files import save_json


class PatchDiscriminator(nn.Module):
    """Lightweight Spectral-Norm PatchGAN discriminator for endpoint flow regularization."""

    def __init__(self, in_ch: int = 3, base: int = 64):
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def compute_gradient_map(target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    gx = F.pad((target[:, :, 1:] - target[:, :, :-1]).abs().mean(0, keepdim=True), (0, 1, 0, 0))
    gy = F.pad((target[:, 1:, :] - target[:, :-1, :]).abs().mean(0, keepdim=True), (0, 0, 0, 1))
    return ((gx + gy) * valid.float()).squeeze(0)


@torch.no_grad()
def rollout_ode_state(model: UVBridgeFlow, cond: torch.Tensor, k_steps: int, total_steps: int, jitter: float = 0.005):
    """Roll out k_steps of Euler ODE from X_0 (t=0) to t = k_steps / total_steps."""
    b = cond.shape[0]
    x = cond[:, :3].clone()
    fg = cond[:, 7:8]
    if k_steps == 0:
        return x, torch.zeros((b,), device=cond.device, dtype=torch.float32)

    dt = 1.0 / float(total_steps)
    was_training = model.training
    model.eval()
    for s in range(k_steps):
        t_s = torch.full((b,), s * dt, device=cond.device, dtype=cond.dtype)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            v = model.velocity(x, t_s, cond).float()
        x = (x + dt * v).clamp(0.0, 1.0)
        x = torch.where(fg > 0.5, x, cond[:, :3])
    if was_training:
        model.train()

    if jitter > 0.0:
        x = (x + torch.randn_like(x) * jitter * fg).clamp(0.0, 1.0)
        x = torch.where(fg > 0.5, x, cond[:, :3])
    t_now = torch.full((b,), k_steps * dt, device=cond.device, dtype=torch.float32)
    return x, t_now


@torch.no_grad()
def evaluate_flow(model: UVBridgeFlow, pairs: dict, perceptual, steps_list=(1, 2, 4)) -> dict:
    model.eval()
    out = {}
    for n_steps in steps_list:
        rows = []
        for name, pair in pairs.items():
            cond = pair['input'][None].cuda()
            target, valid = pair['target'][None].cuda(), pair['valid'][None].cuda()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                pred = model.sample_ode(cond, steps=n_steps).float().clamp(0.0, 1.0)
                lp = masked_perceptual(perceptual, pred, target, valid)
            rows.append({
                'object': name,
                'masked_mae': float(masked_l1(pred, target, valid) * 255.0),
                'masked_lpips': float(lp),
            })
        out[f'steps_{n_steps}'] = {
            'masked_mae': float(np.mean([r['masked_mae'] for r in rows])),
            'masked_lpips': float(np.mean([r['masked_lpips'] for r in rows])),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description='Train Conditional UV Flow Matching on 173 GSO objects')
    parser.add_argument(
        '--data',
        type=Path,
        default=RUNTIME / 'datasets/derived/uv_surface_restoration_pairs_expanded_v1',
    )
    parser.add_argument(
        '--init',
        type=Path,
        default=RUNTIME / 'runs/uv_bridge_flow_173_v1/latest.pt',
    )
    parser.add_argument(
        '--out',
        type=Path,
        default=RUNTIME / 'runs/uv_adv_flow_173_v2',
    )
    parser.add_argument('--steps', type=int, default=3200)
    parser.add_argument('--polish-start', type=int, default=2000)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--crop', type=int, default=192)
    parser.add_argument('--lr-g', type=float, default=3.0e-5)
    parser.add_argument('--lr-d', type=float, default=1.0e-4)
    parser.add_argument('--lpips-weight', type=float, default=0.35)
    parser.add_argument('--edge-weight', type=float, default=0.50)
    parser.add_argument('--seed', type=int, default=417)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    split = json.loads((args.data / 'protocol.json').read_text())
    pairs, uniform_centers, detail_centers = {}, {}, {}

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

    model = UVBridgeFlow().cuda()
    if args.init.exists():
        init_ckpt = torch.load(args.init, map_location='cpu', weights_only=True)
        if 'net.patch_embed.proj.weight' in init_ckpt['model'] and init_ckpt['model']['net.patch_embed.proj.weight'].shape[1] == 8:
            model.load_warmstart_from_restormer(init_ckpt['model'])
        else:
            model.load_state_dict(init_ckpt['model'], strict=True)

    disc = PatchDiscriminator(in_ch=3, base=64).cuda()
    perceptual = lpips.LPIPS(net='vgg', verbose=False).cuda().eval().requires_grad_(False)

    opt_g = torch.optim.AdamW(model.parameters(), lr=args.lr_g, betas=(0.9, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.5, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=5e-6)

    init_val = evaluate_flow(model, validation, perceptual, steps_list=(1, 2, 4))
    best_lpips = init_val['steps_4']['masked_lpips']
    torch.save({'model': model.state_dict(), 'step': 0, 'validation': init_val}, args.out / 'best.pt')
    history = [{'step': 0, **init_val}]

    max_offset = 1024 - args.crop
    began = time.monotonic()
    rollout_choices = [(0, 4), (0, 4), (1, 2), (1, 4), (2, 4), (3, 4)]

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

        cond, x_1, valid = batch['input'], batch['target'], batch['valid']
        fg = cond[:, 7:8]

        k_sub, tot_sub = random.choice(rollout_choices)
        x_t, t = rollout_ode_state(model, cond, k_steps=k_sub, total_steps=tot_sub, jitter=0.005 if k_sub > 0 else 0.0)
        t_view = t.view(-1, 1, 1, 1)

        if step < 100:
            gan_w, flat_tv_w = 0.0, 0.04
        elif step <= args.polish_start:
            gan_w, flat_tv_w = 0.038, 0.04
        else:
            prog = (step - args.polish_start) / max(1, args.steps - args.polish_start)
            gan_w = 0.038 * (1.0 - prog) + 0.012 * prog
            flat_tv_w = 0.04 * (1.0 - prog) + 0.25 * prog

        with torch.autocast('cuda', dtype=torch.bfloat16):
            v_pred = model.velocity(x_t, t, cond).float()
            x_1_hat = torch.where(fg > 0.5, x_t + (1.0 - t_view) * v_pred, cond[:, :3])

        real_img = torch.where(valid, x_1, 0.5) * 2.0 - 1.0
        fake_img = torch.where(valid, x_1_hat.clamp(0.0, 1.0), 0.5) * 2.0 - 1.0

        opt_d.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss_d = 0.5 * (F.relu(1.0 - disc(real_img)).mean() + F.relu(1.0 + disc(fake_img.detach())).mean())
        loss_d.backward()
        torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
        opt_d.step()

        opt_g.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            gx = F.pad((x_1[..., :, 1:] - x_1[..., :, :-1]).abs().mean(1, keepdim=True), (0, 1, 0, 0))
            gy = F.pad((x_1[..., 1:, :] - x_1[..., :-1, :]).abs().mean(1, keepdim=True), (0, 0, 0, 1))
            edge_w = (1.0 + 4.0 * ((gx + gy) * 5.0).clamp(0.0, 1.0)) * valid.float()
            loss_fm = ((x_1_hat - x_1).abs() * edge_w).sum() / (3.0 * edge_w.sum().clamp_min(1.0))

            horiz = batch['horizontal'] & valid[..., :, 1:] & valid[..., :, :-1]
            vert = batch['vertical'] & valid[..., 1:, :] & valid[..., :-1, :]
            loss_edge = edge_l1(x_1_hat, x_1, horiz, vert)
            loss_lp = masked_perceptual(perceptual, x_1_hat.clamp(0.0, 1.0), x_1, valid)
            loss_adv = -disc(fake_img).mean() if gan_w > 0.0 else x_1_hat.new_zeros(())

            flat_h = horiz & ((x_1[..., :, 1:] - x_1[..., :, :-1]).abs().mean(1, keepdim=True) < 0.02)
            flat_v = vert & ((x_1[..., 1:, :] - x_1[..., :-1, :]).abs().mean(1, keepdim=True) < 0.02)
            tv_h = ((x_1_hat[..., :, 1:] - x_1_hat[..., :, :-1]).abs() * flat_h).sum() / (3.0 * flat_h.sum().clamp_min(1.0))
            tv_v = ((x_1_hat[..., 1:, :] - x_1_hat[..., :-1, :]).abs() * flat_v).sum() / (3.0 * flat_v.sum().clamp_min(1.0))
            loss_flat_tv = 0.5 * (tv_h + tv_v)

            loss_g = loss_fm + args.edge_weight * loss_edge + args.lpips_weight * loss_lp + gan_w * loss_adv + flat_tv_w * loss_flat_tv

        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_g.step()
        sched_g.step()

        if step % 100 == 0:
            print(f'[step {step:4d}/{args.steps}] fm={loss_fm.item() * 255:.2f} lp={loss_lp.item():.4f} t={time.monotonic() - began:.0f}s', flush=True)

        if step % 400 == 0 or step == args.polish_start or step == args.steps:
            val = evaluate_flow(model, validation, perceptual, steps_list=(1, 2, 4))
            history.append({'step': step, **val})
            torch.save({'model': model.state_dict(), 'step': step, 'validation': val}, args.out / 'latest.pt')
            if val['steps_4']['masked_lpips'] < best_lpips and val['steps_4']['masked_mae'] < 9.2:
                best_lpips = val['steps_4']['masked_lpips']
                torch.save({'model': model.state_dict(), 'step': step, 'validation': val}, args.out / 'best.pt')
            save_json(args.out / 'history.json', {'args': {k: str(v) for k, v in vars(args).items()}, 'history': history})


if __name__ == '__main__':
    main()
