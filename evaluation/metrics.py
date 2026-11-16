"""Frozen surface-color evaluation conventions shared with earlier experiments."""

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import Resize
from utils.metric_utils.psnr_ssmi import calculate_psnr_batch, calculate_ssim_batch

def sample_texture(image, uv, flip_v=True):
    """OBJ UV -> bilinear image RGB, align_corners=False, border padding."""
    uv = np.asarray(uv) % 1
    x = uv[:, 0] * image.shape[1] - .5
    y = ((1 - uv[:, 1]) if flip_v else uv[:, 1]) * image.shape[0] - .5
    x = x.clip(0, image.shape[1] - 1)
    y = y.clip(0, image.shape[0] - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, image.shape[1] - 1), np.minimum(y0 + 1, image.shape[0] - 1)
    a, b = (x - x0)[:, None], (y - y0)[:, None]
    return ((1-a)*(1-b)*image[y0, x0] + a*(1-b)*image[y0, x1]
            + (1-a)*b*image[y1, x0] + a*b*image[y1, x1])

def color_metrics(texture, cache):
    clipped = texture.clip(0, 1)*255
    bottom_up = clipped[::-1]
    ij = cache['atlas_ij']
    error_uv = np.abs(bottom_up[ij[:, 0], ij[:, 1]]-cache['target_uv']).mean(1)
    samples = sample_texture(clipped, cache['sample_uv'])
    error_surface = np.abs(samples-cache['target_surface']).mean(1)
    return {'surface_mae': float(error_surface.mean()),
            'trusted_surface_mae': float(error_surface[cache['trusted_surface']].mean()),
            'all_uv_mae': float(error_uv.mean()),
            'changed_uv_mae': float(error_uv[cache['changed_uv']].mean()),
            'changed_surface_mae': float(error_surface[cache['changed_surface']].mean())}, samples


def views(folder):
    """data/run_evaluation.imread + Resize to 512: float CHW in [0,1], plus foreground mask."""
    imgs,masks=[],[]
    for i in range(1,21):
        a=np.array(Image.open(folder/f'albedo_{i:03d}.png').convert('RGBA'));fg=a[...,3]>0
        a=a[...,:3].copy();a[~fg]=(0,255,0)
        t=Resize((512,512))(torch.tensor(a.transpose(2,0,1)/255.0))
        imgs.append(t.numpy());masks.append(Resize((512,512))(torch.tensor(fg[None]*1.0))[0].numpy()>.5)
    return np.stack(imgs),np.stack(masks)


def score(gt,pred,lpips_fn):
    if len(gt)==0 or gt.shape!=pred.shape:raise ValueError('Need matching nonempty image batches')
    u8=lambda x:(x*255).round().astype(np.uint8).transpose(0,2,3,1)
    distances=[]
    with torch.no_grad():
        for start in range(0,len(gt),4):
            a=torch.tensor(pred[start:start+4]).float().cuda()*2-1
            b=torch.tensor(gt[start:start+4]).float().cuda()*2-1
            distances.extend(lpips_fn(a,b).flatten().cpu().tolist())
    return {'PSNR':float(calculate_psnr_batch(u8(gt),u8(pred))),'SSIM':float(calculate_ssim_batch(u8(gt),u8(pred))),'LPIPS':float(np.mean(distances))}


def render(obj,out,cams,ctx):
    from utils.camera_utils import render_textured_mesh
    with torch.no_grad():render_textured_mesh(str(obj),cams,'cuda',str(out),ctx,texture_flip_v=False)
    return out


def paired_summary(chosen):
    if not chosen: raise ValueError('No paired objects')
    keys = ('PSNR', 'SSIM', 'LPIPS')
    indices = np.random.default_rng(417).integers(len(chosen), size=(10000, len(chosen)))
    deltas = {key: np.array([r['candidate'][key]-r['baseline'][key] for r in chosen]) for key in keys}
    return {'objects': len(chosen),
        'baseline_mean': {key: float(np.mean([r['baseline'][key] for r in chosen])) for key in keys},
        'candidate_mean': {key: float(np.mean([r['candidate'][key] for r in chosen])) for key in keys},
        'improved_objects': {key: int(np.sum(deltas[key]*(-1 if key == 'LPIPS' else 1) > 0)) for key in keys},
        'paired_mean_delta_95pct_bootstrap_ci': {key: np.quantile(deltas[key][indices].mean(1), [.025, .975]).tolist() for key in keys}}
