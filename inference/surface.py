"""Train a point-conditioned DiffusionNet color field and compare on three meshes."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix, eye
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path('/media/data2/liyh/AnchorTex/runtime')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(RUNTIME / 'upstream/diffusion-net/src'))

from diffusion_net.geometry import get_operators
from diffusion_net.layers import DiffusionNet
from utils.files import save_json, sha256
from utils.geometry import closest
from utils.other_utils import read_ply_xyzrgb

OBJECTS = ['Crosley_Alarm_Clock_Vintage_Metal', 'Ecoforms_Cup_B4_SAN', 'Embark_Lunch_Cooler_Blue']
BASELINE = ROOT / 'output/baseline'
POSTPROCESS = RUNTIME / 'runs/uv_input_frame_expanded_holdouts_v1'
PAIRS = RUNTIME / 'datasets/derived/uv_restoration_pairs_input_frame_v1'
RAW = ROOT / 'datasets/google_scanned_objects/pc_ply'
RES = 1024
SEED = 417
EIGEN = 96
QUERIES = 32768
NEIGHBORS = 32
OBS_LOSS = .30


def save_mesh(texture, foreground, source, destination):
    """原样复制几何和 UV；仅给 UV 岛外填充边缘颜色，避免纹理采样产生黑边。"""
    destination.mkdir(parents=True, exist_ok=True)
    for suffix in ('.obj', '.mtl'):
        filename = f'model_normalized{suffix}'
        shutil.copy2(source / filename, destination / filename)
        assert (source / filename).read_bytes() == (destination / filename).read_bytes()
    rgb = texture.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    mask = foreground[0].cpu().numpy()
    assert mask.any() and np.isfinite(rgb).all()
    indices = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    rgb[~mask] = rgb[indices[0][~mask], indices[1][~mask]]
    path = destination / 'model_normalized.png'
    Image.fromarray((rgb[::-1] * 255).round().astype(np.uint8)).save(path)
    decoded = np.array(Image.open(path).convert('RGB'))[::-1].copy() / 255.
    assert np.abs(decoded - rgb).max() <= .5 / 255 + 1e-6, 'Saved texture orientation or quantization changed'
    return torch.as_tensor(decoded, device=texture.device, dtype=torch.float32).permute(2, 0, 1)


def read_mesh(path):
    """Keep the original position indices across UV seams; no material is loaded."""
    vertices, uvs, faces, uv_faces = [], [], [], []
    with path.open() as stream:
        for line in stream:
            row = line.split()
            if not row:
                continue
            if row[0] == 'v':
                vertices.append([float(x) for x in row[1:4]])
            elif row[0] == 'vt':
                uvs.append([float(x) for x in row[1:3]])
            elif row[0] == 'f':
                vertex_and_uv = [corner.split('/')[:2] for corner in row[1:]]
                faces.append([int(v) - 1 for v, _ in vertex_and_uv])
                uv_faces.append([int(uv) - 1 for _, uv in vertex_and_uv])
    vertices, uvs = (np.asarray(x, dtype=np.float32) for x in (vertices, uvs))
    faces, uv_faces = (np.asarray(x, dtype=np.int64) for x in (faces, uv_faces))
    assert faces.ndim == 2 and faces.shape[1] == 3 and faces.shape == uv_faces.shape
    assert faces.min() >= 0 and faces.max() < len(vertices)
    assert uv_faces.min() >= 0 and uv_faces.max() < len(uvs)
    return vertices, faces, uvs, uv_faces


def face_neighborhood(faces):
    """Find up to four edge hops, keeping connections across UV chart boundaries."""
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    same = (edges[order[1:]] == edges[order[:-1]]).all(1)
    a, b = order[:-1][same] // 3, order[1:][same] // 3
    same_group = np.r_[False, same[:-1]] | np.r_[same[1:], False]
    unambiguous = ~same_group[same]
    a, b = a[unambiguous], b[unambiguous]
    n = len(faces)
    graph = eye(n, dtype=bool, format='csr') + coo_matrix(
        (np.ones(2 * len(a), dtype=bool), (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    reach = graph @ graph
    reach = (reach @ reach).tocoo()
    return np.sort(reach.row.astype(np.int64) * n + reach.col)


class Surface:
    def __init__(self, name, context, custom_points=None, obj_path=None):
        if obj_path is not None:
            self.obj = Path(obj_path)
            self.folder = self.obj.parent.parent
        else:
            self.folder = BASELINE / 'meshes' / name
            self.obj = self.folder / 'models/model_normalized.obj'
        self.vertices, self.faces, uvs, uv_faces = read_mesh(self.obj)
        if custom_points is None:
            xyz, colors = read_ply_xyzrgb(str(RAW / f'{name}.ply'))
            expected, _ = read_ply_xyzrgb(str(self.folder / 'input_pc.ply'))
            normalized = (xyz - (xyz.min(0) + xyz.max(0)) / 2) / np.ptp(xyz, axis=0).max()
            np.testing.assert_allclose(normalized, expected, atol=1e-6, rtol=0)
            assert xyz.shape == colors.shape == (30000, 3)
            self.colors = (colors / 255).astype(np.float32)
        else:
            normalized, rgb = custom_points
            normalized = np.asarray(normalized, dtype=np.float32)
            rgb = np.asarray(rgb, dtype=np.float32)
            self.colors = (rgb / 255.0 if rgb.max() > 1.5 else rgb).astype(np.float32)
        point_faces, bary = closest(self.vertices, self.faces, normalized)
        corners = self.faces[point_faces]
        self.points = (self.vertices[corners] * bary[..., None]).sum(1)
        self.point_faces = point_faces
        self.point_bary = bary
        self.confidence = np.exp(-np.square(np.linalg.norm(normalized - self.points, axis=1) / .01))
        self.tree = cKDTree(self.points)
        self.reach = face_neighborhood(self.faces)
        n = len(self.faces)
        self.vertex_reach = np.unique(self.faces[self.reach // n] * n + (self.reach % n)[:, None])
        self.point_corners_cuda = torch.from_numpy(corners).cuda()
        self.point_bary_cuda = torch.from_numpy(bary).cuda()

        vertices = torch.from_numpy(self.vertices)
        faces = torch.from_numpy(self.faces)
        frames, mass, _, evals, evecs, grad_x, grad_y = get_operators(vertices, faces, k_eig=EIGEN)
        self.operators = tuple(t.cuda() for t in (mass, evals, evecs, grad_x, grad_y))
        from utils.harmonic import build_mesh_laplacian, harmonic_vertex_colors
        lap, n_comp, labels = build_mesh_laplacian(len(self.vertices), self.faces)
        rgb, support_1d = harmonic_vertex_colors(lap, n_comp, labels, corners, bary, self.colors, self.confidence, smoothness=0.05)
        support = support_1d[:, None]
        self.features = torch.cat((vertices, frames[:, 2], torch.from_numpy(rgb),
                                   torch.from_numpy(np.log1p(support))), 1).cuda()
        self.raw_points = tuple(torch.as_tensor(a, device='cuda', dtype=torch.float32)
                                for a in (self.points, self.colors, self.confidence))

        import nvdiffrast.torch as dr
        uv = torch.from_numpy(uvs).cuda()
        clip = torch.cat((uv * 2 - 1, torch.zeros_like(uv[:, :1]), torch.ones_like(uv[:, :1])), 1)
        self.raster = dr.rasterize(context, clip[None].contiguous(), torch.from_numpy(uv_faces).int().cuda(),
                                   resolution=[RES, RES], grad_db=False)[0][0].cpu()
        self.mask = self.raster[..., 3] > 0
        assert self.mask.any()

    def queries(self, rows, cols):
        raster = self.raster[rows, cols]
        face = raster[:, 3].long().numpy() - 1
        assert (face >= 0).all()
        bary = torch.cat((raster[:, :2], 1 - raster[:, :2].sum(1, keepdim=True)), 1).numpy()
        return self.queries_at(face, bary)

    def queries_at(self, face, bary):
        corners = self.faces[face]
        pos = (self.vertices[corners] * bary[..., None]).sum(1)
        _, index = self.tree.query(pos, k=NEIGHBORS, workers=2)
        keys = corners[:, :, None] * len(self.faces) + self.point_faces[index][:, None, :]
        offsets = np.searchsorted(self.vertex_reach, keys).clip(max=len(self.vertex_reach) - 1)
        allowed = self.vertex_reach[offsets] == keys
        affinity = (allowed * bary[:, :, None].clip(0, 1)).sum(1).astype(np.float32)
        return tuple(torch.from_numpy(a) for a in (corners, bary, pos, index, affinity))


class ColorField(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = DiffusionNet(C_in=10, C_out=48, C_width=48, N_block=4, dropout=False)
        for block in self.encoder.blocks:
            nn.init.constant_(block.diffusion.diffusion_time, 1e-4)
        self.base_rgb = nn.Sequential(nn.Linear(51, 64), nn.SiLU(), nn.Linear(64, 3))
        nn.init.zeros_(self.base_rgb[-1].weight)
        nn.init.zeros_(self.base_rgb[-1].bias)

    def encode(self, surface):
        mass, evals, evecs, grad_x, grad_y = surface.operators
        features = self.encoder(surface.features, mass, evals=evals, evecs=evecs, gradX=grad_x, gradY=grad_y)
        point_base = self.base_color(surface, features, surface.point_corners_cuda, surface.point_bary_cuda)
        return features, surface.raw_points[1] - point_base

    def base_color(self, surface, features, corners, bary):
        bary = bary[..., None]
        latent = (features[corners] * bary).sum(1)
        coarse = (surface.features[corners, 6:9] * bary).sum(1)
        return coarse + .35 * self.base_rgb(torch.cat((latent, coarse), 1)).tanh()

    @staticmethod
    def detail_weights(surface, pos, point_id, affinity):
        points, rgb, confidence = surface.raw_points
        d2 = (points[point_id] - pos[:, None]).square().sum(-1)
        evidence = affinity * confidence[point_id] * (1 - d2 / .018**2).clamp_min(0).square()
        nearby = rgb[point_id]
        mean = (nearby * evidence[..., None]).sum(1) / evidence.sum(1, keepdim=True).clamp_min(1e-8)
        spread = ((nearby - mean[:, None]).square().mean(-1) * evidence).sum(1)
        spread = (spread / evidence.sum(1).clamp_min(1e-8)).clamp_min(1e-8).sqrt()
        width = .007 - .003 * (spread / .14).clamp(0, 1)
        return evidence * (-.5 * d2 / width[:, None].square()).exp() / (1 + d2 / .0025**2).square()

    def query(self, surface, encoded, query):
        corners, bary, pos, point_id, affinity = query
        features, point_residual = encoded
        base = self.base_color(surface, features, corners, bary)
        weights = self.detail_weights(surface, pos, point_id, affinity)
        correction = (point_residual[point_id] * weights[..., None]).sum(1) / (weights.sum(1, keepdim=True) + .035)
        return base + correction


def training_sample(surface, name, rng):
    folder = PAIRS / name
    audit = json.loads((folder / 'complete.json').read_text())['source_sha256']
    for source in (surface.obj, surface.folder / 'input_pc.ply', RAW / f'{name}.ply'):
        assert sha256(source) == audit[str(source.resolve())], source
    pair = torch.load(folder / 'pair.pt', map_location='cpu', weights_only=True, mmap=True)
    valid = pair['valid'][0].bool()
    assert valid.shape == surface.mask.shape and int((valid & ~surface.mask).sum()) <= 20, name
    rows, cols = (valid & surface.mask).nonzero(as_tuple=True)
    sel = rng.choice(len(rows), min(QUERIES, len(rows)), replace=False)
    rows, cols = rows[sel], cols[sel]
    return surface.queries(rows, cols), pair['target'][:, rows, cols].T.contiguous()


def train(model, split, context, steps, checkpoint):
    rng = np.random.default_rng(SEED)
    obs_rng = np.random.default_rng(SEED)
    prepared = {}
    observations = {}
    for name in split['train'] + split['validation']:
        surface = Surface(name, context)
        query, target = training_sample(surface, name, rng)
        surface.raster = None
        prepared[name] = surface, tuple(t.cuda() for t in query), target.cuda()
        if name in split['train']:
            valid = np.flatnonzero(surface.confidence >= .8)
            assert len(valid) > 0, f'No reliable RGB observations: {name}'
            idx = obs_rng.choice(valid, size=min(8192, len(valid)), replace=False)
            query = surface.queries_at(surface.point_faces[idx], surface.point_bary[idx])
            observations[name] = tuple(t.cuda() for t in query), torch.from_numpy(surface.colors[idx]).cuda()
        print('READY', name, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-4)
    history = []
    best = float('inf')
    for step in range(1, steps + 1):
        name = rng.choice(split['train'])
        surface, query, target = prepared[name]
        pick = rng.integers(len(target), size=4096)
        encoded = model.encode(surface)
        prediction = model.query(surface, encoded, tuple(x[pick] for x in query))
        known_query, known_rgb = observations[name]
        point_ids = obs_rng.integers(len(known_rgb), size=512)
        known = model.query(surface, encoded, tuple(x[point_ids] for x in known_query))
        loss = F.l1_loss(prediction, target[pick]) + OBS_LOSS * F.smooth_l1_loss(known, known_rgb[point_ids], beta=.02)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite RGB loss at {step}')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        anneal.step()
        if step % 500 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                errors = []
                for name in split['validation']:
                    surface, query, target = prepared[name]
                    estimate = model.query(surface, model.encode(surface), tuple(t[:8192] for t in query))
                    errors.append(float((estimate.clamp(0, 1) - target[:8192]).abs().mean()) * 255)
                mean = float(np.mean(errors))
            history.append({'step': step, 'mae_rgb255': mean})
            print('VALIDATION', history[-1], flush=True)
            if mean < best:
                best = mean
                torch.save({'model': model.state_dict(), 'step': step}, checkpoint)
            model.train()
    return history


@torch.no_grad()
def export(model, name, context, destination):
    surface = Surface(name, context)
    latent = model.encode(surface)
    rows, cols = surface.mask.nonzero(as_tuple=True)
    texture = torch.zeros((3, RES, RES), device='cuda')
    for row, col in zip(rows.split(8192), cols.split(8192)):
        query = tuple(x.cuda() for x in surface.queries(row, col))
        texture[:, row, col] = model.query(surface, latent, query).clamp(0, 1).T
    return save_mesh(texture, surface.mask[None], surface.obj.parent, destination)


@torch.no_grad()
def prepare_stage2(checkpoint_path, pairs_out, stage1_out):
    from data.splits import validate_uv_training_split
    import nvdiffrast.torch as dr

    split = json.loads((PAIRS / 'protocol.json').read_text())
    original = json.loads((RUNTIME / 'datasets/derived/training_pairs_256/split.json').read_text())
    independent = json.loads((RUNTIME / 'datasets/gso_independent_v1/split.json').read_text())
    validate_uv_training_split(split, original, independent)

    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    context = dr.RasterizeCudaContext(device='cuda')
    model = ColorField().cuda().eval().requires_grad_(False)
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model.load_state_dict(ckpt['model'], strict=True)
    ckpt_sha = sha256(checkpoint_path)

    pairs_out.mkdir(parents=True, exist_ok=True)
    stage1_out.mkdir(parents=True, exist_ok=True)
    pair_protocol = {
        **split,
        'inputs': 'DiffusionNet v2 Stage-1 surface RGB + point-color bilinear splat RGB + known mask + UV foreground',
        'stage1_checkpoint': str(checkpoint_path.resolve()),
        'stage1_checkpoint_sha256': ckpt_sha,
        'stage1_selected_step': ckpt['step'],
    }
    save_json(pairs_out / 'protocol.json', pair_protocol)

    holdout_names = split['validation'] + split['probe']
    all_names = split['train'] + holdout_names
    for name in all_names:
        dest_mesh = stage1_out / 'meshes' / name
        models_dir = dest_mesh / 'models'
        if (models_dir / 'model_normalized.png').is_file():
            decoded = np.array(Image.open(models_dir / 'model_normalized.png').convert('RGB'))[::-1].copy() / 255.
            saved_tex = torch.from_numpy(decoded).permute(2, 0, 1).float()
        else:
            saved_tex = export(model, name, context, models_dir).cpu()
        src_pc = BASELINE / 'meshes' / name / 'input_pc.ply'
        dst_pc = dest_mesh / 'input_pc.ply'
        if not dst_pc.is_file():
            shutil.copy2(src_pc, dst_pc)

        if name in split['train'] + split['validation']:
            pair_folder = pairs_out / name
            pair_folder.mkdir(exist_ok=True)
            if not (pair_folder / 'pair.pt').is_file():
                base_pair = torch.load(PAIRS / name / 'pair.pt', map_location='cpu', weights_only=True)
                inp = base_pair['input'].clone()
                inp[0:3] = saved_tex
                new_pair = {
                    'input': inp,
                    'target': base_pair['target'],
                    'valid': base_pair['valid'],
                    'horizontal': base_pair['horizontal'],
                    'vertical': base_pair['vertical'],
                }
                tmp = pair_folder / 'pair.tmp'
                torch.save(new_pair, tmp)
                tmp.replace(pair_folder / 'pair.pt')
                base_audit = json.loads((PAIRS / name / 'complete.json').read_text())
                save_json(pair_folder / 'complete.json', {**base_audit, 'stage1_checkpoint_sha256': ckpt_sha})
        print('STAGE1_READY', name, flush=True)

    save_json(
        pairs_out / 'complete.json',
        {'objects': len(split['train']) + len(split['validation']), 'train': len(split['train']), 'validation': len(split['validation'])},
    )
    save_json(
        stage1_out / 'protocol.json',
        {'method': 'DiffusionNet v2 Stage-1 surface color field', 'objects': holdout_names, 'checkpoint_sha256': ckpt_sha},
    )
    save_json(stage1_out / 'complete.json', {'objects': len(holdout_names)})



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--steps', type=int, default=2500)
    parser.add_argument('--checkpoint', type=Path, help='Existing Stage-1 DiffusionNet checkpoint for Stage-2 preparation')
    parser.add_argument('--prepare-pairs', type=Path, help='Output directory for Stage-2 UV training pairs')
    parser.add_argument('--stage1-out', type=Path, help='Output directory for Stage-1 exported meshes')
    args = parser.parse_args()
    if args.checkpoint is not None:
        if args.prepare_pairs is None or args.stage1_out is None:
            parser.error('--checkpoint requires --prepare-pairs and --stage1-out')
        prepare_stage2(args.checkpoint.resolve(), args.prepare_pairs.resolve(), args.stage1_out.resolve())
        return
    if args.out is None:
        parser.error('--out is required when training Stage-1')
    if args.steps < 1:
        parser.error('--steps must be positive')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(p.name != 'run.log' for p in out.iterdir()):
        raise FileExistsError(f'Choose a new output folder: {out}')
    from data.splits import validate_uv_training_split
    split = json.loads((PAIRS / 'protocol.json').read_text())
    original = json.loads((RUNTIME / 'datasets/derived/training_pairs_256/split.json').read_text())
    independent = json.loads((RUNTIME / 'datasets/gso_independent_v1/split.json').read_text())
    validate_uv_training_split(split, original, independent)
    assert split['target_frame'] == 'input' and set(OBJECTS) == set(split['probe'])

    import diffusion_net
    import nvdiffrast.torch as dr
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    context = dr.RasterizeCudaContext(device='cuda')
    model = ColorField().cuda()
    implementation = Path(diffusion_net.__file__).parent
    protocol = {'objects': OBJECTS, 'train': split['train'], 'validation': split['validation'],
                'seed': SEED, 'steps': args.steps, 'target_pairs': str(PAIRS),
                'method': 'DiffusionNet continuous surface base and tapered point residuals with vertex-interpolated topology weights',
                'geometry': 'same POCO meshes and UVs across predictions',
                'target': 'existing valid reference UV colors used for supervised training only',
                'inference_inputs': 'raw XYZRGB, OBJ geometry, and UV indices for export',
                'settings': {'eigenvectors': EIGEN, 'blocks': 4, 'width': 48, 'rgb_neighbors': NEIGHBORS,
                             'surface_edge_hops': 4, 'queries_per_object': QUERIES, 'kernel_radius': .018,
                             'bandwidth': [.004, .007], 'observation_weight': OBS_LOSS},
                'upstream': 'https://github.com/nmwsharp/diffusion-net',
                'upstream_sha256': {f: sha256(implementation / f) for f in ('layers.py', 'geometry.py')},
                'runner_sha256': sha256(Path(__file__))}
    save_json(out / 'protocol.json', protocol)
    t0 = time.monotonic()
    checkpoint = out / 'best.pt'
    history = train(model, split, context, args.steps, checkpoint)
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(weights['model'])
    model.eval()
    for name in OBJECTS:
        destination = out / '30k' / name / 'surface/models'
        export(model, name, context, destination)
        print('EXPORTED', name, flush=True)
    del model
    torch.cuda.empty_cache()

    from evaluation.metrics import render, score, views
    from utils.camera_utils import create_cameras
    import lpips
    metric = lpips.LPIPS(net='vgg', verbose=False).cuda().eval()
    cameras, *_ = create_cameras(num_views=20, distance=1.6, res=1024,
                                 distribution='self_defined', device='cuda')
    previous = json.loads((POSTPROCESS / 'baseline_comparison.json').read_text())
    old = {row['object']: row for row in previous['per_object'] if row['mode'] == 'uv_projected'}
    rows = []
    with TemporaryDirectory(prefix='anchortex-surface-render-') as work:
        work = Path(work)
        save_json(work / 'protocol.json', protocol)
        for name in OBJECTS:
            dest = out / '30k' / name / 'surface/models/model_normalized.obj'
            path = work / '30k' / name / 'surface/rendered_baseline_protocol'
            render(dest, path, cameras, context)
            gt, _ = views(BASELINE / 'rendered/gt' / name)
            pred, _ = views(path)
            rows.append({'object': name, 'baseline': old[name]['baseline'], 'postprocess': old[name]['candidate'],
                         'surface': score(gt, pred, metric)})
            print('METRICS', rows[-1], flush=True)
        subprocess.run([sys.executable, str(ROOT / 'evaluation/compare.py'), '--run', str(work),
                        '--baseline', str(BASELINE), '--postprocess', str(POSTPROCESS), '--out', str(out),
                        '--mode', 'surface', '--label', 'DiffusionNet'], check=True)
    means = {mode: {key: float(np.mean([row[mode][key] for row in rows]))
                    for key in ('PSNR', 'SSIM', 'LPIPS')} for mode in rows[0] if mode != 'object'}
    save_json(out / 'summary.json', {'per_object': rows, 'mean': means, 'selected_step': weights['step'],
                                    'validation': history, 'seconds': time.monotonic() - t0})


if __name__ == '__main__':
    main()
