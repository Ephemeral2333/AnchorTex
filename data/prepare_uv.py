"""Prepare native UV inputs and separate GT-assisted targets on the frozen development split."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np
from PIL import Image
import torch
ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path('/media/data2/liyh/AnchorTex/runtime')
sys.path.insert(0, str(ROOT))
from utils.files import save_json
from data.splits import training_expansion_names, validate_uv_training_split
from data.uv import load_uv_input, input_hashes
from utils.geometry import normalized
from data.targets import texel_positions, generated_oracle_target, point_cloud_frame
GSO=ROOT/'datasets/google_scanned_objects/meshes/google_scanned_objects'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--extra-data', type=Path, help='Frozen 128-object training expansion; original 51 pairs are reused')
    parser.add_argument('--extra-baseline', type=Path, help='PointDreamer inputs for the expansion; completed objects are prepared incrementally')
    parser.add_argument('--target-frame', choices=('render', 'input'), default='render',
        help='Separate mesh bboxes (legacy) or the original input-point coordinate frame for GT supervision')
    args = parser.parse_args()
    if (args.extra_data is None) != (args.extra_baseline is None):
        parser.error('--extra-data and --extra-baseline must be supplied together')
    split = json.loads((RUNTIME/'datasets/derived/training_pairs_256/split.json').read_text())
    original = {key: split[key] for key in ('train', 'validation', 'probe')}
    heldout = json.loads((RUNTIME/'datasets/gso_independent_v1/split.json').read_text())
    extra = []
    if args.extra_data is not None:
        extra = training_expansion_names(args.extra_data)
        reference = json.loads((args.extra_baseline/'protocol.json').read_text())
        assert reference['objects'] == extra and reference['split'] == 'training'
        assert reference['data_protocol_sha256'] == hashlib.sha256((args.extra_data/'protocol.json').read_bytes()).hexdigest()
        records = {row['object']: row for row in json.loads((args.extra_data/'training_inputs/manifest.json').read_text())}
        assert set(records) == set(extra)
        split = {**split, 'train': split['train']+extra}
    validate_uv_training_split(split, original, heldout, extra)
    names = split['train']+split['validation']
    assert len(names) == len(set(names)) == 51+len(extra)
    assert not set(names) & (set(split['probe']) | set(heldout['validation']) | set(heldout['test']))
    protocol = {'train': split['train'], 'validation': split['validation'], 'probe': split['probe'],
        'resolution': 1024, 'inputs': 'original PD RGB + point-color bilinear splat RGB + known mask + UV foreground',
        'target': 'existing GT-nearest-surface oracle atlas; training/selection only',
        'validity': 'UV foreground and normalized POCO-to-GT distance <= 0.01',
        'edge_validity': 'foreground neighbors with normalized surface distance <= 0.01',
        'input_code_sha256': hashlib.sha256((ROOT/'data/uv.py').read_bytes()).hexdigest(),
        'scope': '45 training and six development-selection objects; probes and independent splits excluded'}
    reused = RUNTIME/'datasets/derived/uv_restoration_pairs_v1'
    if extra:
        previous = json.loads((reused/'protocol.json').read_text())
        validate_uv_training_split(previous, original, heldout)
        assert json.loads((reused/'complete.json').read_text())['objects'] == 51
        protocol.update({'scope': '173 training and unchanged six development-selection objects; probes and independent splits excluded',
            'extra_training': {'data': str(args.extra_data.resolve()), 'baseline': str(args.extra_baseline.resolve()),
                'data_protocol_sha256': reference['data_protocol_sha256'],
                'baseline_protocol_sha256': hashlib.sha256((args.extra_baseline/'protocol.json').read_bytes()).hexdigest()},
            'target_code_sha256': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (Path(__file__), ROOT/'data/targets.py', ROOT/'utils/geometry.py')},
            'reused_pair_sha256': {name: hashlib.sha256((reused/name/'pair.pt').read_bytes()).hexdigest()
                for name in original['train']+original['validation']},
            'target': 'same quantized GT-nearest-surface oracle; original pairs reused, extra training targets generated from predicted geometry'})
    if args.target_frame == 'input':
        protocol.pop('reused_pair_sha256', None)
        protocol.update({'target_frame': 'input',
            'target': 'GT-nearest-surface color in original scan coordinates, using the input-point bbox to invert predicted-geometry normalization',
            'validity': 'UV foreground and predicted-to-GT surface distance <= 0.01 in the input-point bbox frame',
            'target_code_sha256': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (Path(__file__), ROOT/'data/targets.py', ROOT/'utils/geometry.py')}})
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out/'protocol.json'
    if manifest.exists() and json.loads(manifest.read_text()) != protocol: raise ValueError('Protocol mismatch')
    save_json(manifest, protocol)
    import nvdiffrast.torch as dr
    import open3d as o3d
    import kaolin as kal
    context = dr.RasterizeCudaContext(device='cuda')
    torch.set_num_threads(4)
    pending = []
    for name in names:
        folder = args.out/name
        if extra and name not in extra and args.target_frame == 'render':
            folder.mkdir(exist_ok=True)
            if not (folder/'pair.pt').exists():
                shutil.copy2(reused/name/'pair.pt', folder/'pair.tmp'); (folder/'pair.tmp').replace(folder/'pair.pt')
            assert hashlib.sha256((folder/'pair.pt').read_bytes()).hexdigest() == protocol['reused_pair_sha256'][name]
            save_json(folder/'complete.json', {**json.loads((reused/name/'complete.json').read_text()),
                'reused_from': str((reused/name).resolve()), 'reused_pair_sha256': protocol['reused_pair_sha256'][name]})
            continue
        raw_points = None
        if name in extra:
            source = args.extra_baseline/'meshes'/name
            if not (source/'complete.json').exists():
                pending.append(name); continue
            raw_points = args.extra_data/'training_inputs'/f'{name}.ply'
            observed_hash = hashlib.sha256(raw_points.read_bytes()).hexdigest()
            assert observed_hash == reference['input_sha256'][name] == records[name]['input_ply_sha256']
            assert json.loads((source/'complete.json').read_text())['input_sha256'] == observed_hash
            gt_path = args.extra_data/'training_meshes'/name/'meshes/model.obj'
            assert hashlib.sha256((gt_path.parent/'texture.png').read_bytes()).hexdigest() == records[name]['texture_sha256']
            target_sources = [raw_points]+[p for p in gt_path.parent.iterdir() if p.is_file()]
        else:
            source = ROOT/'output/baseline/meshes'/name
            oracle = RUNTIME/'runs/error_decomposition_v1'/name/'oracle_mesh'
            gt_path = GSO/name/'meshes/model.obj'
            if args.target_frame == 'input':
                raw_points = ROOT/'datasets/google_scanned_objects/pc_ply'/f'{name}.ply'
                target_sources = [raw_points]+[p for p in gt_path.parent.iterdir() if p.is_file()]
            else:
                assert (source/'models/model_normalized.obj').read_bytes() == (oracle/'model_normalized.obj').read_bytes()
                target_sources = [oracle/'model_normalized.png', gt_path]
        hashes = input_hashes(source/'models', source/'input_pc.ply')
        for path in target_sources: hashes[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
        folder.mkdir(exist_ok=True)
        if (folder/'complete.json').exists():
            assert json.loads((folder/'complete.json').read_text())['source_sha256'] == hashes
            assert (folder/'pair.pt').is_file()
            continue
        data = load_uv_input(source/'models', source/'input_pc.ply', context, raw_points)
        foreground = data['input'][7:8].bool(); positions = data['positions']
        gt = kal.io.obj.import_mesh(str(gt_path), with_materials=False)
        gt_vertices = normalized(gt.vertices.numpy())
        if args.target_frame == 'input':
            center, scale = point_cloud_frame(raw_points)
            predicted = kal.io.obj.import_mesh(str(source/'models/model_normalized.obj'), with_materials=False)
            low, high = predicted.vertices.min(0).values.cuda(), predicted.vertices.max(0).values.cuda()
            positions = positions*(high-low).max()+(high+low)/2
            gt_vertices = (gt.vertices.numpy()-center)/scale
        scene = o3d.t.geometry.RaycastingScene(nthreads=4)
        scene.add_triangles(o3d.core.Tensor(gt_vertices.astype(np.float32)),
                            o3d.core.Tensor(gt.faces.numpy().astype(np.uint32)))
        queries = positions[foreground[0]].cpu().numpy()
        distance = scene.compute_distance(o3d.core.Tensor(queries), nthreads=4).numpy()
        valid = foreground.clone(); valid[0, foreground[0]] = torch.tensor(distance <= .01, device='cuda')
        assert valid.sum() > 10000 and torch.isfinite(data['input']).all()
        horizontal = ((positions[:, 1:]-positions[:, :-1]).norm(dim=-1) <= .01)[None] & foreground[:, :, 1:] & foreground[:, :, :-1]
        vertical = ((positions[1:]-positions[:-1]).norm(dim=-1) <= .01)[None] & foreground[:, 1:] & foreground[:, :-1]
        if name in extra or args.target_frame == 'input':
            target = generated_oracle_target(source/'models', gt_path, raw_points if args.target_frame == 'input' else None)
        else:
            target = torch.tensor(np.array(Image.open(oracle/'model_normalized.png').convert('RGB'))[::-1].copy()).permute(2, 0, 1).float()/255
        pair = {'input': data['input'].cpu(), 'target': target, 'valid': valid.cpu(),
                'horizontal': horizontal.cpu(), 'vertical': vertical.cpu()}
        torch.save(pair, folder/'pair.tmp'); (folder/'pair.tmp').replace(folder/'pair.pt')
        audit = {**data['audit'], 'source_sha256': hashes, 'GT_used_for_target_and_validity_only': True,
                 'valid_texels': int(valid.sum()), 'surface_distance_quantiles': np.quantile(distance, [0, .5, .9, .99, 1]).tolist()}
        audit['oracle_observed_mae_255'] = float((data['operator'].sample(target.cuda())-data['colors']).abs().mean()*255)
        save_json(folder/'complete.json', audit)
        print('COMPLETE', name, 'valid', audit['valid_texels'], 'foreground', audit['foreground_texels'], flush=True)
    if pending:
        (args.out/'complete.json').unlink(missing_ok=True)
        save_json(args.out/'progress.json', {'ready': len(names)-len(pending), 'total': len(names), 'pending_upstream_objects': pending})
        print('WAITING for upstream objects', len(pending), flush=True)
    else:
        save_json(args.out/'complete.json', {'objects': len(names), 'train': len(split['train']), 'validation': len(split['validation'])})
        (args.out/'progress.json').unlink(missing_ok=True)


if __name__ == '__main__': main()
