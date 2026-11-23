"""Compare new meshes with existing PointDreamer scores on the original render protocol."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.files import save_json, file_fingerprint
from data.splits import independent_names
from evaluation.metrics import views, score, render, paired_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--modes', nargs='+', required=True)
    parser.add_argument('--validation-baseline', '--independent-baseline', type=Path,
        help='Build/reuse reference scores for the selected frozen independent split')
    parser.add_argument('--split', choices=('validation', 'test'), default='validation')
    args = parser.parse_args()
    if args.split == 'test' and args.validation_baseline is None:
        parser.error('--split test requires --independent-baseline')
    protocol = json.loads((args.run/'protocol.json').read_text())
    representation = protocol.get('representation', 'texture')
    if representation not in ('texture', 'vertex_color'): raise ValueError('Unsupported mesh representation')
    names = protocol['objects']
    baseline = args.validation_baseline or ROOT/'output/baseline'
    csv_path = baseline/'per_object.csv'
    assert names and len(set(names)) == len(names)
    import lpips
    import nvdiffrast.torch as dr
    from utils.camera_utils import create_cameras
    cameras, *_ = create_cameras(num_views=20, distance=1.6, res=1024, device='cuda', distribution='self_defined')
    context = dr.RasterizeCudaContext(device='cuda')
    metric = lpips.LPIPS(net='vgg', verbose=False).cuda().eval()
    from utils.metric_utils.fid import init_inception, forward_inception_batch, calculate_stats, calculate_frechet_distance
    inception = init_inception().cuda().eval()
    gt_features, reference_features = [], []
    candidate_features = {mode: [] for mode in args.modes}
    if args.validation_baseline is not None:
        data = Path('/media/data2/liyh/AnchorTex/runtime/datasets/gso_independent_v1')
        split = json.loads((data/'split.json').read_text())
        assert names == independent_names(split, args.split)
        assert Path(protocol['baseline']).resolve() == baseline.resolve()
        assert hashlib.sha256((baseline/'protocol.json').read_bytes()).hexdigest() == protocol['baseline_protocol_sha256']
        assert json.loads((baseline/'complete.json').read_text())['objects'] == len(names)
        if not csv_path.exists():
            references = []
            for name in names:
                gt_folder = baseline/'rendered/gt'/name
                pred_folder = baseline/'rendered/pred'/name
                render(data/f'{args.split}_meshes'/name/'meshes/model.obj', gt_folder, cameras, context)
                render(baseline/'meshes'/name/'models/model_normalized.obj', pred_folder, cameras, context)
                gt, _ = views(gt_folder); pred, _ = views(pred_folder)
                row = {'object': name, 'views': 20, **score(gt, pred, metric)}
                references.append(row)
                print('REFERENCE', json.dumps(row), flush=True)
            temporary = csv_path.with_suffix('.tmp')
            with temporary.open('w', newline='') as target:
                writer = csv.DictWriter(target, fieldnames=['object', 'views', 'PSNR', 'SSIM', 'LPIPS'])
                writer.writeheader(); writer.writerows(references)
            temporary.replace(csv_path)
    with csv_path.open() as source:
        reference = {r['object']: r for r in csv.DictReader(source)}
    assert set(names) <= reference.keys()
    evaluation_sources = [Path(__file__), ROOT/'evaluation/metrics.py', ROOT/'utils/files.py', ROOT/'data/splits.py',
                          ROOT/'utils/camera_utils.py', csv_path, args.run/'protocol.json']
    evaluation_sources += list((ROOT/'utils/metric_utils').rglob('*.py'))
    rows = []
    for index, name in enumerate(names):
        gt = images = reference_embedding = gt_embedding = None
        source_images = [baseline/'rendered'/kind/name/f'albedo_{i:03d}.png'
                         for kind in ('gt', 'pred') for i in range(1, 21)]
        old = {k: float(reference[name][k]) for k in ('PSNR', 'SSIM', 'LPIPS')}
        for mode in args.modes:
            folder = args.run/'30k'/name/mode
            if not (folder/'complete.json').exists():
                raise FileNotFoundError(folder/'complete.json')
            fingerprint = file_fingerprint(evaluation_sources + source_images +
                [p for p in (folder/'models').rglob('*') if p.is_file()])
            cache_path = folder/'baseline_comparison_cache.npz'
            if cache_path.exists():
                with np.load(cache_path, allow_pickle=False) as cache:
                    if str(cache['fingerprint']) == fingerprint:
                        row = json.loads(str(cache['row']))
                        assert row['baseline'] == old and row['object'] == name and row['mode'] == mode
                        gt_embedding = cache['gt_features']; reference_embedding = cache['reference_features']
                        candidate_features[mode].append(cache['candidate_features'])
                        rows.append(row)
                        print('CACHED', name, mode, flush=True)
                        continue
            if gt is None:
                gt, _ = views(baseline/'rendered/gt'/name)
                images, _ = views(baseline/'rendered/pred'/name)
                with torch.no_grad():
                    gt_embedding = forward_inception_batch(inception, torch.tensor(gt).float().cuda())
                    reference_embedding = forward_inception_batch(inception, torch.tensor(images).float().cuda())
                if index == 0:
                    checked = score(gt, images, metric)
                    for key in old:
                        assert abs(checked[key]-old[key]) < 5e-4, (key, checked[key], old[key])
                    print('PASS existing baseline score reproduced', name, flush=True)
            rendered = folder/'rendered_baseline_protocol'
            if representation == 'vertex_color':
                from utils.camera_utils import render_per_vertex_color_mesh
                with torch.no_grad():
                    render_per_vertex_color_mesh(str(folder/'models/model_normalized.ply'), cameras, 'cuda', str(rendered), context)
            else:
                render(folder/'models/model_normalized.obj', rendered, cameras, context)
            prediction, _ = views(rendered)
            current = score(gt, prediction, metric)
            with torch.no_grad():
                candidate_features[mode].append(forward_inception_batch(inception, torch.tensor(prediction).float().cuda()))
            row = {'object': name, 'mode': mode, 'baseline': old, 'candidate': current,
                'delta_candidate_minus_baseline': {key: current[key]-old[key] for key in old}}
            rows.append(row)
            temporary = cache_path.with_suffix('.tmp')
            with temporary.open('wb') as target:
                np.savez_compressed(target, fingerprint=fingerprint, row=json.dumps(row),
                    gt_features=gt_embedding, reference_features=reference_embedding,
                    candidate_features=candidate_features[mode][-1])
            temporary.replace(cache_path)
            print(json.dumps(row), flush=True)
        gt_features.append(gt_embedding); reference_features.append(reference_embedding)
    summaries = []
    expected = (20*len(names), 2048)
    gt_features = np.concatenate(gt_features)
    reference_features = np.concatenate(reference_features)
    assert gt_features.shape == reference_features.shape == expected
    gt_stats = calculate_stats(gt_features)
    reference_fid = float(calculate_frechet_distance(*gt_stats, *calculate_stats(reference_features)))
    for mode in args.modes:
        chosen = [r for r in rows if r['mode'] == mode]
        assert len(chosen) == len(names)
        features = np.concatenate(candidate_features[mode])
        assert features.shape == expected and np.isfinite(features).all()
        summaries.append({'mode': mode, **paired_summary(chosen),
            'pooled_FID': {'baseline': reference_fid,
                'candidate': float(calculate_frechet_distance(*gt_stats, *calculate_stats(features))),
                'images_per_distribution': expected[0]}})
    save_json(args.run/'baseline_comparison.json', {'per_object': rows, 'summary': summaries,
        'baseline_csv_sha256': hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        'uncertainty': '10,000 paired bootstrap resamples of whole objects, seed 417; not independent view resampling or seed variability',
        'protocol': 'Original baseline: 20 views rendered at 1024, resized to 512, green background; '+protocol.get('geometry', 'unchanged geometry'),
        'scope': protocol['scope'], 'surface_metrics': 'Not evaluated in this image-only comparison'})
    print('COMPLETE', json.dumps(summaries), flush=True)


if __name__ == '__main__':
    main()
