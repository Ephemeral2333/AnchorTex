"""Combine completed PD textures and high-detail NKSR geometry without reading GT."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path('/media/data2/liyh/AnchorTex/runtime')
sys.path.insert(0, str(ROOT))
from utils.files import save_json
from data.splits import independent_names
from evaluation.surface_metrics import load_surface, surface_colors
from utils.geometry import closest, normalized, refine_vertices
from utils.files import file_fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--split', choices=('validation', 'test'), default='validation')
    parser.add_argument('--independent-baseline', '--validation-baseline', type=Path,
        help='Completed PointDreamer baseline for the selected frozen independent split')
    parser.add_argument('--geometry-run', type=Path,
        help='Completed high-detail NKSR run for the selected frozen independent split')
    parser.add_argument('--textures', type=Path, default=RUNTIME/'runs/archive/independent_validation_uv_residual_v1',
        help='Completed UV restoration run for the selected frozen independent split')
    parser.add_argument('--refine-source', action='store_true',
        help='Keep source topology/UV/texture and apply bounded NKSR-guided vertex displacements')
    args = parser.parse_args()
    if args.split == 'test' and (args.independent_baseline is None or args.geometry_run is None):
        parser.error('--split test requires --independent-baseline and --geometry-run')
    import open3d as o3d
    runs = RUNTIME/'runs'
    baseline = args.independent_baseline or runs/'independent_validation_baseline_v1'
    geometry = args.geometry_run or runs/'independent_validation_nksr_detail1_v1'
    textures = args.textures
    split = json.loads((RUNTIME/'datasets/gso_independent_v1/split.json').read_text())
    names = independent_names(split, args.split)
    baseline_hash = hashlib.sha256((baseline/'protocol.json').read_bytes()).hexdigest()
    for run in (baseline, geometry, textures):
        source_protocol = json.loads((run/'protocol.json').read_text())
        assert source_protocol['objects'] == names
        if args.split == 'test' and run != baseline:
            assert source_protocol['baseline_protocol_sha256'] == baseline_hash
    if args.split == 'test':
        for run in (baseline, geometry):
            assert json.loads((run/'complete.json').read_text())['objects'] == len(names)
        for name in names:
            complete = json.loads((textures/'30k'/name/'uv_projected/complete.json').read_text())
            assert complete['object'] == name and complete['mode'] == 'uv_projected'
            assert complete['GT_in_inference'] is False
    modes = ['uv_refined'] if args.refine_source else ['pd_transferred', 'uv_transferred']
    protocol = {'method': 'high-detail NKSR geometry with completed PD texture transferred at closest PD surface locations',
        'objects': names, 'modes': modes, 'representation': 'vertex_color',
        'geometry': 'unchanged high-detail NKSR mesh; same bbox-normalized rendering frame',
        'baseline': str(baseline), 'baseline_protocol_sha256': baseline_hash,
        'sources': {str(run): hashlib.sha256((run/'protocol.json').read_bytes()).hexdigest() for run in (geometry, textures)},
        'mapping': 'nearest triangle in shared bbox-normalized frame; barycentric UV; bilinear source RGB; no GT or distance-based selection',
        'scope': 'sixteen validation objects; new combination selected from validation diagnostics; not final test', 'GT_in_inference': False}
    if args.split == 'test':
        protocol.update({'split': 'test', 'scope': 'frozen 64-object final test; no training or model selection'})
    if args.refine_source:
        protocol.update({'method': 'bounded NKSR-guided refinement of textured POCO vertices',
            'representation': 'texture', 'geometry': 'source topology/UV preserved; only vertices move in shared bbox-normalized frame',
            'mapping': 'nearest NKSR surface; exp(-(distance/.01)^2) displacement weight; three half-raw/half-neighbor smoothing steps; step .5 with orientation/area backtracking',
            'texture': 'source UV image copied byte-identically; no color fitting after geometry moves',
            'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'geometry_code_sha256': hashlib.sha256((ROOT/'utils/geometry.py').read_bytes()).hexdigest()})
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out/'protocol.json'
    if manifest.exists() and json.loads(manifest.read_text()) != protocol: raise ValueError('Protocol mismatch')
    save_json(manifest, protocol)
    for name in names:
        target = geometry/'30k'/name/'nksr/models/model_normalized.ply'
        assert (target.parent.parent/'complete.json').is_file()
        source_paths = {'pd_transferred': baseline/'meshes'/name/'models/model_normalized.obj',
                        'uv_transferred': textures/'30k'/name/'uv_projected/models/model_normalized.obj'}
        points = load_surface(target)
        if args.refine_source:
            path = source_paths['uv_transferred']
            assert (path.parent.parent/'complete.json').is_file()
            source = load_surface(path)
            fingerprint = file_fingerprint([target, Path(__file__), ROOT/'evaluation/surface_metrics.py',
                ROOT/'utils/geometry.py', ROOT/'utils/files.py', textures/'protocol.json']+
                [p for p in path.parent.rglob('*') if p.is_file()])
            folder = args.out/'30k'/name/'uv_refined'
            complete = folder/'complete.json'
            if complete.exists():
                assert json.loads(complete.read_text())['source_fingerprint'] == fingerprint
                continue
            refined, audit = refine_vertices(source['vertices'], source['faces'], points['vertices'], points['faces'])
            lines = path.read_text().splitlines(keepends=True)
            indices = [i for i, line in enumerate(lines) if line.startswith('v ')]
            if any(line.startswith('vn ') for line in lines): raise ValueError('Explicit source normals need updating')
            raw = np.array([[float(x) for x in lines[i].split()[1:]] for i in indices])
            np.testing.assert_allclose(normalized(raw), source['vertices'], atol=2e-7, rtol=0)
            moved = refined*np.ptp(raw, axis=0).max()+(raw.min(0)+raw.max(0))/2
            for i, v in zip(indices, moved): lines[i] = 'v '+' '.join(f'{x:.10f}' for x in v)+'\n'
            models = folder/'models'; models.mkdir(parents=True, exist_ok=True)
            (models/path.name).write_text(''.join(lines))
            for suffix in ('.mtl', '.png'): shutil.copy2(path.with_suffix(suffix), models)
            saved = (models/path.name).read_text().splitlines(keepends=True)
            assert [l for l in saved if not l.startswith('v ')] == [l for l in path.read_text().splitlines(keepends=True) if not l.startswith('v ')]
            np.testing.assert_allclose(np.array([[float(x) for x in saved[i].split()[1:]] for i in indices]), moved, atol=1e-10, rtol=0)
            assert (models/path.with_suffix('.png').name).read_bytes() == path.with_suffix('.png').read_bytes()
            save_json(complete, {'object': name, 'mode': 'uv_refined', 'source_fingerprint': fingerprint,
                'geometry_unchanged': False, 'topology_UV_texture_unchanged': True, 'GT_in_inference': False, **audit})
            print('COMPLETE', name, 'uv_refined', audit['step'], audit['displacement_quantiles'], flush=True)
            continue
        source = load_surface(source_paths['pd_transferred'])
        face, bary = closest(source['vertices'], source['faces'], points['vertices'])
        distance = np.linalg.norm((source['vertices'][source['faces'][face]]*bary[..., None]).sum(1)-points['vertices'], axis=1)
        for mode, path in source_paths.items():
            folder = args.out/'30k'/name/mode
            sources = [target, Path(__file__), ROOT/'evaluation/surface_metrics.py', ROOT/'evaluation/metrics.py',
                       ROOT/'utils/geometry.py', ROOT/'utils/files.py']+[p for p in path.parent.rglob('*') if p.is_file()]
            fingerprint = file_fingerprint(sources)
            complete = folder/'complete.json'
            if complete.exists():
                assert json.loads(complete.read_text())['source_fingerprint'] == fingerprint
                continue
            assert (path.parent.parent/'complete.json').is_file()
            texture = load_surface(path)
            np.testing.assert_array_equal(texture['faces'], source['faces'])
            np.testing.assert_allclose(texture['vertices'], source['vertices'], atol=0, rtol=0)
            colors = surface_colors(texture, face, bary)/255
            assert colors.shape == points['vertices'].shape and np.isfinite(colors).all()
            mesh = o3d.io.read_triangle_mesh(str(target))
            mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
            models = folder/'models'; models.mkdir(parents=True, exist_ok=True)
            output = models/'model_normalized.ply'
            assert o3d.io.write_triangle_mesh(str(output), mesh)
            saved = o3d.io.read_triangle_mesh(str(output))
            np.testing.assert_array_equal(np.asarray(saved.vertices), np.asarray(mesh.vertices))
            np.testing.assert_array_equal(np.asarray(saved.triangles), np.asarray(mesh.triangles))
            np.testing.assert_allclose(np.asarray(saved.vertex_colors), colors, atol=.5/255+1e-7)
            audit = {'object': name, 'mode': mode, 'source_fingerprint': fingerprint,
                'geometry_unchanged': True, 'GT_in_inference': False,
                'mapping_distance_quantiles': np.quantile(distance, [0, .5, .9, .99, 1]).tolist(),
                'vertices_farther_than_001_fraction': float(np.mean(distance > .01))}
            save_json(complete, audit)
            print('COMPLETE', name, mode, audit['vertices_farther_than_001_fraction'], flush=True)
    save_json(args.out/'complete.json', {'objects': len(names), 'modes': modes})


if __name__ == '__main__': main()
