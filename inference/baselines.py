"""Run PointDreamer's published SPR/NKSR settings on one frozen independent split."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path('/media/data2/liyh/AnchorTex/runtime')
sys.path.insert(0, str(ROOT))
from utils.files import save_json
from data.splits import independent_names
from data.uv import load_point_observations
from utils.geometry import normalized


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['spr', 'nksr'], required=True)
    parser.add_argument('--validation-baseline', '--independent-baseline', type=Path, required=True)
    parser.add_argument('--split', choices=('validation', 'test'), default='validation')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--nksr-detail', type=int, choices=[0, 1], default=0,
        help='0 reproduces PointDreamer wrapper defaults; 1 uses the official high-detail recipe')
    args = parser.parse_args()
    if args.method != 'nksr' and args.nksr_detail: parser.error('--nksr-detail applies only to NKSR')
    baseline = args.validation_baseline
    data = RUNTIME/'datasets/gso_independent_v1'
    split = json.loads((data/'split.json').read_text())
    reference = json.loads((baseline/'protocol.json').read_text())
    names = independent_names(split, args.split)
    assert names == reference['objects']
    assert json.loads((baseline/'complete.json').read_text())['objects'] == len(names)
    inputs = {name: data/f'{args.split}_inputs'/f'{name}.ply' for name in names}
    for name, path in inputs.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != reference['input_sha256'][name]:
            raise ValueError('Frozen input changed')
    import pymeshlab
    import open3d as o3d
    torch.set_num_threads(4)
    protocol = {'method': args.method, 'objects': names, 'modes': [args.method],
        'representation': 'vertex_color', 'geometry': 'method-specific reconstruction, bbox-normalized for rendering',
        'baseline': str(baseline.resolve()), 'baseline_protocol_sha256': hashlib.sha256((baseline/'protocol.json').read_bytes()).hexdigest(),
        'input_sha256': reference['input_sha256'], 'pymeshlab_version': version('pymeshlab'),
        'normals': 'MeshLab compute_normal_for_point_clouds defaults; no GT normals',
        'GT_in_inference': False, 'seed': 42,
        'scope': '16 frozen new validation objects; native SPR/NKSR geometry; no final test',
        'source_sha256': hashlib.sha256((ROOT/'baselines'/args.method/'reconstruct.py').read_bytes()).hexdigest()}
    if args.split == 'test':
        protocol.update({'split': 'test', 'scope': 'frozen 64-object final test; native SPR/NKSR geometry; no model selection'})
    if args.method == 'spr':
        from baselines.spr.reconstruct import recon_one_shape_SPR
        protocol['settings'] = {'depth': 12, 'simplification': None, 'threads': 4}
    else:
        import nksr
        torch.hub.set_dir(str(RUNTIME/'models/nksr'))
        reconstructor = nksr.Reconstructor(torch.device('cuda:0'))
        protocol.update({'settings': {'config': 'ks', 'reconstruct': 'defaults', 'mise_iter': 2, 'color_field': 'PCNNField'},
            'nksr_commit': subprocess.check_output(['git', '-C', str(RUNTIME/'upstream/NKSR'), 'rev-parse', 'HEAD'], text=True).strip(),
            'checkpoint_sha256': hashlib.sha256((RUNTIME/'models/nksr/checkpoints/ks.pth').read_bytes()).hexdigest()})
        if args.nksr_detail:
            protocol['settings'].update({'reconstruct': 'official high-detail recipe; remaining parameters default', 'detail_level': 1.0})
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out/'protocol.json'
    if manifest.exists() and json.loads(manifest.read_text()) != protocol: raise ValueError('Protocol mismatch')
    save_json(manifest, protocol)
    for name in names:
        dest = args.out/'30k'/name/args.method
        if (dest/'complete.json').exists(): continue
        print('START', name, args.method, flush=True)
        torch.manual_seed(42); np.random.seed(42)
        xyz, rgb = load_point_observations(baseline/'meshes'/name/'input_pc.ply', inputs[name])
        rgb = rgb.astype(np.float64)/255
        began = time.monotonic()
        if args.method == 'spr':
            vertices, faces, colors = recon_one_shape_SPR(xyz, rgb, depth=12, threads=4)
        else:
            ms = pymeshlab.MeshSet()
            ms.add_mesh(pymeshlab.Mesh(vertex_matrix=xyz, v_color_matrix=np.column_stack((rgb, np.ones(len(rgb))))))
            ms.apply_filter('compute_normal_for_point_clouds')
            normals = ms.current_mesh().vertex_normal_matrix()
            with torch.no_grad():
                coords, normals, point_colors = [torch.tensor(x, dtype=torch.float32, device='cuda') for x in (xyz, normals, rgb)]
                field = reconstructor.reconstruct(coords, normals, detail_level=float(args.nksr_detail))
                field.set_texture_field(nksr.fields.PCNNField(coords, point_colors))
                mesh = field.extract_dual_mesh(mise_iter=2)
                vertices, faces, colors = [x.cpu().numpy() for x in (mesh.v, mesh.f, mesh.c)]
                del field, mesh
        assert len(vertices) > 0 and len(faces) > 0 and colors.shape == vertices.shape
        assert np.isfinite(vertices).all() and np.isfinite(colors).all()
        assert faces.min() >= 0 and faces.max() < len(vertices)
        vertices = normalized(vertices)
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces))
        mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(colors, 0, 1))
        models = dest/'models'; models.mkdir(parents=True, exist_ok=True)
        target = models/'model_normalized.ply'
        assert o3d.io.write_triangle_mesh(str(target), mesh)
        saved = o3d.io.read_triangle_mesh(str(target))
        np.testing.assert_allclose(np.asarray(saved.vertices), vertices, atol=1e-7)
        np.testing.assert_allclose(np.asarray(saved.vertex_colors), np.clip(colors, 0, 1), atol=.5/255+1e-7)
        audit = {'object': name, 'method': args.method, 'vertices': len(vertices), 'faces': len(faces),
            'seconds': time.monotonic()-began, 'GT_in_inference': False,
            'input_sha256': reference['input_sha256'][name], 'mesh_sha256': hashlib.sha256(target.read_bytes()).hexdigest()}
        save_json(dest/'complete.json', audit)
        print('COMPLETE', json.dumps(audit), flush=True)
    save_json(args.out/'complete.json', {'objects': len(names), 'method': args.method})


if __name__ == '__main__': main()
