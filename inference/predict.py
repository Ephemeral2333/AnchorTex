"""Refine existing PD atlases without accessing any GT mesh, texture or image."""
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
from data.splits import independent_names
from models.restormer import UVResidualRestormer
from data.uv import load_uv_input, input_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--validation-baseline', '--independent-baseline', type=Path, help='Completed baseline for the selected frozen independent split')
    parser.add_argument('--split', choices=('validation', 'test'), default='validation')
    args = parser.parse_args()
    if args.split == 'test' and args.validation_baseline is None:
        parser.error('--split test requires --independent-baseline')
    training = json.loads((args.training/'protocol.json').read_text())
    complete = json.loads((args.training/'complete.json').read_text())
    assert complete['steps'] == training['steps']
    names = training['validation']+training['probe']
    assert len(names) == len(set(names)) == 9 and not set(names) & set(training['train'])
    baseline = ROOT/'output/baseline'
    raw_inputs = {}
    if args.validation_baseline is not None:
        baseline = args.validation_baseline
        frozen = json.loads((RUNTIME/'datasets/gso_independent_v1/split.json').read_text())
        names = independent_names(frozen, args.split)
        reference = json.loads((baseline/'protocol.json').read_text())
        assert reference['objects'] == names and json.loads((baseline/'complete.json').read_text())['objects'] == len(names)
        assert not set(names) & set(training['train'])
        for name in names:
            path = RUNTIME/'datasets/gso_independent_v1'/f'{args.split}_inputs'/f'{name}.ply'
            if hashlib.sha256(path.read_bytes()).hexdigest() != reference['input_sha256'][name]:
                raise ValueError('Frozen validation observations changed')
            raw_inputs[name] = path
    checkpoint = args.training/'best.pt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert state['step'] == complete['selected_step']
    protocol = {'method': 'native-1024 UV residual restoration of PointDreamer + optional final 3D projection',
        'objects': names, 'modes': ['uv_restored', 'uv_projected'], 'resolution': 1024,
        'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(), 'selected_step': state['step'],
        'training_protocol_sha256': hashlib.sha256((args.training/'protocol.json').read_bytes()).hexdigest(),
        'sources': {name: input_hashes(baseline/'meshes'/name/'models', baseline/'meshes'/name/'input_pc.ply') for name in names},
        'GT_in_inference': False, 'scope': 'nine non-training development objects; six used for checkpoint selection'}
    if raw_inputs:
        protocol.update({'baseline': str(baseline.resolve()),
            'baseline_protocol_sha256': hashlib.sha256((baseline/'protocol.json').read_bytes()).hexdigest(),
            'input_sha256': reference['input_sha256'],
            'scope': '16 pre-frozen new validation objects; no training or checkpoint selection on these identities; not final test'})
        if args.split == 'test':
            protocol.update({'split': 'test', 'scope': 'frozen 64-object final test; no training or model selection'})
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out/'protocol.json'
    if manifest.exists() and json.loads(manifest.read_text()) != protocol: raise ValueError('Protocol mismatch')
    save_json(manifest, protocol)
    import nvdiffrast.torch as dr
    context = dr.RasterizeCudaContext(device='cuda')
    torch.set_num_threads(4)
    model = UVResidualRestormer(pretrained=False).cuda().eval().requires_grad_(False)
    model.load_state_dict(state['model'], strict=True); del state
    for name in names:
        source = baseline/'meshes'/name
        dest = args.out/'30k'/name; dest.mkdir(parents=True, exist_ok=True)
        if all((dest/mode/'complete.json').exists() for mode in protocol['modes']): continue
        data = load_uv_input(source/'models', source/'input_pc.ply', context, raw_inputs.get(name))
        save_json(dest/'input_audit.json', data['audit'])
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            prediction = model(data['input'][None])[0].float().clamp(0, 1)
        for mode in protocol['modes']:
            folder = dest/mode
            if (folder/'complete.json').exists(): continue
            texture, audit = prediction, {}
            if mode == 'uv_projected':
                texture, audit = data['operator'].project(prediction*2-1, data['colors']*2-1, data['confidence'])
                texture = (texture*.5+.5).clamp(0, 1)
            array = (texture.permute(1, 2, 0).flip(0).cpu().numpy()*255).round().astype(np.uint8)
            (folder/'models').mkdir(parents=True, exist_ok=True)
            for suffix in ('.obj', '.mtl'): shutil.copy2(source/'models'/f'model_normalized{suffix}', folder/'models')
            Image.fromarray(array).save(folder/'models/model_normalized.png')
            saved = torch.tensor(array[::-1].copy(), device='cuda').float().permute(2, 0, 1)/255
            audit['saved_observed_mae_255'] = float((data['operator'].sample(saved)-data['colors']).abs().mean()*255)
            save_json(folder/'projection.json', audit)
            save_json(folder/'complete.json', {'object': name, 'mode': mode, 'geometry_unchanged': True, 'GT_in_inference': False})
            print('COMPLETE', name, mode, audit['saved_observed_mae_255'], flush=True)


if __name__ == '__main__': main()
