"""Build original PointDreamer for a frozen GSO partition; reuse completed objects."""
import argparse
import json
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.files import save_json
from data.splits import independent_names, training_expansion_names
from utils.files import sha256

DATA = Path('/media/data2/liyh/AnchorTex/runtime/datasets/gso_independent_v1')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--split', choices=('validation', 'test', 'training'), default='validation')
    parser.add_argument('--data', type=Path, default=DATA)
    args = parser.parse_args()
    data = args.data
    names = training_expansion_names(data) if args.split == 'training' else independent_names(json.loads((data/'split.json').read_text()), args.split)
    records = {r['object']: r for r in json.loads((data/f'{args.split}_inputs/manifest.json').read_text())}
    hashes = {}
    for name in names:
        path = data/f'{args.split}_inputs'/f'{name}.ply'
        hashes[name] = sha256(path)
        assert hashes[name] == records[name]['input_ply_sha256'], name
        assert not path.with_name(path.stem+'_untextured_mesh.obj').exists()
    cfg = yaml.safe_load((ROOT/'configs/default.yaml').read_text())
    cfg['output_path'] = str(args.out/'meshes')
    protocol = {'method': 'original PointDreamer POCO + DDNM + NBF + optimization',
        'objects': names, 'seed_per_object': 42, 'input_sha256': hashes, 'config': cfg,
        'weights': {name: sha256(ROOT/path) for name, path in {
            'poco': 'models/POCO/checkpoint.pth', 'ddnm': 'models/DDNM/256x256_diffusion_uncond.pt'}.items()},
        'scope': 'frozen new 16-object validation; 64 test archives remain unopened', 'GT_in_inference': False}
    if args.split == 'test':
        protocol.update({'split': 'test', 'scope': 'frozen 64-object final test; no training or model selection'})
    if args.split == 'training':
        protocol.update({'split': 'training', 'scope': '128 extra training objects; excludes all original development and independent splits',
            'data_protocol_sha256': sha256(data/'protocol.json')})
    manifest = args.out/'protocol.json'
    if manifest.exists() and json.loads(manifest.read_text()) != protocol:
        raise ValueError('Validation baseline protocol changed')
    (args.out/'meshes').mkdir(parents=True, exist_ok=True)
    save_json(manifest, protocol)
    config_path = args.out/'config.yaml'
    config_path.write_text(yaml.safe_dump(cfg))
    from baselines.pointdreamer import demo
    cfg, inpainter, network, cameras, logger = demo.prepare(str(config_path))
    demo.logger = logger
    for name in names:
        folder = args.out/'meshes'/name
        if (folder/'complete.json').exists():
            assert json.loads((folder/'complete.json').read_text())['input_sha256'] == hashes[name]
            continue
        folder.mkdir(exist_ok=True)
        for old in (folder/'others').glob('*_inpainted.png'): old.unlink()
        random.seed(42);np.random.seed(42);torch.manual_seed(42)
        began = time.monotonic()
        demo.recon_one_textured_mesh(cfg, inpainter, network, cameras,
            str(data/f'{args.split}_inputs'/f'{name}.ply'), name)
        for expected in ['input_pc.ply', 'models/model_normalized.obj', 'models/model_normalized.png', 'geo/xatlas_1024.pth']:
            assert (folder/expected).is_file(), expected
        save_json(folder/'complete.json', {'object': name, 'input_sha256': hashes[name],
            'seconds': time.monotonic()-began, 'GT_in_inference': False})
        print('COMPLETE', name, flush=True)
    save_json(args.out/'complete.json', {'objects': len(names), 'scope': protocol['scope']})


if __name__ == '__main__':
    main()
