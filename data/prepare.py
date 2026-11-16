"""Prepare a frozen GSO partition; default validation, explicit test or training expansion."""
import hashlib
import argparse
import json
from pathlib import Path
import shutil
import stat
import sys
import zipfile
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.files import sha256
from data.splits import independent_names, training_expansion_names


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('/media/data2/liyh/AnchorTex/runtime/datasets/gso_independent_v1'))
    parser.add_argument('--split', choices=('validation', 'test', 'training'), default='validation')
    args=parser.parse_args()
    import kaolin as kal
    from data.sample_colored_pc_from_mesh import sample_pc
    from utils.other_utils import save_colored_pc_ply,read_ply_xyzrgb
    data=args.data
    split=None if args.split=='training' else json.loads((data/'split.json').read_text())
    names=training_expansion_names(data) if split is None else independent_names(split,args.split)
    downloaded=json.loads((data/'downloads.json').read_text())
    if split is None and downloaded['protocol_sha256']!=sha256(data/'protocol.json'):
        raise ValueError('Training download protocol mismatch')
    downloads={r['object']:r for r in downloaded['objects']}
    (data/f'{args.split}_inputs').mkdir(exist_ok=True)
    records=[]
    for name in names:
        archive=data/'archives'/f'{name}.zip'
        if sha256(archive)!=downloads[name]['sha256']:raise ValueError(f'Archive changed: {name}')
        dest=data/f'{args.split}_meshes'/name;dest.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(archive) as source:
            for entry in source.infolist():
                path=dest/entry.filename
                if not path.resolve().is_relative_to(dest.resolve()) or stat.S_ISLNK(entry.external_attr>>16):
                    raise ValueError('Unsafe archive member')
                if entry.is_dir():path.mkdir(parents=True,exist_ok=True)
                else:
                    path.parent.mkdir(parents=True,exist_ok=True)
                    with source.open(entry) as src,path.open('wb') as dst:shutil.copyfileobj(src,dst)
        # Fuel stores textures separately, but its MTL uses a mesh-relative filename.
        texture=dest/'materials/textures/texture.png'
        shutil.copy2(texture,dest/'meshes/texture.png')
        assert sha256(texture)==sha256(dest/'meshes/texture.png')
        mesh=kal.io.obj.import_mesh(str(dest/'meshes/model.obj'),with_materials=True)
        item=kal.io.dataset.KaolinDatasetItem(mesh,{'name':f'google_scanned_objects/{name}'})
        seed=int.from_bytes(hashlib.sha256((f'anchortex-{args.split}-points:'+name).encode()).digest()[:4],'little')
        torch.manual_seed(seed);np.random.seed(seed)
        xyz,rgb,*_=sample_pc(item,point_num=30000)
        assert xyz.shape==rgb.shape==(30000,3) and np.isfinite(xyz).all() and np.isfinite(rgb).all()
        if np.any((rgb<0)|(rgb>1)):raise ValueError('Invalid sampled colors')
        path=data/f'{args.split}_inputs'/f'{name}.ply'
        save_colored_pc_ply(xyz,rgb,str(path))
        saved_xyz,saved_rgb=read_ply_xyzrgb(str(path))
        np.testing.assert_array_equal(saved_xyz,xyz.astype(np.float32))
        np.testing.assert_array_equal(saved_rgb,(rgb.astype(np.float32)*255).astype(np.uint8))
        records.append({'object':name,'seed':seed,'points':30000,'archive_sha256':downloads[name]['sha256'],
            'input_ply_sha256':sha256(path),'texture_sha256':sha256(texture),
            'material_resolution':'exact texture copy to meshes/texture.png; original MTL unchanged',
            'normalization':'raw scan coordinates; inference uses point-cloud bbox',
            'color_sampling':'existing PointDreamer sample_pc, Kaolin image UV, bilinear, no second V flip',
            'point_features':'XYZ + uint8 RGB only; no GT normals, faces, UV or dense colors in inference input'})
        (data/f'{args.split}_inputs/manifest.json').write_text(json.dumps(records,indent=2))
        print('PREPARED',name,flush=True)
    assert len(records)==len(names)
    if split is not None:
        other='test' if args.split=='validation' else 'validation'
        assert not any((data/f'{args.split}_meshes'/n).exists() for n in split[other])
    print('PASS',len(names),args.split,'inputs, exact PLY round-trip, split isolation',flush=True)


if __name__=='__main__':main()
