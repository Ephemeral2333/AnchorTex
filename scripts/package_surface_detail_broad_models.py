#!/usr/bin/env python3
"""Package all nine validation standard OBJ/MTL/PNG outputs with fingerprints.

Requires independent Blender QA for every learned model by default. The optional
195 references have explicit conversion QA; whether they were independently
imported is reported separately, never inferred from another model's import.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from pointdreamer.surface_detail_export import export_standard_viewer_mesh
from summarize_surface_detail_broad import read, sha, dump, PROTOCOL


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT / 'output/12_surface_detail_v1/broad_architecture_v1')
    p.add_argument('--protocol', type=Path, default=PROTOCOL)
    p.add_argument('--steps', type=int, nargs='+', default=[33000])
    p.add_argument('--methods', nargs='+', default=['M0', 'MQ', 'MB', 'MQB'])
    p.add_argument('--blender-qa', nargs='+', type=Path, required=True)
    p.add_argument('--include-baseline', action='store_true')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    protocol = read(args.protocol)
    names = protocol['validation_objects']
    out = args.out or args.root / 'cloudcompare_models'
    if out.exists() or out.with_suffix('.zip').exists():
        raise FileExistsError(f'Use a fresh package destination: {out}')
    imported = {}
    for file in args.blender_qa:
        q = read(file)
        if not q.get('passed'):
            raise RuntimeError(f'Independent Blender QA failed/incomplete: {file}')
        for rec in q['records']:
            imported[rec['method'], rec['step'], rec['object']] = rec
    jobs = []
    for method in args.methods:
        for step in args.steps:
            for name in names:
                source = args.root / method / f'step_{step:06d}' / name / 'viewer_models'
                record = imported.get((method, step, name))
                if record is None or not record.get('passed'):
                    raise RuntimeError(f'Missing independent standard import QA: {method}/{step}/{name}')
                if sha(source / 'model_normalized.obj') != record['standard_obj_sha256']:
                    raise RuntimeError(f'Blender inspected a different OBJ: {source}')
                if sha(source / 'model_normalized.png') != record['standard_texture_sha256']:
                    raise RuntimeError(f'Blender inspected a different PNG: {source}')
                jobs.append((method, step, name, source, True))
    if args.include_baseline:
        for name in names:
            source = args.root / 'reference_viewer_models/195' / name
            if not source.exists():
                legacy = args.root / 'M0' / f'step_{args.steps[0]:06d}' / name / 'external_render_qa/baseline_models'
                export_standard_viewer_mesh(legacy, source)
            jobs.append(('195', 0, name, source, False))
    # Validate the complete source list before creating the user-facing package.
    for _, _, _, source, _ in jobs:
        q = read(source / 'viewer_export_qa.json')
        if not q.get('passed') or q.get('uv_convention') != 'standard_obj_v_up':
            raise RuntimeError(f'Invalid standard export: {source}')
        for ext in ['obj', 'mtl', 'png']:
            path = source / f'model_normalized.{ext}'
            if sha(path) != q['export_sha256'][path.name]:
                raise RuntimeError(f'Export source fingerprint changed: {path}')
    out.mkdir(parents=True)
    records = []
    for method, step, name, source, blender_passed in jobs:
        tag = '195_baseline' if method == '195' else f'{method}_step_{step:06d}'
        dest = out / tag / name
        dest.mkdir(parents=True)
        files = []
        for ext in ['obj', 'mtl', 'png']:
            src = source / f'model_normalized.{ext}'
            dst = dest / (f'{name}_{tag}.obj' if ext == 'obj' else src.name)
            shutil.copy2(src, dst)
            if sha(src) != sha(dst):
                raise RuntimeError(f'Package copy mismatch: {dst}')
            files.append({'file': str(dst.relative_to(out)), 'source': str(src), 'sha256': sha(dst)})
        obj = dest / f'{name}_{tag}.obj'
        if 'mtllib model_normalized.mtl' not in obj.read_text() or 'map_Kd model_normalized.png' not in (dest / 'model_normalized.mtl').read_text():
            raise RuntimeError(f'Material references do not resolve: {dest}')
        records.append({'method': method, 'step': step, 'object': name, 'obj': str(obj.relative_to(out)),
                        'standard_export_passed': True, 'independent_blender_import_passed': blender_passed, 'files': files})
    evidence = out / 'evidence'; evidence.mkdir()
    shutil.copy2(args.protocol, evidence / args.protocol.name)
    for index, path in enumerate(args.blender_qa):
        shutil.copy2(path, evidence / f'blender_qa_{index:02d}.json')
    for step in args.steps:
        source = args.root / 'summary' / f'step_{step:06d}'
        if source.exists():
            shutil.copytree(source, evidence / f'step_{step:06d}')
    dump(out / 'manifest_and_qa.json', {'passed': True, 'uv_convention': 'standard_obj_v_up',
        'scope': 'All nine fixed validation objects; no object-specific fine-tuning, no untouched-test claim',
        'protocol_sha256': sha(args.protocol), 'models': len(records), 'validation_objects': names,
        'learned_models_independently_imported_in_blender': True,
        'baseline_reference_independent_import_claimed': False, 'cloudcompare_gui_tested': False,
        'all_files_match_standard_sources': True, 'material_texture_references_resolve': True, 'records': records})
    lines = ['# 跨物体验证：CloudCompare 标准模型包', '',
        '所有方法均保留固定九个 validation 物体。完整解压，打开带方法和步数的 OBJ；保留同目录 MTL、PNG。每次只显示同物体的一个版本，并保持相同视角切换比较。', '',
        '采用 standard OBJ 的 V 向上约定；全部学习模型已由 Blender 原生导入验证。195 参考如存在，单列其转换 QA，不借用学习模型的导入证据。本机没有运行 CloudCompare GUI。', '',
        '该 validation 集已有历史开发暴露，不是全新测试集。Spritz 的两个输入几何 QA 不合格视角保留显示，但不进入主指标。数值胜平负与视觉偏好分别判断。', '',
        '[文件指纹与检查清单](manifest_and_qa.json)', '']
    for rec in records:
        lines.append(f'- {rec["method"]} / {rec["step"]:,} / [{rec["object"]}]({rec["obj"]})')
    (out / 'README.md').write_text('\n'.join(lines) + '\n')
    archive = out.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(out.rglob('*')):
            if path.is_file():
                z.write(path, path.relative_to(out.parent))
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise RuntimeError('ZIP CRC validation failed')
    print(json.dumps({'package': str(out), 'zip': str(archive), 'models': len(records), 'zip_mib': archive.stat().st_size / 2**20}))


if __name__ == '__main__':
    main()
