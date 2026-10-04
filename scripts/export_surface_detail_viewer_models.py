#!/usr/bin/env python3
"""Convert a legacy surface-detail model package to standard OBJ UV convention.

Only for packages produced by this project's legacy Kaolin + flipped-V renderer.
This is an explicit export boundary: never run it on already-standard OBJ files.
The experiment models/checkpoints and their numeric evaluation are left intact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pointdreamer.surface_detail_export import convert_legacy_obj_uv as convert_obj


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-package', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    source = args.source_package.resolve()
    out = args.out.resolve()
    manifest_path = source / 'manifest_and_qa.json'
    original = json.loads(manifest_path.read_text())
    if original.get('uv_convention') == 'standard_obj_v_up':
        raise ValueError('Input package is already converted; refusing double conversion')
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite {out}')
    # Preflight every source before creating the output package.
    for record in original['records']:
        for entry in record['files']:
            path = (source / entry['packaged']).resolve()
            if not path.is_relative_to(source) or sha(path) != entry['sha256']:
                raise ValueError(f'Source fingerprint mismatch or unsafe path: {path}')
    out.mkdir(parents=True)
    records = []
    for record in original['records']:
        new = {k: v for k, v in record.items() if k not in {'files', 'obj'}}
        new['files'] = []
        for entry in record['files']:
            src = source / entry['packaged']
            rel = Path(entry['packaged'])
            if src.suffix == '.obj':
                rel = rel.with_name(rel.stem + '_cc_fixed.obj')
            dst = out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.suffix == '.obj':
                new['uv_conversion_qa'] = convert_obj(src, dst)
                new['obj'] = str(rel)
            else:
                shutil.copy2(src, dst)
                assert sha(dst) == entry['sha256']
            new['files'].append({'packaged': str(rel), 'sha256': sha(dst),
                                 'source': str(src), 'source_sha256': sha(src)})
        records.append(new)
    manifest = {'passed': True, 'models': len(records),
                'uv_convention': 'standard_obj_v_up',
                'conversion': 'vt v := 1-v; texture PNG byte-identical',
                'source_convention': 'legacy Kaolin implicit V flip plus renderer V flip',
                'source_manifest_sha256': sha(manifest_path),
                'legacy_renderer_texture_flip_v': False,
                'all_geometry_and_face_indices_unchanged': True,
                'all_texture_and_mtl_files_byte_identical': True,
                'cloudcompare_gui_tested': False, 'blender_audit': 'pending',
                'records': records}
    (out / 'manifest_and_qa.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    readme = '''# 修正 UV 方向的 CloudCompare 模型包

请使用本包替代旧 `cloudcompare_models_v1`。旧包遗漏了项目内部 UV 约定到标准 OBJ 的转换，导致 CloudCompare/Blender 中钟面错位。

此包仅将 OBJ 的 `vt` 中 V 改为 `1-V`。几何顶点、三角形、逐角索引、MTL 和纹理 PNG 保持原样，没有重新训练或美化纹理。这是导出修复。

## 打开方式

完整解压后在 CloudCompare 中打开 `.obj`，保留同目录的 `.mtl` 和 `.png`。关闭先前加载的旧模型，再打开带 `_cc_fixed` 后缀的新文件。相同物体坐标重合，每次显示一个版本即可比较。

## 版本含义

- `01_previous_p0_v2`：上一版，四个物体分别用自身 GT 拟合。
- `02_joint_J`：本轮联合融合，四个物体分别用自身 GT 拟合。
- `03_shared_point/training_diagnostic`：共享模型在上述训练物体上的输出。
- `03_shared_point/validation`：共享模型在独立验证物体上的输出，无逐对象微调。

这些标签保持原实验含义。前两版训练预算不同，不能当作严格等预算消融。

## 模型入口

'''
    for record in records:
        readme += f'- [{record["variant"]} / {record["object"]}]({record["obj"]})\n'
    readme += '''
## 验证与复现

检查记录见 `manifest_and_qa.json`。独立 Blender 导入的结果见包内 `viewer_qa/`（完成视觉复核后加入）；没有在本机 CloudCompare GUI 中实测。原缓存与原 OBJ 的旧一致性检查共享 Kaolin 约定，不等于通用查看器验证。

标准 OBJ 查看器应直接加载本包文件。若用项目现有 `render_textured_mesh` 重新渲染本包，必须设置 `texture_flip_v=False`；否则旧流程会再次使用不匹配的 V 约定。
'''
    (out / 'README.md').write_text(readme)
    print(json.dumps({'out': str(out), 'models': len(records), 'conversion_qa_passed': True}))


if __name__ == '__main__':
    main()
