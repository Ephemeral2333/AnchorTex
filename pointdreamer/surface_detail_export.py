"""Explicit boundary from legacy Kaolin UVs to standard OBJ viewer packages.

Call only with the project's legacy ``models`` output. UV coordinates alone
cannot identify a convention: the source provenance remains the caller's
responsibility. Standard outputs carry a manifest to reject double conversion.
This module uses no model, label, dataset, or rendering dependencies.
"""
from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

STANDARD_UV_CONVENTION = 'standard_obj_v_up'
LEGACY_UV_CONVENTION = 'legacy_kaolin_with_project_renderer_v_flip'
_UV_LINE = re.compile(rb'^(\s*vt\s+\S+\s+)([^\s#]+)(.*)$', re.DOTALL)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assert_legacy_source(source: Path) -> None:
    # A package-level marker also protects the earlier CloudCompare exports.
    for folder in (source.parent, *source.parent.parents):
        for name in ('viewer_export_qa.json', 'manifest_and_qa.json'):
            marker = folder / name
            if marker.is_file():
                content = json.loads(marker.read_text())
                if content.get('uv_convention') == STANDARD_UV_CONVENTION:
                    raise ValueError(f'Already standard OBJ; refusing double conversion: {marker}')


def _converted_obj(source: Path) -> tuple[bytes, dict]:
    _assert_legacy_source(source)
    original = source.read_bytes()
    converted = []
    uv_count = 0
    for line in original.splitlines(keepends=True):
        parts = line.split()
        if parts and parts[0] == b'vt':
            match = _UV_LINE.match(line)
            if match is None:
                raise ValueError(f'Incomplete UV coordinate in {source}')
            value = Decimal(match[2].decode('ascii'))
            if not value.is_finite():
                raise ValueError(f'Nonfinite UV coordinate in {source}')
            with localcontext() as context:
                context.prec = max(50, len(value.as_tuple().digits) + abs(value.as_tuple().exponent) + 5)
                complement = format(Decimal(1) - value, 'f').encode('ascii')
                if value + Decimal(complement.decode('ascii')) != 1:
                    raise ValueError('UV complement lost decimal precision')
            line = match[1] + complement + match[3]
            uv_count += 1
        converted.append(line)
    if not uv_count:
        raise ValueError(f'No UV coordinates in {source}')
    output = b''.join(converted)
    return output, {'uv_count': uv_count, 'only_vt_v_tokens_changed': True,
                    'only_vt_lines_changed': True, 'v_complement_exact_decimal': True,
                    'vertices_faces_indices_unchanged': True}


def convert_legacy_obj_uv(source: Path, target: Path) -> dict:
    """Convert one explicitly legacy OBJ; caller must package its material files."""
    source, target = Path(source).resolve(), Path(target).resolve()
    if source == target:
        raise ValueError('Source and target OBJ must differ')
    if target.exists():
        raise FileExistsError(f'Refusing to overwrite {target}')
    output, qa = _converted_obj(source)
    with target.open('xb') as handle:
        handle.write(output)
    return qa


def _validate_materials(source: Path) -> dict:
    obj = source / 'model_normalized.obj'
    mtl = source / 'model_normalized.mtl'
    png = source / 'model_normalized.png'
    for path in (obj, mtl, png):
        if not path.is_file() or path.resolve().parent != source:
            raise ValueError(f'Missing file or out-of-directory material reference: {path}')
    obj_tokens = [line.split('#', 1)[0].split() for line in obj.read_text().splitlines()]
    libraries = [parts[1:] for parts in obj_tokens if parts and parts[0] == 'mtllib']
    if libraries != [['model_normalized.mtl']]:
        raise ValueError(f'Expected exactly mtllib model_normalized.mtl in {obj}')
    used = {parts[1] for parts in obj_tokens if len(parts) == 2 and parts[0] == 'usemtl'}
    mtl_tokens = [line.split('#', 1)[0].split() for line in mtl.read_text().splitlines()]
    defined = {parts[1] for parts in mtl_tokens if len(parts) == 2 and parts[0] == 'newmtl'}
    textures = [parts for parts in mtl_tokens if parts and (parts[0].startswith('map_') or parts[0] in {'bump', 'disp', 'decal', 'refl'})]
    if not used or not used <= defined:
        raise ValueError(f'OBJ references undefined or missing materials in {mtl}')
    if not textures or any(parts != ['map_Kd', 'model_normalized.png'] for parts in textures):
        raise ValueError(f'Expected only map_Kd model_normalized.png references in {mtl}')
    return {'mtllib': 'model_normalized.mtl', 'texture': 'model_normalized.png',
            'used_materials': sorted(used), 'all_references_resolved': True}


def export_standard_viewer_mesh(legacy_models_dir: Path, viewer_models_dir: Path) -> dict:
    """Create a fresh standard OBJ/MTL/PNG package, retaining legacy artifacts.

    The returned dict is also saved as ``viewer_export_qa.json``. Consumers of
    this standard OBJ must disable this project's legacy ``texture_flip_v``.
    Existing targets and marked standard inputs fail before creating artifacts.
    """
    source = Path(legacy_models_dir).resolve()
    target = Path(viewer_models_dir).resolve()
    if source == target or source in target.parents or target in source.parents:
        raise ValueError('Legacy and viewer directories must be separate, non-nested directories')
    if target.exists():
        raise FileExistsError(f'Refusing to overwrite existing viewer directory: {target}')
    _assert_legacy_source(source / 'model_normalized.obj')
    material_qa = _validate_materials(source)
    obj_bytes, uv_qa = _converted_obj(source / 'model_normalized.obj')
    names = ['model_normalized.obj', 'model_normalized.mtl', 'model_normalized.png']
    source_hashes = {name: _sha(source / name) for name in names}
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f'.{target.name}.staging-', dir=target.parent))
    try:
        (staging / names[0]).write_bytes(obj_bytes)
        for name in names[1:]:
            shutil.copy2(source / name, staging / name)
        destination_hashes = {name: _sha(staging / name) for name in names}
        unchanged = all(destination_hashes[name] == source_hashes[name] for name in names[1:])
        if not unchanged or any(_sha(source / name) != source_hashes[name] for name in names):
            raise RuntimeError('Source changed during export or material copy is not byte-identical')
        manifest = {'passed': True, 'schema_version': 1,
                    'source_convention': LEGACY_UV_CONVENTION,
                    'uv_convention': STANDARD_UV_CONVENTION,
                    'conversion': 'vt v := 1-v; OBJ U/W, non-UV bytes, MTL and PNG unchanged',
                    'viewer_mesh': str(target / names[0]),
                    'manifest_path': str(target / 'viewer_export_qa.json'),
                    'legacy_mesh': str(source / names[0]),
                    'legacy_models_preserved': True,
                    'legacy_renderer_texture_flip_v': False,
                    'material_files_byte_identical': unchanged,
                    'source_sha256': source_hashes, 'export_sha256': destination_hashes,
                    'material_qa': material_qa, 'uv_conversion_qa': uv_qa,
                    'cloudcompare_gui_tested': False, 'independent_renderer_tested': False}
        (staging / 'viewer_export_qa.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
        if target.exists():
            raise FileExistsError(f'Viewer target appeared during export: {target}')
        staging.rename(target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest
