#!/usr/bin/env python3
"""CPU standard-OBJ validation and genuine fixed-trajectory turntables for broad study.

blender -b --python scripts/validate_surface_detail_broad_blender.py -- \
  --root output/12_surface_detail_v1/broad_architecture_v1 --steps 33000 \
  --variants M0 MQ MB MQB --turntable

Does not change geometry, imported UVs, textures, or any training result. Reuses
standard import/material checks from the earlier independently tested validator.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import validate_surface_detail_viewer_exports_blender as legacy


def imported_materials_and_render(obj, path, name, destination, camera, threads):
    before = legacy.mesh_arrays(obj.data)
    materials = []
    for material in obj.data.materials:
        if material is None or not material.use_nodes:
            raise RuntimeError(f'Imported MTL missing material nodes: {path}')
        nodes = material.node_tree.nodes
        textures = [node for node in nodes if node.type == 'TEX_IMAGE']
        if len(textures) != 1 or textures[0].image is None:
            raise RuntimeError(f'Expected one texture loaded by the OBJ importer: {path}')
        texture = textures[0]
        first_pixel = tuple(texture.image.pixels[:4])  # Force lazy PNG decode.
        image_path = Path(bpy.path.abspath(texture.image.filepath)).resolve()
        expected = path.parent / 'model_normalized.png'
        if image_path != expected.resolve() or not texture.image.has_data or len(first_pixel) != 4:
            raise RuntimeError(f'OBJ importer did not load the correct adjacent PNG: {path}, {image_path}')
        materials.append({'name': material.name, 'texture_file': str(image_path),
                          'texture_sha256': legacy.sha(image_path), 'texture_loaded': True,
                          'texture_size': list(texture.image.size),
                          'texture_colorspace': texture.image.colorspace_settings.name,
                          'texture_interpolation': texture.interpolation,
                          'loaded_by_standard_obj_import': True})
        # Change illumination only, retaining the exact imported texture and UVs.
        output = next(node for node in nodes if node.type == 'OUTPUT_MATERIAL')
        emission = nodes.new('ShaderNodeEmission')
        emission.inputs['Strength'].default_value = 1
        material.node_tree.links.new(texture.outputs['Color'], emission.inputs['Color'])
        material.node_tree.links.new(emission.outputs[0], output.inputs['Surface'])
    if not materials:
        raise RuntimeError(f'OBJ importer did not load any MTL: {path}')
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.seed = 0
    scene.cycles.use_animated_seed = False
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = threads
    scene.render.resolution_x, scene.render.resolution_y = camera['resolution']
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '8'
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    camera_data = bpy.data.cameras.new('fixed_audit_camera')
    camera_object = bpy.data.objects.new('fixed_audit_camera', camera_data)
    scene.collection.objects.link(camera_object)
    camera_object.location = Vector(camera['location'])
    camera_object.rotation_euler = (-camera_object.location).to_track_quat('-Z', 'Y').to_euler()
    camera_data.type = 'ORTHO'
    camera_data.ortho_scale = camera['ortho_scale']
    scene.camera = camera_object
    scene.render.filepath = str(destination)
    bpy.ops.render.render(write_still=True)
    after = legacy.mesh_arrays(obj.data)
    if not all(np.array_equal(a, b) for a, b in zip(before, after)):
        raise RuntimeError('Rendering modified imported mesh or UVs')
    return {'materials': materials, 'camera': camera, 'render': str(destination),
            'runtime_uv_correction': None, 'uv_unchanged_since_import': True,
            'geometry_unchanged_by_render': True,
            'matrix_world': [list(row) for row in obj.matrix_world],
            'render_shader': 'Imported Image Color -> Emission strength 1 -> Material Output'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT / 'output/12_surface_detail_v1/broad_architecture_v1')
    p.add_argument('--protocol', type=Path, default=ROOT / 'docs/experiments/surface_detail_broad_visual_protocol_v1.json')
    p.add_argument('--variants', nargs='+', default=['M0', 'MQ', 'MB', 'MQB'])
    p.add_argument('--steps', nargs='+', type=int, default=[33000])
    p.add_argument('--objects', nargs='+')
    p.add_argument('--turntable', action='store_true')
    p.add_argument('--threads', type=int, choices=[2, 3, 4], default=2)
    p.add_argument('--out', type=Path)
    args = p.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
    protocol = json.loads(args.protocol.read_text())
    names = args.objects or protocol['validation_objects']
    if not set(names) <= set(protocol['validation_objects']):
        raise ValueError('Only registered validation objects are permitted')
    args.root = args.root.resolve()
    out = args.out.resolve() if args.out else args.root / 'viewer_qa'
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(method, step, name, args.root / method / f'step_{step:06d}' / name)
            for method in args.variants for step in args.steps for name in names]
    fingerprints = {}
    for _, _, _, run in jobs:
        q = json.loads((run / 'viewer_models/viewer_export_qa.json').read_text())
        if not q.get('passed') or q.get('uv_convention') != 'standard_obj_v_up':
            raise RuntimeError(f'Failed standard export QA: {run}')
        for kind in ['models', 'viewer_models']:
            for ext in ['obj', 'mtl', 'png']:
                path = run / kind / f'model_normalized.{ext}'
                digest = legacy.sha(path)
                fingerprints[str(path)] = digest
                if kind == 'viewer_models' and digest != q['export_sha256'][path.name]:
                    raise RuntimeError(f'Export fingerprint mismatch: {path}')
    traj = protocol['turntable']
    elevation = math.radians(traj['elevation_degrees'])
    def location(azimuth):
        az = math.radians(azimuth)
        return [traj['radius'] * math.cos(elevation) * math.sin(az),
                -traj['radius'] * math.cos(elevation) * math.cos(az),
                traj['radius'] * math.sin(elevation)]
    legacy.camera_for = lambda _: {'location': location(0), 'ortho_scale': traj['orthographic_scale'], 'resolution': traj['resolution']}
    result = {'generated_at_utc': datetime.now(timezone.utc).isoformat(), 'blender_version': bpy.app.version_string,
              'script_sha256': legacy.sha(__file__), 'protocol_sha256': legacy.sha(args.protocol),
              'root': str(args.root), 'models_expected': len(jobs), 'models_completed': 0,
              'device': 'CPU', 'threads': args.threads, 'cloudcompare_gui_tested': False,
              'fixed_trajectory': traj, 'true_turntable_requested': args.turntable,
              'all9_per_method': names == protocol['validation_objects'], 'records': [], 'passed': False}
    output_json = out / 'blender_qa.json'
    for method, step, name, run in jobs:
        old, new = run / 'models/model_normalized.obj', run / 'viewer_models/model_normalized.obj'
        ov, ou, of, ofu = legacy.parse_obj(old)
        nv, nu, nf, nfu = legacy.parse_obj(new)
        expected = ou.copy(); expected[:, 1] = 1 - expected[:, 1]
        old_import = legacy.mesh_arrays(legacy.standard_import(old).data)
        obj = legacy.standard_import(new)
        new_import = legacy.mesh_arrays(obj.data)
        expected_import = old_import[2].astype(np.float64).copy(); expected_import[:, 1] = 1 - expected_import[:, 1]
        if expected_import.shape != new_import[2].shape:
            raise RuntimeError(f'Imported topology differs: {new}')
        uv_error = float(np.abs(new_import[2].astype(np.float64) - expected_import).max())
        checks = {'vertices_equal': bool(np.array_equal(ov, nv)), 'faces_equal': bool(np.array_equal(of, nf)),
                  'face_uv_indices_equal': bool(np.array_equal(ofu, nfu)),
                  'png_unchanged': legacy.sha(old.with_suffix('.png')) == legacy.sha(new.with_suffix('.png')),
                  'mtl_unchanged': legacy.sha(old.with_suffix('.mtl')) == legacy.sha(new.with_suffix('.mtl')),
                  'raw_uv_is_1_minus_v': bool(np.max(np.abs(nu - expected)) <= 1e-12),
                  'imported_vertices_equal': bool(np.array_equal(old_import[0], new_import[0])),
                  'imported_faces_equal': bool(np.array_equal(old_import[1], new_import[1])),
                  'imported_uv_is_1_minus_v': uv_error <= legacy.UV_TOLERANCE}
        if not all(checks.values()):
            result['failure'] = {'method': method, 'step': step, 'object': name, 'checks': checks}
            output_json.write_text(json.dumps(result, indent=2) + '\n')
            raise RuntimeError(f'Standard OBJ QA failed: {new}')
        folder = out / method / f'step_{step:06d}' / name
        folder.mkdir(parents=True, exist_ok=True)
        rendered = imported_materials_and_render(obj, new, name, folder / 'frame_000.png', legacy.camera_for(name), args.threads)
        scene = bpy.context.scene
        scene.render.threads = args.threads
        frames = [{'frame': 0, 'azimuth_degrees': 0, 'path': str(folder / 'frame_000.png')}]
        if args.turntable:
            for index, angle in enumerate(traj['azimuth_degrees'][1:], start=1):
                scene.camera.location = Vector(location(angle))
                scene.camera.rotation_euler = (-scene.camera.location).to_track_quat('-Z', 'Y').to_euler()
                destination = folder / f'frame_{index:03d}.png'
                scene.render.filepath = str(destination)
                bpy.ops.render.render(write_still=True)
                frames.append({'frame': index, 'azimuth_degrees': angle, 'path': str(destination)})
        if not all(np.array_equal(a, b) for a, b in zip(new_import, legacy.mesh_arrays(obj.data))):
            raise RuntimeError(f'Turntable modified mesh/UV: {new}')
        rec = {'method': method, 'step': step, 'object': name, 'passed': True, 'standard_obj': str(new),
               'standard_obj_sha256': legacy.sha(new), 'standard_texture_sha256': legacy.sha(new.with_suffix('.png')),
               'legacy_obj': str(old), 'legacy_obj_sha256': legacy.sha(old), 'checks': checks,
               'imported_uv_max_absolute_error': uv_error, 'source_obj_triangles': len(of),
               'imported_triangles': len(new_import[1]), 'importer_triangle_count_delta': len(new_import[1]) - len(of),
               'import_and_render': rendered, 'turntable_frames': frames,
               'true_24_frame_turntable_complete': len(frames) == 24}
        result['records'].append(rec); result['models_completed'] = len(result['records'])
        output_json.write_text(json.dumps(result, indent=2) + '\n')
        print(f'BROAD_VIEWER_QA {len(result["records"])}/{len(jobs)} {method} step={step} object={name}', flush=True)
    result['all_source_and_standard_files_unchanged'] = all(legacy.sha(path) == digest for path, digest in fingerprints.items())
    result['passed'] = result['models_completed'] == len(jobs) and result['all_source_and_standard_files_unchanged']
    output_json.write_text(json.dumps(result, indent=2) + '\n')
    if not result['passed']:
        raise RuntimeError('Source data changed during viewer validation')
    print(json.dumps({'passed': True, 'qa': str(output_json), 'models': len(jobs), 'frames': sum(len(r['turntable_frames']) for r in result['records'])}), flush=True)


if __name__ == '__main__':
    main()
