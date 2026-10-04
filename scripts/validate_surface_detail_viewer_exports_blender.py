#!/usr/bin/env python3
"""Independently import standard viewer OBJ exports and render them with Blender.

Run with Blender, not the training Python environment:
  blender -b --python scripts/validate_surface_detail_viewer_exports_blender.py -- \
    --root output/12_surface_detail_v1/shared_four_object_fit_v1

Uses CPU rendering. Never adjusts imported UVs or edits source OBJ/MTL/PNG.
The legacy models are imported only to verify geometry and the explicit 1-V
export boundary. Imported materials must load their adjacent PNG by themselves.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OBJECTS = ['Crosley_Alarm_Clock_Vintage_Metal',
           'Tag_Dishtowel_Basket_Weave_Red_18_x_26',
           'Threshold_Porcelain_Teapot_White', 'Sushi_Mat']
UV_TOLERANCE = 6e-8


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def parse_obj(path):
    vertices, uv, faces, face_uv = [], [], [], []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == 'v':
            vertices.append([float(x) for x in parts[1:4]])
        elif parts[0] == 'vt':
            uv.append([float(x) for x in parts[1:3]])
        elif parts[0] == 'f':
            if len(parts) != 4:
                raise ValueError(f'Expected triangles in {path}')
            corners = [x.split('/') for x in parts[1:]]
            faces.append([int(x[0]) - 1 for x in corners])
            face_uv.append([int(x[1]) - 1 for x in corners])
    return (np.asarray(vertices, dtype=np.float64), np.asarray(uv, dtype=np.float64),
            np.asarray(faces, dtype=np.int32), np.asarray(face_uv, dtype=np.int32))


def mesh_arrays(mesh):
    if not mesh.uv_layers.active:
        raise RuntimeError('OBJ import did not create UVs')
    if any(len(p.vertices) != 3 for p in mesh.polygons):
        raise RuntimeError('Unexpected nontriangle after Blender import')
    vertices = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get('co', vertices)
    loops = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get('vertex_index', loops)
    uv = np.empty(len(mesh.loops) * 2, np.float32)
    mesh.uv_layers.active.data.foreach_get('uv', uv)
    return vertices.reshape(-1, 3), loops.reshape(-1, 3), uv.reshape(-1, 2)


def standard_import(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.obj_import(filepath=str(path), forward_axis='Y', up_axis='Z')
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
    if len(meshes) != 1:
        raise RuntimeError(f'Expected exactly one imported mesh: {path}, found {len(meshes)}')
    return meshes[0]


def camera_for(name):
    if name == 'Crosley_Alarm_Clock_Vintage_Metal':
        return {'location': [0, -3, .85], 'ortho_scale': 1.15, 'resolution': [640, 800]}
    if name == 'Sushi_Mat':
        return {'location': [0, -.3, 3], 'ortho_scale': 1.15, 'resolution': [640, 640]}
    if 'Towel' in name or 'Dishtowel' in name:
        return {'location': [0, -.3, 3], 'ortho_scale': 1.25, 'resolution': [640, 640]}
    return {'location': [1.6, -3, 1.65], 'ortho_scale': 1.45, 'resolution': [640, 640]}


def imported_materials_and_render(obj, path, name, destination):
    before = mesh_arrays(obj.data)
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
                          'texture_sha256': sha(image_path), 'texture_loaded': True,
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
    scene.render.threads = 4
    camera = camera_for(name)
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
    after = mesh_arrays(obj.data)
    if not all(np.array_equal(a, b) for a, b in zip(before, after)):
        raise RuntimeError('Rendering modified imported mesh or UVs')
    return {'materials': materials, 'camera': camera, 'render': str(destination),
            'runtime_uv_correction': None, 'uv_unchanged_since_import': True,
            'geometry_unchanged_by_render': True,
            'matrix_world': [list(row) for row in obj.matrix_world],
            'render_shader': 'Imported Image Color -> Emission strength 1 -> Material Output'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT / 'output/12_surface_detail_v1/shared_four_object_fit_v1')
    p.add_argument('--steps', nargs='+', type=int, default=[2000, 4000, 8000])
    p.add_argument('--objects', nargs='+', default=OBJECTS)
    p.add_argument('--out', type=Path)
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    args = p.parse_args(argv)
    args.root = args.root.resolve()
    out = args.out.resolve() if args.out else args.root / 'viewer_qa'
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(step, name, args.root / f'step_{step:06d}' / name) for step in args.steps for name in args.objects]
    fingerprints = {}
    for step, name, run in jobs:
        qa_path = run / 'viewer_models/viewer_export_qa.json'
        if not json.loads(qa_path.read_text())['passed']:
            raise RuntimeError(f'Export QA failed: {qa_path}')
        for directory in ('models', 'viewer_models'):
            for suffix in ('obj', 'mtl', 'png'):
                path = run / directory / f'model_normalized.{suffix}'
                fingerprints[str(path)] = sha(path)
    result = {'generated_at_utc': datetime.now(timezone.utc).isoformat(),
              'blender_version': bpy.app.version_string, 'blender_binary': bpy.app.binary_path,
              'blender_build_hash': bpy.app.build_hash.decode(),
              'script': str(Path(__file__).resolve()), 'script_sha256': sha(__file__),
              'command': sys.argv, 'root': str(args.root), 'models_expected': len(jobs),
              'full_three_stage_four_object_protocol': args.steps == [2000, 4000, 8000] and args.objects == OBJECTS,
              'cloudcompare_gui_tested': False, 'engine': 'CYCLES', 'device': 'CPU',
              'samples': 1, 'denoising': False, 'uv_absolute_tolerance': UV_TOLERANCE,
              'material_purpose': 'Unlit imported colors isolate UV mapping from illumination; no texture editing.',
              'records': [], 'passed': False}
    output_json = out / 'blender_qa.json'
    for step, name, run in jobs:
        old = run / 'models/model_normalized.obj'
        new = run / 'viewer_models/model_normalized.obj'
        old_vertices, old_uv, old_faces, old_face_uv = parse_obj(old)
        new_vertices, new_uv, new_faces, new_face_uv = parse_obj(new)
        expected_uv = old_uv.copy()
        expected_uv[:, 1] = 1 - expected_uv[:, 1]
        raw_uv_error = float(np.max(np.abs(new_uv - expected_uv)))
        old_object = standard_import(old)
        old_import = mesh_arrays(old_object.data)
        new_object = standard_import(new)
        new_import = mesh_arrays(new_object.data)
        expected_import_uv = old_import[2].astype(np.float64).copy()
        expected_import_uv[:, 1] = 1 - expected_import_uv[:, 1]
        if new_import[2].shape != expected_import_uv.shape:
            raise RuntimeError(f'Imported topology differs across UV conversion: {new}')
        imported_uv_error = float(np.max(np.abs(new_import[2].astype(np.float64) - expected_import_uv)))
        checks = {'source_and_standard_vertices_equal': bool(np.array_equal(old_vertices, new_vertices)),
                  'source_and_standard_face_vertex_indices_equal': bool(np.array_equal(old_faces, new_faces)),
                  'source_and_standard_face_uv_indices_equal': bool(np.array_equal(old_face_uv, new_face_uv)),
                  'source_png_bytes_unchanged': sha(old.with_suffix('.png')) == sha(new.with_suffix('.png')),
                  'source_mtl_bytes_unchanged': sha(old.with_suffix('.mtl')) == sha(new.with_suffix('.mtl')),
                  'raw_standard_uv_matches_source_1_minus_v': raw_uv_error <= 1e-12,
                  'imported_vertices_match_old_import': bool(np.array_equal(old_import[0], new_import[0])),
                  'imported_face_vertex_indices_match_old_import': bool(np.array_equal(old_import[1], new_import[1])),
                  'imported_per_corner_uv_matches_source_1_minus_v': imported_uv_error <= UV_TOLERANCE}
        if not all(checks.values()):
            result['failed_model'] = {'step': step, 'object': name, 'checks': checks}
            output_json.write_text(json.dumps(result, indent=2) + '\n')
            raise RuntimeError(f'Standard export comparison failed: {new}: {checks}')
        destination = out / f'step_{step:06d}_{name}_standard_import.png'
        rendered = imported_materials_and_render(new_object, new, name, destination)
        repeated = np.any(np.sort(old_faces, axis=1)[:, 1:] == np.sort(old_faces, axis=1)[:, :-1], axis=1)
        triangles = old_vertices[old_faces]
        doubled_area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
        record = {'step': step, 'object': name, 'standard_obj': str(new), 'standard_obj_sha256': sha(new),
                  'legacy_obj': str(old), 'legacy_obj_sha256': sha(old), 'checks': checks, 'passed': True,
                  'raw_uv_max_absolute_error': raw_uv_error,
                  'imported_per_corner_uv_max_absolute_error': imported_uv_error,
                  'source_obj_triangles': len(old_faces), 'old_import_triangles': len(old_import[1]),
                  'new_import_triangles': len(new_import[1]),
                  'importer_triangle_count_delta': len(new_import[1]) - len(old_faces),
                  'source_repeated_vertex_index_triangles': int(repeated.sum()),
                  'source_geometric_near_zero_area_triangles_at_1e_minus_16': int((doubled_area <= 1e-16).sum()),
                  'importer_note': 'Blender may discard degenerate triangles; old and new imports must remain identical in geometry and topology.',
                  'import_and_render': rendered}
        result['records'].append(record)
        result['models_completed'] = len(result['records'])
        output_json.write_text(json.dumps(result, indent=2) + '\n')
        print(f'VIEWER_QA_MODEL_COMPLETED {len(result["records"])}/{len(jobs)} step={step} object={name}', flush=True)
    result['all_source_and_standard_files_unchanged_by_validation'] = all(sha(path) == digest for path, digest in fingerprints.items())
    result['passed'] = len(result['records']) == len(jobs) and all(r['passed'] for r in result['records']) and result['all_source_and_standard_files_unchanged_by_validation']
    output_json.write_text(json.dumps(result, indent=2) + '\n')
    if not result['passed']:
        raise RuntimeError('Final viewer QA failed')
    print(json.dumps({'passed': True, 'models': len(jobs), 'qa': str(output_json), 'cloudcompare_gui_tested': False}), flush=True)


if __name__ == '__main__':
    main()
