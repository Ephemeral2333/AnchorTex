#!/usr/bin/env python3
"""CPU regressions for the actual standard-viewer UV export boundary."""
from __future__ import annotations

import argparse
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pointdreamer.surface_detail_export import export_standard_viewer_mesh

OBJ = (b'mtllib model_normalized.mtl\r\n'
       b'v 0 0 0\r\nv 1 0 0\r\nv 0 1 0\r\n'
       b'vt 0.01 0\r\nvt 0.99 1\r\n'
       b'  vt\t2.1\t-0.25 0.125 # preserve UV W and comment\r\n'
       b'vt 0.7 1.25000000000000000000000000000000001\r\n'
       b'vn 0 0 1\r\nusemtl material_0\r\nf 1/1/1 2/2/1 3/3/1\r\n')
MTL = b'newmtl material_0\nKd 1 1 1\nmap_Kd model_normalized.png\n'
# The converter transports texture bytes; decoding/rendering is a separate QA.
PNG_BYTES = b'\x89PNG\r\n\x1a\nunchanged-texture-payload'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixture(root, name='legacy'):
    folder = root / name
    folder.mkdir()
    for suffix, payload in [('obj', OBJ), ('mtl', MTL), ('png', PNG_BYTES)]:
        (folder / ('model_normalized.' + suffix)).write_bytes(payload)
    return folder


def refused(operation, expected, target=None):
    try:
        operation()
    except expected:
        if target is not None:
            assert not target.exists(), target
        return True
    raise AssertionError('Expected export to be rejected')


def run_checks(real_source=None):
    checks = {}
    blocked, opened = [], []
    guard_enabled = False

    def audit(event, args):
        if not guard_enabled or event != 'open':
            return
        try:
            path = Path(os.fsdecode(args[0])).resolve()
        except (TypeError, ValueError):
            return
        opened.append(str(path))
        if any(part in {'labels_train', 'labels_eval', 'google_scanned_objects'} for part in path.parts):
            blocked.append(str(path))
            raise PermissionError('Viewer export attempted label/GT read: ' + str(path))

    sys.addaudithook(audit)
    with tempfile.TemporaryDirectory(prefix='surface-detail-export-') as tmp:
        root = Path(tmp)
        source = fixture(root)
        before = {p.name: sha(p) for p in source.iterdir()}
        target = root / 'viewer_models'
        guard_enabled = True
        manifest = export_standard_viewer_mesh(source, target)
        guard_enabled = False
        output = (target / 'model_normalized.obj').read_bytes()
        old_lines, new_lines = OBJ.splitlines(keepends=True), output.splitlines(keepends=True)
        assert len(old_lines) == len(new_lines)
        for old, new in zip(old_lines, new_lines):
            if old.split() and old.split()[0] == b'vt':
                a, b = old.split(), new.split()
                assert a[:2] == b[:2] and a[3:] == b[3:]
                # Decimal's default context is smaller than this deliberate test.
                from decimal import localcontext
                with localcontext() as context:
                    context.prec = 100
                    assert Decimal(a[2].decode()) + Decimal(b[2].decode()) == 1
            else:
                assert old == new
        assert b'vt 0.01 1\r\n' in output and b'vt 0.99 0\r\n' in output
        assert b'  vt\t2.1\t1.25 0.125 # preserve UV W and comment\r\n' in output
        checks['uv_boundaries_outside_unit_interval_high_precision_and_crlf'] = True
        assert before == {p.name: sha(p) for p in source.iterdir()}
        assert all(sha(target / name) == before[name] for name in ['model_normalized.mtl', 'model_normalized.png'])
        checks['source_unchanged_texture_and_material_bytes_identical'] = True
        assert json.loads((target / 'viewer_export_qa.json').read_text()) == manifest
        assert manifest['passed'] and manifest['uv_convention'] == 'standard_obj_v_up'
        checks['explicit_convention_manifest_and_resolved_materials'] = True
        checks['source_equals_target_rejected'] = refused(lambda: export_standard_viewer_mesh(source, source), ValueError)
        nested = source / 'nested'
        checks['nested_target_rejected_before_write'] = refused(lambda: export_standard_viewer_mesh(source, nested), ValueError, nested)
        checks['existing_output_rejected'] = refused(lambda: export_standard_viewer_mesh(source, target), FileExistsError)
        twice = root / 'double_flip'
        checks['standard_output_input_rejected_before_write'] = refused(lambda: export_standard_viewer_mesh(target, twice), ValueError, twice)
        packaged = root / 'standard_package'; packaged.mkdir()
        (packaged / 'manifest_and_qa.json').write_text(json.dumps({'uv_convention': 'standard_obj_v_up'}))
        marked = fixture(packaged)
        marked_out = root / 'marked_output'
        checks['ancestor_standard_package_marker_rejected'] = refused(lambda: export_standard_viewer_mesh(marked, marked_out), ValueError, marked_out)
        for name, payload in [('missing_uv', OBJ.replace(b'vt ', b'#vt ').replace(b'vt\t', b'#vt\t')),
                              ('incomplete_uv', OBJ.replace(b'vt 0.01 0', b'vt 0.01')),
                              ('nonfinite_uv', OBJ.replace(b'vt 0.01 0', b'vt 0.01 NaN'))]:
            invalid = fixture(root, name)
            (invalid / 'model_normalized.obj').write_bytes(payload)
            destination = root / (name + '_out')
            checks[name + '_rejected_before_write'] = refused(lambda: export_standard_viewer_mesh(invalid, destination), ValueError, destination)
        invalid = fixture(root, 'bad_material')
        (invalid / 'model_normalized.mtl').write_bytes(MTL.replace(b'model_normalized.png', b'../private.png'))
        destination = root / 'bad_material_out'
        checks['unsafe_material_reference_rejected_before_write'] = refused(lambda: export_standard_viewer_mesh(invalid, destination), ValueError, destination)
        if real_source is not None:
            guard_enabled = True
            real = export_standard_viewer_mesh(real_source, root / 'real_viewer')
            guard_enabled = False
            checks['real_model'] = {'source': str(real_source), 'passed': real['passed'],
                                    'uv_count': real['uv_conversion_qa']['uv_count'],
                                    'source_sha256': real['source_sha256'], 'export_sha256': real['export_sha256']}
    assert not blocked
    checks['input_only_export_no_label_or_gt_reads'] = {'passed': True, 'guard': 'sys.addaudithook open',
                                                       'forbidden_attempts': blocked, 'observed_open_events': len(opened)}
    return {'passed': True, 'device': 'cpu', 'checks': checks,
            'scope': 'UV export contract and actual source preservation; independent Blender/CloudCompare image QA is separate'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real-source', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    result = run_checks(args.real_source)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
