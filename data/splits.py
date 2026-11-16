"""Validate the existing GSO development/validation/final-test identity boundary."""
from pathlib import PurePath
import hashlib
import json


def independent_names(split, partition):
    if partition not in ('validation', 'test'): raise ValueError('Unknown independent split')
    seen = set()
    for key, count in (('excluded_development_objects', 54), ('validation', 16), ('test', 64)):
        names = split[key]
        if not isinstance(names, list): raise ValueError('Expected an identity list')
        if any(not isinstance(name, str) or name in ('', '.', '..') or PurePath(name).name != name for name in names):
            raise ValueError('Unsafe object identity')
        if len(names) != count or len(set(names)) != count:
            raise ValueError(f'Changed or duplicate identities in {key}')
        if seen.intersection(names): raise ValueError('Development/validation/test overlap')
        seen.update(names)
    return split[partition]


def training_expansion_names(data):
    independent = data.parent/'gso_independent_v1'
    protocol = json.loads((data/'protocol.json').read_text())
    for file, key in (('split.json', 'independent_split_sha256'), ('catalog.json', 'catalog_sha256')):
        if hashlib.sha256((independent/file).read_bytes()).hexdigest() != protocol[key]:
            raise ValueError('Training expansion source metadata changed')
    split = json.loads((independent/'split.json').read_text())
    independent_names(split, 'validation')
    excluded = set(split['excluded_development_objects']+split['validation']+split['test'])
    catalog = json.loads((independent/'catalog.json').read_text())
    eligible = {row['name'] for row in catalog}-excluded
    expected = sorted(eligible, key=lambda name: hashlib.sha256(('anchortex-training-expansion-v1:'+name).encode()).hexdigest())[:128]
    if protocol['objects'] != expected or len(expected) != 128 or set(protocol['excluded']) != excluded:
        raise ValueError('Training expansion differs from frozen rank or exclusions')
    if any(PurePath(name).name != name or name in ('', '.', '..') for name in expected):
        raise ValueError('Unsafe training identity')
    return expected


def validate_uv_training_split(split, original, independent, extra=()):
    independent_names(independent, 'validation')
    if [len(original[key]) for key in ('train', 'validation', 'probe')] != [45, 6, 3]:
        raise ValueError('Original development split changed')
    if set(original['train']+original['validation']+original['probe']) != set(independent['excluded_development_objects']):
        raise ValueError('Original development identities changed')
    if list(extra) and (len(extra) != 128 or len(set(extra)) != 128):
        raise ValueError('Expected the fixed 128 additional training identities')
    if set(extra) & set(independent['excluded_development_objects']+independent['validation']+independent['test']):
        raise ValueError('Held-out identity in training expansion')
    expected = {key: original[key] for key in ('train', 'validation', 'probe')}
    expected['train'] = original['train']+list(extra)
    if any(split[key] != expected[key] for key in expected):
        raise ValueError('UV training or held-out identities changed')
