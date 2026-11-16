"""Download the frozen independent GSO split without inspecting test textures."""
import sys
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote
import zipfile
import requests

PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from utils.files import sha256
ROOT=Path('/media/data2/liyh/AnchorTex/runtime/datasets/gso_independent_v1')


def download(name,previous,root=ROOT):
    if Path(name).name!=name or name in ('.','..'):raise ValueError('Invalid object name')
    path=root/'archives'/f'{name}.zip'
    if name in previous and path.exists() and sha256(path)==previous[name]['sha256']:
        return previous[name]
    url='https://fuel.gazebosim.org/1.0/GoogleResearch/models/'+quote(name,safe='')+'.zip'
    partial=path.with_suffix('.zip.part')
    with requests.get(url,stream=True,timeout=(15,60)) as response:
        response.raise_for_status()
        total=0
        with partial.open('wb') as stream:
            for chunk in response.iter_content(1024*1024):
                total+=len(chunk)
                if total>256*1024*1024:raise ValueError(f'Unexpectedly large object: {name}')
                stream.write(chunk)
    with zipfile.ZipFile(partial) as archive:
        entries=archive.infolist()
        if sum(x.file_size for x in entries)>2*1024**3:raise ValueError('Unexpected expanded size')
        if any(Path(x.filename).is_absolute() or '..' in Path(x.filename).parts for x in entries):
            raise ValueError('Unsafe archive path')
        if archive.testzip() is not None:raise ValueError('Corrupt archive')
    partial.replace(path)
    return {'object':name,'url':url,'bytes':path.stat().st_size,'sha256':sha256(path),
            'archive_crc_verified':True,'textures_inspected':False}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    split=json.loads((ROOT/'split.json').read_text())
    names=split['validation']+split['test']
    assert len(names)==len(set(names)) and not (set(names)&set(split['excluded_development_objects']))
    (ROOT/'archives').mkdir(exist_ok=True)
    manifest=ROOT/'downloads.json'
    old=json.loads(manifest.read_text()) if manifest.exists() else {}
    previous={r['object']:r for r in old.get('objects',[])}
    records=[];failures=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(download,name,previous):name for name in names}
        for future in as_completed(futures):
            name=futures[future]
            try:
                records.append(future.result());print('DOWNLOADED',name,len(records),'/',len(names),flush=True)
            except Exception as error:
                failures.append({'object':name,'error':str(error)});print('FAILED',name,str(error),flush=True)
            manifest.write_text(json.dumps({'split_sha256':sha256(ROOT/'split.json'),
                'objects':sorted(records,key=lambda r:r['object']),'failures':failures,
                'license':'CC BY 4.0; Google Research, see catalog.json for per-object metadata'},indent=2))
    if failures:raise RuntimeError(f'{len(failures)} downloads failed; rerun to retry')


if __name__=='__main__':main()
