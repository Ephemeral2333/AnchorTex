#!/usr/bin/env python3
"""Read-only asset identity/near-duplicate audit for the frozen full54 split.

Uses file hashes, name tokens, normalized point-cloud distance, texture pHash,
and original catalogue thumbnails. No reconstruction scores influence selection.
Original test assets are read only for split integrity, never exported as labels.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
from pathlib import Path
import time
from itertools import combinations

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from plyfile import PlyData
from scipy.fft import dctn
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
STOP_WORDS={'the','and','with','for','x','of','in','set','total','fl','oz','inch','inches'}


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):
            h.update(b)
    return h.hexdigest()


def phash(path):
    a=np.asarray(Image.open(path).convert('L').resize((32,32),Image.Resampling.LANCZOS),dtype=np.float32)
    coeff=dctn(a,type=2,norm='ortho')[:8,:8].reshape(-1)[1:]
    return coeff>np.median(coeff)


def bitstring(x):
    return ''.join('1' if v else '0' for v in x)


def name_tokens(name):
    return set(t.lower() for t in name.split('_') if t.lower() not in STOP_WORDS and not t.isnumeric() and len(t)>1)


def summarize_obj(path):
    vertices=[];faces=0
    for line in Path(path).read_text(errors='replace').splitlines():
        if line.startswith('v '):
            vertices.append([float(v) for v in line.split()[1:4]])
        elif line.startswith('f '):
            faces+=1
    v=np.asarray(vertices,dtype=np.float64)
    center=(v.min(0)+v.max(0))/2;extent=v.max(0)-v.min(0)
    norm=(v-center)/extent.max()
    canonical=np.round(norm,6)
    order=np.lexsort(canonical.T[::-1])
    return {'vertex_count':len(v),'face_count':faces,'raw_extent':extent.tolist(),
            'normalized_extent':(extent/extent.max()).tolist(),
            'canonical_vertices_sha256':hashlib.sha256(canonical[order].astype('<f8').tobytes()).hexdigest()}


def points(path):
    p=PlyData.read(path)['vertex']
    return np.stack([p['x'],p['y'],p['z']],-1).astype(np.float64)


def font(size):
    f=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    return ImageFont.truetype(str(f),size) if f.exists() else ImageFont.load_default()


def draw_object(canvas,d,record,box,label=None):
    x,y,w,h=box
    thumbs=record['thumbnails']
    if thumbs:
        image=Image.open(thumbs[0]['path']).convert('RGB');image.thumbnail((w-12,h-65))
        canvas.paste(image,(x+(w-image.width)//2,y+3))
    tokens=(label or record['object']).replace('_',' ').split()
    lines=[];line=''
    for word in tokens:
        if len(line+' '+word)>33:
            lines.append(line);line=word
        else:line=(line+' '+word).strip()
    if line:lines.append(line)
    for i,part in enumerate(lines[:4]):
        d.text((x+7,y+h-62+i*14),part,font=font(11),fill='black')


def run(args):
    started=time.time();out=args.out;out.mkdir(parents=True,exist_ok=True)
    j=json.loads(args.split.read_text());entries=j['objects'];records=[];internal={}
    failures=[]
    all_names=[x['object'] for x in entries]
    if len(all_names)!=len(set(all_names)):failures.append('duplicate_object_ids')
    for split in ['train','validation','test']:
        if set(j[split])!=set(x['object'] for x in entries if x['split']==split):failures.append('split_membership_mismatch:'+split)
    for a,b in combinations(['train','validation','test'],2):
        if set(j[a]) & set(j[b]):failures.append('split_overlap:'+a+':'+b)
    groups=[]
    for group,names in j['group_constraints'].items():
        assigned=sorted(set(x['split'] for x in entries if x['object'] in names))
        groups.append({'group':group,'members':names,'splits':assigned,'passed':len(assigned)==1})
        if len(assigned)!=1:failures.append('group_leak:'+group)
    for n,e in enumerate(entries):
        name=e['object'];f=e['files'];checks={}
        for key,info in f.items():
            path=Path(info['path']);exists=path.is_file();digest=sha(path) if exists else None
            ok=exists and (not info.get('sha256') or digest==info['sha256'])
            checks[key]={'path':str(path),'exists':exists,'sha256':digest,'matches_frozen_hash':ok}
            if not ok:failures.append('missing_or_changed:'+name+':'+key)
        mesh=Path(f['gt_mesh']['path']);asset=mesh.parent.parent
        textures=sorted(p for p in mesh.parent.glob('*') if p.suffix.lower() in {'.png','.jpg','.jpeg'})
        tex=[]
        for p in textures:
            im=Image.open(p).convert('RGB');small=np.asarray(im.resize((64,64)),dtype=np.float32)/255
            tex.append({'path':str(p),'sha256':sha(p),'width':im.width,'height':im.height,
                        'phash63':bitstring(phash(p)), 'rgb_mean':small.mean((0,1)).tolist(),
                        'rgb_std':small.std((0,1)).tolist()})
        thumbs=[{'path':str(p),'sha256':sha(p),'phash63':bitstring(phash(p))}
                for p in sorted((asset/'thumbnails').glob('*.jpg'))]
        pc=points(f['pc']['path']);tree=cKDTree(pc);query=pc[np.linspace(0,len(pc)-1,min(1024,len(pc)),dtype=int)]
        raw_pc=ROOT/'datasets/google_scanned_objects/pc_ply'/f'{name}.ply'
        raw_exists=raw_pc.is_file()
        if not raw_exists:failures.append('missing_original_pc:'+name)
        record={'object':name,'split':e['split'],'tokens':sorted(name_tokens(name)), 'checks':checks,
                'gt_shape':summarize_obj(mesh),'textures':tex,'thumbnails':thumbs,'input_point_count':len(pc),
                'original_pc':{'path':str(raw_pc),'exists':raw_exists,'sha256':sha(raw_pc) if raw_exists else None}}
        records.append(record);internal[name]=(tree,query)
        print(f'[profile] {n+1}/{len(entries)} {name}',flush=True)
    pairs=[]
    for a,b in combinations(records,2):
        if a['split']==b['split']:continue
        ta,qa=internal[a['object']];tb,qb=internal[b['object']]
        ab=tb.query(qa,workers=1)[0];ba=ta.query(qb,workers=1)[0]
        shape=float((ab.mean()+ba.mean())/2)
        at=set(a['tokens']);bt=set(b['tokens']);jaccard=len(at&bt)/max(1,len(at|bt))
        thumb_dist=min((sum(x!=y for x,y in zip(ia['phash63'],ib['phash63'])) for ia in a['thumbnails'] for ib in b['thumbnails']),default=63)
        tex_dist=min((sum(x!=y for x,y in zip(ia['phash63'],ib['phash63'])) for ia in a['textures'] for ib in b['textures']),default=63)
        exact_tex=bool({x['sha256'] for x in a['textures']} & {x['sha256'] for x in b['textures']})
        exact_shape=a['gt_shape']['canonical_vertices_sha256']==b['gt_shape']['canonical_vertices_sha256']
        exact_pc=a['checks']['pc']['sha256']==b['checks']['pc']['sha256']
        pairs.append({'a':a['object'],'a_split':a['split'],'b':b['object'],'b_split':b['split'],
                      'symmetric_point_distance':shape,'name_jaccard':jaccard,'thumbnail_phash_hamming_min':thumb_dist,
                      'texture_phash_hamming_min':tex_dist,'exact_texture':exact_tex,'exact_canonical_shape':exact_shape,
                      'exact_input_pc':exact_pc,'screen_score':shape/.05+thumb_dist/32-jaccard/2,
                      'candidate_rule':bool(exact_tex or exact_shape or exact_pc or (shape<.02 and thumb_dist<=12) or jaccard>=.45)})
    pairs.sort(key=lambda p:p['screen_score'])
    exact=[p for p in pairs if p['exact_texture'] or p['exact_canonical_shape'] or p['exact_input_pc']]
    candidates=[p for p in pairs if p['candidate_rule']]
    # Inspect at least the top 20, all rule hits, and the five nearest shapes.
    selected=[];seen=set()
    for p in pairs[:20]+candidates+sorted(pairs,key=lambda p:p['symmetric_point_distance'])[:5]:
        key=(p['a'],p['b'])
        if key not in seen:selected.append(p);seen.add(key)
    lookup={r['object']:r for r in records}
    for split in ['train','validation','test']:
        selected_records=[r for r in records if r['split']==split];cols=6 if split=='train' else 3;rows=(len(selected_records)+cols-1)//cols
        canvas=Image.new('RGB',(cols*260,rows*260),(248,248,248));d=ImageDraw.Draw(canvas)
        for i,r in enumerate(selected_records):draw_object(canvas,d,r,((i%cols)*260,(i//cols)*260,260,260))
        canvas.save(out/f'contact_{split}.jpg',quality=88)
    for page,start in enumerate(range(0,len(selected),8)):
        group=selected[start:start+8];canvas=Image.new('RGB',(1040,len(group)*250),(248,248,248));d=ImageDraw.Draw(canvas)
        for i,pair in enumerate(group):
            draw_object(canvas,d,lookup[pair['a']],(0,i*250,360,250),pair['a_split']+' | '+pair['a'])
            draw_object(canvas,d,lookup[pair['b']],(360,i*250,360,250),pair['b_split']+' | '+pair['b'])
            for line,text in enumerate([f"Pair {start+i}",f"shape dist {pair['symmetric_point_distance']:.4f}",f"photo hash {pair['thumbnail_phash_hamming_min']}/63",f"texture hash {pair['texture_phash_hamming_min']}/63",f"name overlap {pair['name_jaccard']:.2f}"]):
                d.text((735,i*250+25+25*line),text,font=font(15),fill='black')
        canvas.save(out/f'candidate_pairs_{page:02d}.jpg',quality=88)
    result={'schema_version':1,'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            'purpose':'split-integrity audit before P1; not test-label training or performance selection',
            'split_path':str(args.split),'split_sha256':sha(args.split),'audit_script_sha256':sha(__file__),
            'object_count':len(records),'split_counts':{s:len(j[s]) for s in ['train','validation','test']},
            'input_integrity_failures':failures,'group_checks':groups,'cross_split_pair_count':len(pairs),
            'exact_cross_split_matches':exact,'rule_candidate_count':len(candidates),'visual_review_pairs':selected,
            'all_cross_split_pairs':pairs,'objects':records,'elapsed_seconds':time.time()-started,
            'interpretation_limits':['Shape distance uses saved normalized point clouds and fixed orientation; no ICP invariance.',
                                     'pHash/photo thresholds screen candidates only; they do not prove or disprove duplicate identity.',
                                     'Category similarity, particularly white ceramics and folded towels, is not by itself instance duplication.',
                                     'Historically used full54 is not a pristine external test collection.'],
            'manual_review_status':'pending_contact_sheet_review'}
    (out/'audit.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k in {'object_count','split_counts','input_integrity_failures','cross_split_pair_count','exact_cross_split_matches','rule_candidate_count','elapsed_seconds'}},indent=2),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',type=Path,default=ROOT/'docs/experiments/surface_detail_split_v1.json')
    p.add_argument('--out',type=Path,default=ROOT/'docs/experiments/surface_detail_split_audit_v1')
    run(p.parse_args())

if __name__=='__main__':main()
