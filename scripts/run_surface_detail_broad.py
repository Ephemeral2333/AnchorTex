#!/usr/bin/env python3
"""Run the preregistered broad surface-restoration architecture experiment.

New outputs only; phases are explicit so failed jobs never silently count as
completed. All subprocesses use argument lists and immutable provenance hashes.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
VARIANTS={"M0":("moments","unet"),"MQ":("quality","unet"),"MB":("moments","nafnet"),"MQB":("quality","nafnet")}
SEEDS=[20260906,20260907,20260908]
SOURCES=["scripts/run_surface_detail_broad.py","scripts/train_surface_detail_study.py",
 "scripts/train_surface_detail.py","scripts/evaluate_surface_detail_study_checkpoint.py",
 "scripts/infer_surface_detail_study.py","scripts/render_surface_detail_results.py",
 "pointdreamer/surface_detail_export.py","pointdreamer/surface_detail_joint.py",
 "pointdreamer/surface_detail_sampling.py","pointdreamer/surface_detail_patch_selection.py",
 "models/surface_detail/restorer.py","models/surface_detail/nafnet.py",
 "docs/experiments/surface_detail_broad_architecture_plan_v1.md",
 "docs/experiments/surface_detail_broad_visual_protocol_v1.json",
 "docs/experiments/surface_detail_split_v1.json"]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):h.update(block)
    return h.hexdigest()


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")
    tmp.replace(path)


def check_sources(out):
    frozen=json.loads((out/"provenance/source_hashes.json").read_text())
    changed=[rel for rel,digest in frozen.items() if not (ROOT/rel).exists() or sha(ROOT/rel)!=digest]
    if changed:raise RuntimeError("Frozen experiment sources changed: "+str(changed))
    protocol=json.loads((out/"protocol.json").read_text())
    if sha(protocol["manifest"])!=protocol["manifest_sha256"]:raise RuntimeError("Training/validation manifest changed")
    for rel,digest in protocol.get("dataset_control_sha256",{}).items():
        if sha(Path(protocol["dataset"])/rel)!=digest:raise RuntimeError("Frozen dataset control changed: "+rel)
    init_qa=json.loads((out/"qa/initialization.json").read_text())
    for seed,record in init_qa.items():
        for variant,digest in record["initial_state_sha256"].items():
            if sha(out/"initial_states"/seed/(variant+".pt"))!=digest:raise RuntimeError("Initial weights changed")


def prepare(out,dataset,manifest):
    if out.exists():raise FileExistsError("Choose a fresh experiment root: "+str(out))
    split=json.loads((ROOT/"docs/experiments/surface_detail_split_v1.json").read_text())
    cohort=json.loads(manifest.read_text())
    train=cohort["train"];validation=cohort["validation"]
    readiness=json.loads((dataset/"frozen_manifest.json").read_text())
    data_qa=json.loads((dataset/"cache_qa.json").read_text())
    if not readiness.get("complete") or not data_qa.get("passed") or data_qa.get("test_assets_read"):
        raise RuntimeError("Dataset preparation/QA is not ready")
    if readiness["cache_qa_sha256"]!=sha(dataset/"cache_qa.json") or readiness["eligible_training_objects_sha256"]!=sha(manifest):
        raise RuntimeError("Dataset readiness fingerprints disagree")
    if len(train)!=33 or len(validation)!=9:raise ValueError("Broad protocol requires 33 train and all 9 validation objects")
    if len(set(train))!=33 or set(train)-set(split["train"]):raise ValueError("Training split mismatch")
    if set(validation)!=set(split["validation"]) or set(train)&set(validation):raise ValueError("Validation split mismatch")
    for name in train+validation:
        if not (dataset/name/"manifest.json").is_file():raise FileNotFoundError(name)
    for rel in SOURCES:
        if not (ROOT/rel).is_file():raise FileNotFoundError(rel)
    out.mkdir(parents=True)
    (out/"logs").mkdir();provenance=out/"provenance";provenance.mkdir()
    frozen={}
    for rel in SOURCES:
        dst=provenance/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,dst);frozen[rel]=sha(ROOT/rel)
    shutil.copy2(manifest,provenance/"eligible_training_objects.json")
    write(provenance/"source_hashes.json",frozen)
    write(out/"protocol.json",{"dataset":str(dataset),"manifest":str(manifest),"manifest_sha256":sha(manifest),
        "train":train,"validation":validation,"pilot_validation":split["pilot_validation"],"reserved_test_evaluated":False,
        "seeds":SEEDS,"screen_steps":[16500,33000],"confirmation_steps":66000,"variants":VARIANTS,
        "condition":"multiview","patch_fusion":"joint","block_updates":4,"sources":4,"patches_per_update":2,
        "promotion":"Always M0 plus lowest 33000-step validation object-macro LPIPS two of MQ/MB/MQB; exact ties MAE, point MAE, parameter count",
        "test_scope":"Prospective validation on historically used full54; not a pristine external test",
        "validation_labels":"Read only after static input-only predictions have been saved",
        "metric_cameras":"All images retained; geometry-QA accepted cameras only in within-object main means; Spritz views4/5 excluded",
        "dataset_control_sha256":{rel:sha(dataset/rel) for rel in ["frozen_manifest.json","cache_qa.json","eligible_training_objects.json"]},
        "created_unix":time.time()})
    import torch
    from models.surface_detail.restorer import SurfaceDetailRestorer
    torch.set_num_threads(4)
    init_qa={}
    for seed in SEEDS:
        states={};models={}
        for name,(fusion,backbone) in VARIANTS.items():
            torch.manual_seed(seed)
            model=SurfaceDetailRestorer(decoder_channels=(64,128,256,384),residual_max=.5,fusion_mode=fusion,backbone=backbone)
            state=model.state_dict()
            if name!="M0":
                # Only semantically shared, identically named and shaped layers.
                shared=states["M0"] if backbone=="unet" else states.get("MB",states["M0"])
                for key,value in shared.items():
                    if key in state and state[key].shape==value.shape:state[key]=value.clone()
                if name=="MQB":
                    for key,value in states["MQ"].items():
                        if key.startswith("quality_") and key in state and state[key].shape==value.shape:state[key]=value.clone()
                model.load_state_dict(state)
            states[name]={k:v.detach().clone() for k,v in model.state_dict().items()};models[name]=model
            path=out/"initial_states"/str(seed)/(name+".pt");path.parent.mkdir(parents=True,exist_ok=True)
            torch.save({"model":states[name],"model_config":model.configuration(),"seed":seed,"variant":name,"trained":False},path)
        checks={}
        for a,b in [("M0","MQ"),("MB","MQB")]:
            common=[k for k in states[a] if k in states[b] and states[a][k].shape==states[b][k].shape]
            assert all(torch.equal(states[a][k],states[b][k]) for k in common)
            checks[a+"_"+b]={"common_tensors":len(common),"exact":True}
        source_keys=[k for k in states["M0"] if k.startswith("source_encoder.")]
        assert all(torch.equal(states["M0"][k],states[n][k]) for n in VARIANTS for k in source_keys)
        counts={n:sum(p.numel() for p in m.parameters()) for n,m in models.items()}
        assert all(.9<=count/counts["M0"]<=1.1 for count in counts.values()),counts
        init_qa[str(seed)]={"common_layer_checks":checks,"source_encoder_exact_all_four":True,"parameters":counts,
            "configurations":{n:m.configuration() for n,m in models.items()},
            "initial_state_sha256":{n:sha(out/"initial_states"/str(seed)/(n+".pt")) for n in VARIANTS}}
    write(out/"qa/initialization.json",init_qa)
    write(out/"execution.json",{"runs":[],"complete":False})
    print(json.dumps({"prepared":str(out),"train":len(train),"validation":len(validation),"init_qa":init_qa[str(SEEDS[0])]},ensure_ascii=False),flush=True)


def command_run(out,label,cmd):
    check_sources(out)
    execution=json.loads((out/"execution.json").read_text())
    if any(r["label"]==label for r in execution["runs"]):
        raise RuntimeError("Execution label already attempted; inspect and explicitly recover: "+label)
    log_path=out/"logs"/(label+".log")
    row={"label":label,"command":cmd,"started_unix":time.time(),"status":"running","log":str(log_path)}
    execution["runs"].append(row);write(out/"execution.json",execution)
    print(json.dumps({"started":label,"log":str(log_path)}),flush=True)
    with log_path.open("w") as log:
        proc=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    row.update(returncode=proc.returncode,elapsed_seconds=time.time()-row["started_unix"],status="completed" if proc.returncode==0 else "failed")
    write(out/"execution.json",execution)
    print(json.dumps(row),flush=True)
    if proc.returncode:raise RuntimeError("Failed "+label+"; see "+str(log_path))
    check_sources(out)


def train_command(out,protocol,variant,seed,steps,dest,*,resume=None,profile=False):
    fusion,backbone=VARIANTS[variant]
    snapshots=[] if profile else [16500,33000]+([66000] if steps==66000 else [])
    cmd=[sys.executable,str(ROOT/"scripts/train_surface_detail_study.py"),"--dataset",protocol["dataset"],"--out",str(dest),
        "--train-objects",*protocol["train"],"--eval-objects",*protocol["validation"],"--steps",str(steps),
        "--snapshot-steps",*map(str,snapshots),"--skip-final-evaluation","--fusion","joint","--condition","multiview",
        "--source-fusion",fusion,"--backbone",backbone,"--initial-state",str(out/"initial_states"/str(seed)/(variant+".pt")),
        "--accepted-eval-views-only","--point-weight","0.2","--overlap-weight","0","--seed",str(seed),"--lr","0.0002","--block-updates","4",
        "--log-every","25" if profile else "500","--checkpoint-every","100" if profile else "1000","--preload-train-cache"]
    if resume:cmd.extend(["--resume",str(resume)])
    return cmd


def evaluate(out,protocol,variant,step,base,label_prefix,*,all_train=False,render=True):
    checkpoint=base/"training"/f"checkpoint_step_{step:06d}.pt"
    dest=base/f"step_{step:06d}"
    objects=protocol["validation"]+(protocol["train"] if all_train else [])
    command_run(out,label_prefix+"_evaluate",[sys.executable,str(ROOT/"scripts/evaluate_surface_detail_study_checkpoint.py"),
        "--checkpoint",str(checkpoint),"--expected-step",str(step),"--dataset",protocol["dataset"],"--objects",*objects,"--out",str(dest)])
    if render:
        command_run(out,label_prefix+"_render",[sys.executable,str(ROOT/"scripts/render_surface_detail_results.py"),
            "--dataset-root",protocol["dataset"],"--run-root",str(dest),"--objects",*protocol["validation"],
            "--visual-protocol",str(ROOT/"docs/experiments/surface_detail_broad_visual_protocol_v1.json")])


def promote(out,protocol):
    ranking=[]
    for name in ["MQ","MB","MQB"]:
        summary=json.loads((out/name/"step_033000/summary.json").read_text())
        group=summary["groups"]["unseen_object_validation"]
        if set(group["objects"])!=set(protocol["validation"]):raise ValueError("Incomplete validation in promotion")
        points=[]
        for obj in protocol["validation"]:
            m=json.loads((out/name/"step_033000"/obj/"evaluation/metrics.json").read_text());points.append(m["point_mae_restored"])
        nparam=json.loads((out/name/"training/resolved_run.json").read_text())["parameters"]
        ranking.append({"variant":name,"lpips":group["restored_lpips_crop"],"mae":group["restored_mae"],"point_mae":sum(points)/len(points),"parameters":nparam})
    ranking.sort(key=lambda x:(x["lpips"],x["mae"],x["point_mae"],x["parameters"]))
    selected=["M0"]+[r["variant"] for r in ranking[:2]]
    result={"rule":protocol["promotion"],"ranking":ranking,"selected":selected,"test_accessed":False,"method_acceptance":False}
    write(out/"promotion.json",result);print(json.dumps(result),flush=True)
    return selected


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"output/12_surface_detail_v1/broad_architecture_v1")
    p.add_argument("--dataset",type=Path,default=ROOT/"datasets/surface_detail_v1_broad_v1")
    p.add_argument("--manifest",type=Path)
    p.add_argument("--phase",choices=["prepare","profile","screen","promote","extend","confirm"],required=True)
    p.add_argument("--variants",nargs="+",choices=list(VARIANTS),default=list(VARIANTS))
    a=p.parse_args();a.out=a.out.absolute();a.dataset=a.dataset.absolute()
    if a.phase=="prepare":prepare(a.out,a.dataset,a.manifest or a.dataset/"eligible_training_objects.json");return
    check_sources(a.out);protocol=json.loads((a.out/"protocol.json").read_text())
    if a.phase=="profile":
        for name in a.variants:
            command_run(a.out,"profile_"+name,train_command(a.out,protocol,name,SEEDS[0],120,a.out/"profiling"/name,profile=True))
    elif a.phase=="screen":
        for name in a.variants:
            base=a.out/name
            command_run(a.out,"screen_"+name,train_command(a.out,protocol,name,SEEDS[0],33000,base/"training"))
            for step in [16500,33000]:evaluate(a.out,protocol,name,step,base,f"{name}_{step:06d}",all_train=step==33000)
    elif a.phase=="promote":promote(a.out,protocol)
    elif a.phase in ["extend","confirm"]:
        selected=json.loads((a.out/"promotion.json").read_text())["selected"]
        for seed in ([SEEDS[0]] if a.phase=="extend" else SEEDS[1:]):
            for name in selected:
                base=a.out/name if seed==SEEDS[0] else a.out/"seeds"/str(seed)/name
                resume=base/"training/checkpoint_step_033000.pt" if seed==SEEDS[0] else None
                if resume:
                    previous=base/"training_stage_033000_metadata"
                    previous.mkdir(exist_ok=False)
                    for filename in ["resolved_run.json","runtime.json","sampling_schedule.json","training_data_qa.json","metrics.json"]:
                        shutil.copy2(base/"training"/filename,previous/filename)
                    write(previous/"hashes.json",{q.name:sha(q) for q in previous.iterdir() if q.is_file()})
                label=f"{name}_{seed}_66000"
                command_run(a.out,label+"_train",train_command(a.out,protocol,name,seed,66000,base/"training",resume=resume))
                evaluate(a.out,protocol,name,66000,base,label,all_train=seed==SEEDS[0],render=seed==SEEDS[0])


if __name__=="__main__":main()
