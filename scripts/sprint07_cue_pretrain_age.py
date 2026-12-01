"""Test midpoint pretraining snapshots on the existing matched cue diagnostics."""

import argparse
import io
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean, stdev
from time import perf_counter

import torch

from causal_trainability.telemetry import code_revision, config_hash, record_artifact
from scripts import sprint07_cue_history_cross as cross
from scripts import sprint07_cue_holdout_live as holdout

age,cue,runner,reversal=cross.age,cross.cue,cross.runner,cross.reversal
read,digest,atomic_json,fingerprint=age.read,age.digest,age.atomic_json,age.fingerprint
OUT=age.ROOT/"runs/causal-trainability/sprint07_cue_pretrain_age_v1"
PROTOCOL=age.ROOT/"notes/sprint07_cue_pretrain_age.md"
PUBLISHED=age.ROOT/"research/results"
ARCHIVES={name:PUBLISHED/name/"manifest.json" for name in ("sprint07-cue-history-cross","sprint07-cue-retention-holdout")}
GOAL,TECH,REPEATS,HISTORIES="reversed",cross.TECH,cross.REPEATS,cross.HISTORIES
COHORTS={"600":cross.SEEDS,"700":holdout.SEEDS}


@lru_cache(maxsize=1)
def contract():
    paths=dict(protocol=PROTOCOL,script=__file__,cross=cross.__file__,holdout=holdout.__file__,
               age=age.__file__,cue=cue.__file__,fixed=cue.fixed.__file__,targets=cue.targets.__file__,
               stream=runner.__file__,reversal=reversal.__file__,holdout_probe=holdout.probe.__file__,
               reversal_manifest=cross.archive.PUBLISHED/"manifest.json",**ARCHIVES)
    return dict(files={k:digest(v) for k,v in paths.items()},revision=code_revision(),
                cohorts={k:list(v) for k,v in COHORTS.items()},repeats=list(REPEATS),ages=[0,262144,524288],goal=GOAL)


@lru_cache(maxsize=1)
def archived_rows():
    left=read(ARCHIVES["sprint07-cue-history-cross"])
    right=read(ARCHIVES["sprint07-cue-retention-holdout"])
    paths=(cross.OUT/"summary.json",holdout.OUT/"probe_summary.json")
    assert digest(paths[0])==left["files"]["summary.json"] and digest(paths[1])==right["files"]["probes.json"]
    return {(q["seed"],q["repeat"]):q for p in paths for q in read(p)["rows"]}


def source_paths(seed,technical):
    if technical:
        gate,_=reversal.training_gate()
        phase="a" if seed==TECH[0] else "b"
        root=age.OUT/"calibration"/gate["attempt"]
        return {h:root/h/"r0"/phase/f"s{seed}"/h for h in HISTORIES}
    root=reversal.OUT if seed in COHORTS["600"] else holdout.source.OUT
    return {h:root/"sources"/f"s{seed}"/h for h in HISTORIES}


def midpoint(seed,technical,expected,theta0):
    models,hashes={},{}
    for h,job in source_paths(seed,technical).items():
        folder,row=age.source_path(job)
        assert row["final_sha256"]==expected[h] and row["initial"]==fingerprint(theta0)
        point=row["steps"]//2048
        assert row["steps"]==(age.CAL if technical else age.TRAIN)
        index=folder/"artifacts.jsonl"
        assert digest(index)==row["artifacts_sha256"]
        files={q["path"]:q["sha256"] for q in map(json.loads,index.read_text(encoding="utf-8").splitlines())}
        path=f"snapshots/{h}_u{point}.pt"
        assert digest(folder/path)==files[path]
        saved=torch.load(folder/path,weights_only=True,map_location="cpu")
        assert saved["update"]==point and all(int(state["step"])>0 for state in saved["optimizer"]["state"].values())
        models[h]=saved["model"]
        hashes[h]=files[path]
    return models,hashes


def inputs(seed,repeat,technical):
    if technical or seed in COHORTS["600"]:
        path,row=cross.archived(seed,repeat,technical)
        raw=torch.load(path,weights_only=True,map_location="cpu")
        batches=[reversal.reverse(q,row["config"]) for q in raw["batches"]]
        hashes=row["batch_hashes"][GOAL]
        if technical:
            fresh=row["cells"][GOAL]["fresh"]["scores"]
            mature={"useful":row["cells"][GOAL]["aged"]["scores"]}
        else:
            old=archived_rows()[seed,repeat]
            assert old["inputs_sha256"]==row["inputs_sha256"] and old["source_sha256"]==row["source_sha256"]
            fresh=old["fresh"][GOAL]
            mature={h:old["cells"][GOAL][h]["scores"] for h in HISTORIES}
    else:
        folder,row=age.source_path(holdout.OUT/"probes"/f"s{seed}/r{repeat}")
        assert row==archived_rows()[seed,repeat]
        path=folder/"inputs.pt"
        assert digest(path)==row["inputs_sha256"]
        raw=torch.load(path,weights_only=True,map_location="cpu")
        batches=raw["batches"]
        hashes=row["batch_hashes"]
        fresh=row["cells"]["fresh"]["scores"]
        mature={h:row["cells"][h]["scores"] for h in HISTORIES}
    assert [fingerprint(b) for b in batches]==hashes
    return row,raw["theta0"],batches,fresh,mature


def verify(folder,row,theta0,heldout,head):
    assert row["identity"]==contract() and config_hash(row["config"])==row["config_sha256"]
    if not row["logging"]:
        return
    path=folder/"artifacts.jsonl"
    assert digest(path)==row["index_sha256"]
    files={q["path"]:q["sha256"] for q in map(json.loads,path.read_text(encoding="utf-8").splitlines())}
    assert {runner.SNAPSHOTS,"theta0.pt","telemetry/actor_probe.jsonl"}<=files.keys()
    assert all(digest(folder/p)==sha for p,sha in files.items())
    log=list(map(json.loads,(folder/"telemetry/actor_probe.jsonl").read_text(encoding="utf-8").splitlines()))
    view=memoryview((folder/runner.SNAPSHOTS).read_bytes())
    agent=cue.fixed.initialize(folder,row["config"],theta0,head,row["order"])
    for h in HISTORIES:
        n=int.from_bytes(view[:8],"little")
        assert 0<n<=len(view)-8
        snaps=torch.load(io.BytesIO(view[8:n+8]),weights_only=True,map_location="cpu")
        view=view[n+8:]
        assert [x["update"] for x in log if x["run_id"]==h]==list(cue.POINTS)
        assert all({k for k,v in x["layers"].items() if "adam_step" in v}=={"conv","fc"}
                   for x in log if x["run_id"]==h and x["update"]>0)
        for i in cue.POINTS:
            state=snaps[f"{h}_u{i}"]
            assert len(state["optimizer"]["state"])==(4 if i else 0)
            agent.model.load_state_dict(state["model"])
            score=cue.score(agent.model,heldout["obs"],False)
            score["loss"]=runner.evaluate(agent.model,heldout,row["config"])
            assert reversal.orient(score,GOAL)==row["midpoint"][h]["scores"][str(i)]
        assert fingerprint({k:state[k] for k in ("model","optimizer")})==row["midpoint"][h]["state"]
    assert not view and len(log)==len(HISTORIES)*len(cue.POINTS)


def run(job,seed,repeat,logging,technical):
    prior,theta0,batches,fresh,mature=inputs(seed,repeat,technical)
    models,hashes=midpoint(seed,technical,prior["source_sha256"],theta0)
    cfg,seeds,order=(prior[k] for k in ("config","seeds","order"))
    head=cue.fixed.heads(theta0,seed)["initial"]
    words=dict(seed=seed,repeat=repeat,logging=logging,technical=technical,config=cfg,config_sha256=config_hash(cfg),
               seeds=seeds,order=order,source_sha256=prior["source_sha256"],midpoint_sha256=hashes,
               stream_sha256=prior["inputs_sha256"],batch_hashes=[fingerprint(b) for b in batches])
    if (job/"done.json").exists():
        folder,row=age.source_path(job)
        assert all(row[k]==v for k,v in words.items())
        verify(folder,row,theta0,batches[-1],head)
        return row
    folder=job/f"attempt_{len(list(job.glob('attempt_*'))):03d}"
    folder.mkdir(parents=True)
    rng=torch.get_rng_state().clone()
    start=perf_counter()
    log=cue.fixed.Logger(folder,cfg) if logging else None
    cells={}
    for h in HISTORIES:
        cell=cue.cell("visible",folder,cfg,models[h],head,batches,seeds,order,age.NamedLogger(log,h) if log else None)
        cell["scores"]={p:reversal.orient(v,GOAL) for p,v in cell["scores"].items()}
        assert cell["scores"]["0"]==fresh["0"]
        cells[h]=cell
    if log:
        torch.save(theta0,folder/"theta0.pt")
        record_artifact(folder,folder/"theta0.pt","theta0")
        log.close()
    elapsed=perf_counter()-start
    assert torch.equal(torch.get_rng_state(),rng) and [fingerprint(b) for b in batches]==words["batch_hashes"]
    row=dict(**words,identity=contract(),seconds=elapsed,midpoint=cells,fresh=fresh,mature=mature,
             index_sha256=digest(folder/"artifacts.jsonl") if logging else None)
    verify(folder,row,theta0,batches[-1],head)
    atomic_json(folder/"result.json",row)
    atomic_json(job/"done.json",dict(attempt=folder.name,sha256=digest(folder/"result.json")))
    print("PRETRAIN_AGE",seed,repeat,technical,round(elapsed,2),flush=True)
    return row


def calibrate(pool):
    root=OUT/"calibration"
    trial=root/f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    age.launch(pool,[(trial/"warm"/f"s{s}",s,0,i==0,True) for i,s in enumerate(TECH)],run)
    times=[]
    for r in REPEATS:
        flags=(not r,bool(r))
        a,b=(age.launch(pool,[(trial/f"r{r}"/phase/f"s{s}",s,r,on,True) for s,on in zip(TECH,mask,strict=True)],run)
             for phase,mask in (("a",flags),("b",flags[::-1])))
        keys=("config","batch_hashes","seeds","order","midpoint_sha256","midpoint","fresh","mature")
        times.extend(age.timing(x,y,keys) for x,y in zip(a,b,strict=True))
    passed=age.passes(times)
    atomic_json(root/"summary.json",dict(identity=contract(),attempt=trial.name,passed=passed,samples=times))
    print("GATE",passed,flush=True)
    return passed


def summarize(rows):
    data={(q["seed"],q["repeat"]):q for q in rows}
    assert len(data)==len(rows)==sum(len(v) for v in COHORTS.values())*len(REPEATS)
    def estimate(seeds,contrast):
        values=[mean(contrast(data[s,r]) for r in REPEATS) for s in seeds]
        m=mean(values)
        width=2.570581835636314*stdev(values)/len(values)**.5
        return dict(mean=m,ci95=[m-width,m+width],per_history=values,positive=sum(v>0 for v in values))
    def deficit(q,h,stage):
        curve=q["midpoint"][h]["scores"] if stage=="mid" else q["mature"][h]
        return q["fresh"]["32"]["interaction"]-curve["32"]["interaction"]
    out={}
    for name,seeds in COHORTS.items():
        out[name]={h:dict(mid=estimate(seeds,lambda q:deficit(q,h,"mid")),
                          end=estimate(seeds,lambda q:deficit(q,h,"end")),
                          extra=estimate(seeds,lambda q:deficit(q,h,"end")-deficit(q,h,"mid"))) for h in HISTORIES}
        out[name]["history_gap"]={k:estimate(seeds,lambda q:deficit(q,"native",k)-deficit(q,"useful",k)) for k in ("mid","end")}
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("calibrate","science"))
    args=p.parse_args()
    runner.worker_init()
    path=OUT/"dependency_manifest.json"
    if not path.exists():
        atomic_json(path,contract())
    assert read(path)==contract()
    with ProcessPoolExecutor(max_workers=2,initializer=runner.worker_init) as pool:
        if args.phase=="calibrate":
            if not calibrate(pool):
                raise SystemExit(1)
            return
        gate_path=OUT/"calibration/summary.json"
        gate=read(gate_path)
        assert gate["identity"]==contract() and gate["passed"] and age.passes(gate["samples"])
        all_seeds=[s for seeds in COHORTS.values() for s in seeds]
        tasks=[(OUT/"science"/f"s{s}/r{r}",s,r,True,False) for s in all_seeds for r in REPEATS]
        rows=age.launch(pool,tasks,run)
        contrasts=summarize(rows)
        atomic_json(OUT/"summary.json",dict(identity=contract(),calibration_sha256=digest(gate_path),rows=rows,contrasts=contrasts))
        print("PRETRAIN_AGE_RESULT",json.dumps(contrasts),flush=True)


if __name__=="__main__":
    main()
