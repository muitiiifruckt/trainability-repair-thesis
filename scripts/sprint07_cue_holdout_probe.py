"""Freeze holdout repairs using pilot fits and matched-data cue probes."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from causal_trainability.ppo_minatar import seed_of
from causal_trainability.telemetry import code_revision, config_hash, record_artifact
from scripts import sprint07_cue_body_reset as pilot
from scripts import sprint07_cue_holdout_sources as source

age, runner, cue = source.age, source.runner, source.age.cue
read, digest, fingerprint, atomic_json = source.read, source.digest, source.fingerprint, source.atomic_json
REVERSAL = source.prior
ROOT = source.ROOT
OUT = ROOT / "runs/causal-trainability/sprint07_cue_retention_holdout_v1"
PILOT = ROOT / "research/results/sprint07-cue-body-reset"
SEEDS, HISTORIES = source.SEEDS, source.HISTORIES
TECH, REPEATS = pilot.TECH, pilot.REPEATS
CELLS = ("fresh", *HISTORIES)
GOAL, FLOOR, RIDGE, MARGIN = "reversed", .85, 4., .02
CHEAP = ("startup", "adam_body", "gain8")
FEATURES = (*CHEAP, "deficit32", "gain32")
CONTROLS = ROOT / "notes/sprint07_cue_retention_holdout_controls.md"


@lru_cache(maxsize=1)
def contract():
    paths = dict(script=__file__, source=source.__file__, protocol=source.PROTOCOL, controls=CONTROLS, pilot=pilot.__file__,
                 reversal=REVERSAL.__file__, age=age.__file__, environment=cue.__file__, targets=cue.targets.__file__,
                 fixed=cue.fixed.__file__, stream=runner.__file__, sources=source.OUT / "sources.json",
                 source_manifest=source.OUT / "dependency_manifest.json", pilot_manifest=PILOT / "manifest.json",
                 pilot_retention=PILOT / "old_head_compatibility.json", pilot_cross=pilot.PRIOR / "manifest.json")
    return dict(files={k:digest(v) for k,v in paths.items()},revision=code_revision(),seeds=list(SEEDS),
                repeats=list(REPEATS),histories=list(HISTORIES),floor=FLOOR,ridge=RIDGE,margin=MARGIN,
                features=list(FEATURES),goal=GOAL)


def body_adam(saved, cfg):
    state=saved["optimizer"]
    group,=state["param_groups"]
    result,count=0.,0
    for (name,value),idx in zip(saved["model"].items(),group["params"],strict=True):
        if not name.startswith(("conv.","fc.")):
            continue
        slot=state["state"][idx]
        m,v=slot["exp_avg"].double(),slot["exp_avg_sq"].double()
        assert m.shape==v.shape==value.shape
        step=int(slot["step"])
        beta1,beta2=group["betas"]
        m=m/(1-beta1**step)
        v=v/(1-beta2**step)
        result+=float((m.abs()/(v.sqrt()+cfg["adam_eps"])).sum())
        count+=m.numel()
    assert count
    return result/count


def features(startup, adam, scores, fresh):
    gain8=scores["8"]["interaction"]-scores["0"]["interaction"]
    gain32=scores["32"]["interaction"]-scores["0"]["interaction"]
    deficit32=fresh["32"]["interaction"]-fresh["0"]["interaction"]-gain32
    return dict(startup=startup,adam_body=adam,gain8=gain8,deficit32=deficit32,gain32=gain32)


def verify(folder, row):
    assert row["identity"]==contract() and config_hash(row["config"])==row["config_sha256"]
    assert digest(folder/"inputs.pt")==row["inputs_sha256"]
    if row["logging"]:
        path=folder/"artifacts.jsonl"
        assert digest(path)==row["index_sha256"]
        files={x["path"]:x["sha256"] for x in map(json.loads,path.read_text(encoding="utf-8").splitlines())}
        assert {"inputs.pt",runner.SNAPSHOTS,"telemetry/actor_probe.jsonl"}<=files.keys()
        assert all(digest(folder/p)==h for p,h in files.items())
        log=list(map(json.loads,(folder/"telemetry/actor_probe.jsonl").read_text(encoding="utf-8").splitlines()))
        for name in CELLS:
            trace=[item for item in log if item["run_id"]==name]
            assert tuple(x["update"] for x in trace)==cue.POINTS
            assert all({k for k,v in x["layers"].items() if "adam_step" in v}=={"conv","fc"} for x in trace[1:])


def probe(job, seed, repeat, logging, technical):
    states,orig=REVERSAL.sources(seed,True) if technical else source.source_pair(seed)
    shas={h:orig[h]["final_sha256"] for h in HISTORIES}
    expected=dict(seed=seed,repeat=repeat,logging=logging,technical=technical,source_sha256=shas)
    if (job/"done.json").exists():
        folder,row=age.source_path(job)
        assert all(row[k]==v for k,v in expected.items())
        verify(folder,row)
        return row
    folder=job/f"attempt_{len(list(job.glob('attempt_*'))):03d}"
    folder.mkdir(parents=True)
    rng=torch.get_rng_state().clone()
    cfg=dict(cue.CFG,seed=seed)
    ecfg=dict(cfg,num_steps=1024,total_steps=8192)
    theta0=states["native"]["theta0"]
    ns=("s07-cue-retention-probe",seed,repeat)
    seeds=[{k:seed_of(*ns,i,k) for k in ("environment","cue","policy","shuffle")} for i in range(5)]
    order=seed_of(*ns,"minibatch")
    raw=[cue.collect(cfg if i<4 else ecfg,folder,theta0,s) for i,s in enumerate(seeds)]
    batches=[REVERSAL.reverse(batch,cfg) for batch in raw]
    hashes=[fingerprint(b) for b in batches]
    torch.save(dict(theta0=theta0,batches=batches),folder/"inputs.pt")
    record_artifact(folder,folder/"inputs.pt","common_stream_and_theta0")
    head=cue.fixed.heads(theta0,seed)["initial"]
    start=perf_counter()
    log=cue.fixed.Logger(folder,cfg) if logging else None
    cells={}
    for name in CELLS:
        weights=theta0 if name=="fresh" else states[name]["model"]
        cell=cue.cell("visible",folder,cfg,weights,head,batches,seeds,order,age.NamedLogger(log,name) if log else None)
        cell["scores"]={p:REVERSAL.orient(v,GOAL) for p,v in cell["scores"].items()}
        cells[name]=cell
    if log:
        log.close()
    seconds=perf_counter()-start
    for h in HISTORIES:
        assert cells[h]["scores"]["0"]==cells["fresh"]["scores"]["0"] and cells[h]["generator"]==cells["fresh"]["generator"]
    features_by_history={}
    start_model=runner.base.learner(cfg,folder,theta0).model
    for h in HISTORIES:
        start_model.load_state_dict(states[h]["model"])
        startup=REVERSAL.orient(cue.score(start_model,batches[-1]["obs"],False),GOAL)["interaction"]
        adam=body_adam(states[h],orig[h]["config"])
        features_by_history[h]=features(startup,adam,cells[h]["scores"],cells["fresh"]["scores"])
    assert torch.equal(torch.get_rng_state(),rng) and [fingerprint(b) for b in batches]==hashes
    row=dict(**expected,identity=contract(),config=cfg,config_sha256=config_hash(cfg),seeds=seeds,order=order,
             features=features_by_history,cells=cells,batch_hashes=hashes,inputs_sha256=digest(folder/"inputs.pt"),
             index_sha256=digest(folder/"artifacts.jsonl") if logging else None,seconds=seconds)
    verify(folder,row)
    atomic_json(folder/"result.json",row)
    atomic_json(job/"done.json",dict(attempt=folder.name,sha256=digest(folder/"result.json")))
    print("HOLDOUT_PROBE",seed,repeat,technical,round(seconds,2),flush=True)
    return row


def calibrate(pool):
    root=OUT/"probe_calibration"
    trial=root/f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    age.launch(pool,[(trial/"warm"/f"s{s}",s,0,i==0,True) for i,s in enumerate(TECH)],probe)
    samples=[]
    for r in REPEATS:
        flags=(not r,bool(r))
        a,b=(age.launch(pool,[(trial/f"r{r}"/p/f"s{s}",s,r,on,True) for s,on in zip(TECH,mask,strict=True)],probe)
             for p,mask in (("a",flags),("b",flags[::-1])))
        keys=("source_sha256","config","seeds","order","batch_hashes","cells","features")
        samples.extend(age.timing(x,y,keys) for x,y in zip(a,b,strict=True))
    passed=age.passes(samples)
    atomic_json(root/"summary.json",dict(identity=contract(),attempt=trial.name,passed=passed,samples=samples))
    print("PROBE_GATE",passed,flush=True)
    return passed


def constrained(new, old, source_rate, floor):
    assert source_rate>=0 and old>=0 and 0<=new<=1
    return new if old>=floor*source_rate else 0.


def pilot_cases():
    manifest=read(PILOT/"manifest.json")
    for n in ("summary.json","rules.json"):
        assert digest(PILOT/n) in {manifest["files"][n],manifest["git_lf_files"][n]}
    retention=read(PILOT/"old_head_compatibility.json")
    assert retention["exploratory"] and retention["live_summary_sha256"]==manifest["files"]["summary.json"]
    training={(r["seed"],r["repeat"],r["arm"]):r for r in read(PILOT/"summary.json")["rows"]}
    old={(r["seed"],r["repeat"]):r["histories"] for r in retention["rows"]}
    original={ (r["seed"],r["history"]):r["startup"] for r in read(PILOT/"rules.json")["cases"]}
    cross=pilot.archived_cross()
    cases=[]
    for s in pilot.SEEDS:
        _,states,_=pilot.sources(s,False)
        for h in HISTORIES:
            saved,row=states[h]
            f=[features(original[s,h],body_adam(saved,row["config"]),cross[s,r]["cells"][GOAL][h]["scores"],
                        cross[s,r]["fresh"][GOAL]) for r in REPEATS]
            baseline=mean(old[s,r][h]["source"]["rate"] for r in REPEATS)
            values={a:constrained(mean(training[s,r,h if a=="keep" else "reset"]["auc"] for r in REPEATS),
                                  mean(old[s,r][h][a]["rate"] for r in REPEATS),baseline,FLOOR) for a in ("keep","reset")}
            cases.append(dict(seed=s,history=h,features={k:mean(x[k] for x in f) for k in FEATURES},
                              score=values,delta=values["reset"]-values["keep"]))
    return cases


def fit(cases, keys):
    by_history={h:[c for c in cases if c["history"]==h] for h in HISTORIES}
    center={h:{k:mean(c["features"][k] for c in group) for k in keys} for h,group in by_history.items()}
    response={h:mean(c["delta"] for c in group) for h,group in by_history.items()}
    x=np.array([[c["features"][k]-center[c["history"]][k] for k in keys] for c in cases],dtype=np.float64)
    scale=np.sqrt(np.mean(x*x,axis=0))
    keep=scale>0
    x=x[:,keep]/scale[keep]
    y=np.array([c["delta"]-response[c["history"]] for c in cases],dtype=np.float64)
    beta=np.linalg.solve(x.T@x+RIDGE*np.eye(x.shape[1]),x.T@y)
    return dict(center=center,response=response,scale={k:float(v) for k,v in zip(keys,scale,strict=True) if v>0},
                coefficient={k:float(v) for k,v in zip(np.asarray(keys)[keep],beta,strict=True)})


def predict(model, h, f):
    return model["response"][h]+sum(v*(f[k]-model["center"][h][k])/model["scale"][k]
                                    for k,v in model["coefficient"].items())


def book(rows):
    pilot_rows=pilot_cases()
    specs=dict(cheap=CHEAP,diagnostic=(*CHEAP,"deficit32"),same_horizon=(*CHEAP,"gain32"),
               diagnostic_matched=FEATURES)
    models={name:fit(pilot_rows,keys) for name,keys in specs.items()}
    outcomes={(r["seed"],r["repeat"]):r for r in rows}
    assert len(rows)==len(outcomes)==len(SEEDS)*len(REPEATS)
    cases=[]
    for s in SEEDS:
        for h in HISTORIES:
            f={k:mean(outcomes[s,r]["features"][h][k] for r in REPEATS) for k in FEATURES}
            forecasts={n:predict(m,h,f) for n,m in models.items()}
            actions={n:"reset" if p>0 else "keep" for n,p in forecasts.items()}
            default="reset" if models["cheap"]["response"][h]>0 else "keep"
            cases.append(dict(seed=s,history=h,features=f,forecast=forecasts,actions=dict(actions,history_only=default)))
    return dict(identity=contract(),train_cases=pilot_rows,models=models,cases=cases,
                disagreements=sum(c["actions"]["cheap"]!=c["actions"]["diagnostic"] for c in cases),
                same_horizon_disagreements=sum(c["actions"]["same_horizon"]!=c["actions"]["diagnostic_matched"] for c in cases))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("calibrate","diagnose"))
    args=p.parse_args()
    runner.worker_init()
    path=OUT/"probe_dependency_manifest.json"
    if not path.exists():
        atomic_json(path,contract())
    assert read(path)==contract()
    with ProcessPoolExecutor(max_workers=2,initializer=runner.worker_init) as pool:
        if args.phase=="calibrate":
            if not calibrate(pool):
                raise SystemExit(1)
            return
        gate_path=OUT/"probe_calibration/summary.json"
        gate=read(gate_path)
        assert gate["identity"]==contract() and gate["passed"] and age.passes(gate["samples"])
        tasks=[(OUT/"probes"/f"s{s}/r{r}",s,r,True,False) for s in SEEDS for r in REPEATS]
        rows=age.launch(pool,tasks,probe)
        path=OUT/"probe_summary.json"
        atomic_json(path,dict(identity=contract(),gate_sha256=digest(gate_path),rows=rows))
        plan=dict(book(rows),probe_sha256=digest(path))
        path=OUT/"decisions_before_live.json"
        if not path.exists():
            atomic_json(path,plan)
        assert read(path)==plan
        print("FROZEN_HOLDOUT_DECISIONS",plan["disagreements"],digest(path),flush=True)


if __name__=="__main__":
    main()
