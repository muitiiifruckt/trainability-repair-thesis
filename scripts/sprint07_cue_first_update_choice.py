"""Study the first common PPO update as a predictor of repair and retention."""

import argparse
import json
import math
from functools import lru_cache
from itertools import combinations
from statistics import mean, median, stdev
from time import perf_counter

import torch

from causal_trainability import hybrids
from causal_trainability.telemetry import Telemetry, TelemetryStore, _Writer, code_revision, config_hash, record_artifact
from scripts import sprint07_cue_pretrain_age as inputs

hold,pilot=inputs.holdout,inputs.holdout.pilot
age,cue,runner=inputs.age,inputs.cue,inputs.runner
read,digest,atomic_json,fingerprint=inputs.read,inputs.digest,inputs.atomic_json,inputs.fingerprint
ROOT=age.ROOT
OUT=ROOT/"runs/causal-trainability/sprint07_cue_first_update_choice_v3"
PROTOCOL=ROOT/"notes/sprint07_cue_first_update_choice.md"
PUBLISH=ROOT/"research/results/sprint07-cue-retention-holdout"
ARMS,HISTORIES,REPEATS,TECH=pilot.ARMS,pilot.HISTORIES,pilot.REPEATS,pilot.TECH
FLOOR=hold.probe.FLOOR
BASE=(*hold.probe.CHEAP,"gain32")
RISK=(*BASE,"kl_before","kl_after","keep_gain")
KEYS=(*RISK,"repair_gain")


@lru_cache(maxsize=1)
def archive():
    a=read(hold.probe.PILOT/"manifest.json")
    b=read(PUBLISH/"manifest.json")
    past,current=pilot.OUT/"summary.json",hold.OUT/"summary.json"
    decisions=hold.OUT/"decisions_before_live.json"
    assert all(digest(path)==manifest["files"][item] for path,manifest,item in
               ((past,a,"summary.json"),(current,b,"summary.json"),(decisions,b,"decisions_before_live.json")))
    by={(q["seed"],q["repeat"],q["arm"]):q for p in (past,current) for q in read(p)["rows"]}
    assert len(by)==(len(pilot.SEEDS)+len(hold.SEEDS))*len(REPEATS)*len(ARMS)
    return by,read(decisions),read(current)


@lru_cache(maxsize=1)
def contract():
    files=dict(script=__file__,protocol=PROTOCOL,inputs=inputs.__file__,holdout=hold.__file__,probe=hold.probe.__file__,
               pilot=pilot.__file__,cue=cue.__file__,reversal=inputs.reversal.__file__,age=age.__file__,
               pilot_manifest=hold.probe.PILOT/"manifest.json",heldout_manifest=PUBLISH/"manifest.json",
               technical=PUBLISH/"live_calibration.json",pilot_retention=hold.probe.PILOT/"old_head_compatibility.json")
    return dict(files={k:digest(v) for k,v in files.items()},revision=code_revision(),cohorts={k:list(v) for k,v in inputs.COHORTS.items()},
                repeats=list(REPEATS),arms=list(ARMS),features=list(KEYS),floor=FLOOR)


class ProbeTelemetryStore(TelemetryStore):
    """Reuse the verified campaign revision and share immutable anchor tensors."""

    def __init__(self, folder, revision):
        self.root,self.name=folder,"first_update"
        (folder/"telemetry").mkdir(parents=True,exist_ok=True)
        self.path="telemetry/first_update.jsonl"
        self.writer=_Writer(folder/self.path)
        self.writer.start()
        self.snapshots={}
        (folder/"revision.json").write_text(json.dumps(revision,indent=2),encoding="utf-8")

    def snapshot(self, run_id, update, model, optimizer):
        super().snapshot(run_id,update,model,optimizer)
        if update:
            old=self.snapshots[f"{run_id}_u0"]["model"]
            new=self.snapshots[f"{run_id}_u{update}"]["model"]
            for key,tensor in old.items():
                if key.startswith("anchor."):
                    assert torch.equal(new[key],tensor)
                    new[key]=tensor


def branch(seed,repeat,arm,technical):
    if technical:
        path=hold.OUT/"live_calibration/summary.json"
        assert digest(path)==read(PUBLISH/"manifest.json")["files"]["live_calibration.json"]
        gate=read(path)
        assert gate["passed"] and all(age.passes(x) for x in gate["groups"].values())
        job=path.parent/gate["attempt"]/arm/f"r{repeat}"/"a"/f"s{seed}"
    else:
        root=pilot.OUT if seed in pilot.SEEDS else hold.OUT
        job=root/"science"/f"s{seed}/r{repeat}"/arm
    folder,row=age.source_path(job)
    assert digest(folder/"checkpoints.jsonl")==row["checkpoints_sha256"]
    if technical:
        assert row["identity"]==gate["identity"] and row["technical"]
    else:
        assert row==archive()[0][seed,repeat,arm]
    checkpoint=hybrids.load(folder,"age0.00")
    assert fingerprint(checkpoint["rollout"])==row["first_rollout"] and not checkpoint["optimizer"]["state"]
    assert fingerprint(checkpoint["generator"])==row["first_rng"]
    return checkpoint,row,hybrids.checkpoint_row(folder,"age0.00")["sha256"]


def old_references(seed,technical):
    if technical or seed in pilot.SEEDS:
        _,pair,_=pilot.sources(seed,technical)
        states={h:pair[h][0] for h in HISTORIES}
    else:
        states,_=hold.source.source_pair(seed)
    refs={}
    for h,job in inputs.source_paths(seed,technical).items():
        folder,row=age.source_path(job)
        assert digest(folder/"checkpoints.jsonl")==row["checkpoints_sha256"]
        checkpoint=hybrids.load(folder,"age1.00")
        assert fingerprint(checkpoint["rollout"])==row["rollout"]
        refs[h]=dict(weights=states[h]["model"],obs=checkpoint["rollout"]["obs"],config=row["config"],
                     source_sha256=row["final_sha256"],checkpoint_sha256=hybrids.checkpoint_row(folder,"age1.00")["sha256"])
    return refs


def learner(folder,cfg):
    with torch.random.fork_rng(devices=[]):
        agent=pilot.live.PPO(cfg,folder)
    agent.model=pilot.UniformDelta(agent.model)
    return agent


@torch.no_grad()
def teacher(ref):
    plain=hybrids.model_from(ref["weights"],ref["config"])
    expected=plain(ref["obs"])[0].double().log_softmax(-1)
    return plain,expected


@torch.no_grad()
def evaluate(model,heldout,refs,teachers):
    raw=cue.score(model,heldout["obs"],False)
    result=dict(new_interaction=inputs.reversal.orient(raw,inputs.GOAL)["interaction"],old_kl={})
    body={k:v for k,v in model.core.state_dict().items() if k.startswith(("conv.","fc."))}
    for h,ref in refs.items():
        plain,expected=teachers[h]
        plain.load_state_dict(ref["weights"]|body)
        actual=plain(ref["obs"])[0].double().log_softmax(-1)
        kl=(expected.exp()*(expected-actual)).sum(-1).mean()
        assert math.isfinite(float(kl)) and kl>=-1e-12
        result["old_kl"][h]=max(0.,float(kl))
    return result


def verify(folder,result,heldout,refs):
    assert result["identity"]==contract()
    if not result["logging"]:
        return
    index=folder/"artifacts.jsonl"
    assert digest(index)==result["index_sha256"]
    files={q["path"]:q["sha256"] for q in map(json.loads,index.read_text(encoding="utf-8").splitlines())}
    assert {"theta0.pt","snapshots/first_update.pt","telemetry/first_update.jsonl","runs_index.jsonl","revision.json"}<=files.keys()
    assert all(digest(folder/p)==sha for p,sha in files.items())
    data=torch.load(folder/"snapshots/first_update.pt",weights_only=True,map_location="cpu")
    log=list(map(json.loads,(folder/"telemetry/first_update.jsonl").read_text(encoding="utf-8").splitlines()))
    assert len(log)==len(data)==2*len(ARMS)
    teachers={h:teacher(ref) for h,ref in refs.items()}
    for a in ARMS:
        branch=result["arms"][a]
        cfg=branch["config"]
        assert config_hash(cfg)==branch["config_sha256"]
        steps=cfg["update_epochs"]*cfg["num_minibatches"]
        trace=[v for v in log if v["run_id"]==a]
        assert [v["update"] for v in trace]==[0,steps]
        assert {k for k,v in trace[-1]["layers"].items() if "adam_step" in v}=={"actor","critic","conv","fc"}
        agent=learner(folder,cfg)
        for key,step in (("before",0),("after",steps)):
            saved=data[f"{a}_u{step}"]
            agent.model.load_state_dict(saved["model"])
            assert evaluate(agent.model,heldout,refs,teachers)==branch[key]
        assert fingerprint({k:saved[k] for k in ("model","optimizer")})==branch["state"]


def run(job,seed,repeat,logging,technical):
    identity=contract()
    refs=old_references(seed,technical)
    prior,theta0,batches,_,_=inputs.inputs(seed,repeat,technical)
    heldout=batches[-1]
    expected=dict(seed=seed,repeat=repeat,logging=logging,technical=technical,heldout_sha256=fingerprint(heldout),
                  old_references={h:{k:r[k] for k in ("source_sha256","checkpoint_sha256")} for h,r in refs.items()})
    assert {h:r["source_sha256"] for h,r in refs.items()}==prior["source_sha256"]
    if (job/"done.json").exists():
        folder,result=age.source_path(job)
        assert all(result[k]==v for k,v in expected.items())
        verify(folder,result,heldout,refs)
        return result
    folder=job/f"attempt_{len(list(job.glob('attempt_*'))):03d}"
    folder.mkdir(parents=True)
    rows={a:branch(seed,repeat,a,technical) for a in ARMS}
    reference=rows["reset"][1]
    assert all(all(row[k]==reference[k] for k in ("first_rollout","first_rng","initial_function","seeds")) for _,row,_ in rows.values())
    assert len({config_hash(dict(row["config"],run_name=None)) for _,row,_ in rows.values()})==1
    rng=torch.get_rng_state().clone()
    clock=perf_counter()
    teachers={h:teacher(ref) for h,ref in refs.items()}
    store=ProbeTelemetryStore(folder,identity["revision"]) if logging else None
    scored={}
    for a,(checkpoint,row,sha) in rows.items():
        cfg=row["config"]
        agent=learner(folder,cfg)
        agent.restore(checkpoint)
        train=checkpoint["rollout"]
        assert fingerprint(theta0)==fingerprint(agent.theta0)
        steps=cfg["update_epochs"]*cfg["num_minibatches"]
        tele=Telemetry(folder,a,agent.model.layers(),agent.optimizer,meta=dict(config_hash=config_hash(cfg)),
                       enabled=logging,store=store)
        tele.step(0,force=True)
        tele.snapshot(0,agent.model,agent.optimizer)
        before=evaluate(agent.model,heldout,refs,teachers)
        agent.learn(train)
        assert fingerprint(train)==reference["first_rollout"]
        after=evaluate(agent.model,heldout,refs,teachers)
        tele.step(steps,force=True)
        tele.snapshot(steps,agent.model,agent.optimizer)
        state=dict(model=agent.model.state_dict(),optimizer=agent.optimizer.state_dict())
        assert all(torch.equal(checkpoint["model"][k],v) for k,v in state["model"].items() if k.startswith("anchor."))
        scored[a]=dict(before=before,after=after,state=fingerprint(state),checkpoint_sha256=sha,
                       config=cfg,config_sha256=config_hash(cfg),rng=fingerprint(agent.generator.get_state()))
    if store:
        torch.save(theta0,folder/"theta0.pt")
        record_artifact(folder,folder/"theta0.pt","theta0")
        store.close()
        record_artifact(folder,folder/"runs_index.jsonl","runs_index")
        record_artifact(folder,folder/"revision.json","revision")
    seconds=perf_counter()-clock
    assert torch.equal(torch.get_rng_state(),rng)
    assert len({v["rng"] for v in scored.values()})==1
    assert len({v["before"]["new_interaction"] for v in scored.values()})==1
    result=dict(**expected,arms=scored,seconds=seconds,identity=identity,first_rollout=reference["first_rollout"],
                index_sha256=digest(folder/"artifacts.jsonl") if logging else None)
    verify(folder,result,heldout,refs)
    atomic_json(folder/"result.json",result)
    atomic_json(job/"done.json",dict(attempt=folder.name,sha256=digest(folder/"result.json")))
    print("FIRST_UPDATE",seed,repeat,technical,round(seconds,3),flush=True)
    return result


def passes(samples):
    if len(samples)!=8 or not all(q["bit_equal"] for q in samples):
        return False
    cost=[q["on"]/q["off"]-1 for q in samples]
    return max(mean(cost),median(cost))<=.05


def calibrate():
    root=OUT/"calibration"
    attempt=root/f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    age.worker(0,[(attempt/"warm"/f"s{s}",s,0,i==0,True) for i,s in enumerate(TECH)],run)
    samples=[]
    fields=("first_rollout","arms","heldout_sha256","old_references")
    for block in (0,1):
        for r in REPEATS:
            for i,s in enumerate(TECH):
                first=(i+r+block)%2==0
                path=attempt/f"block{block}/r{r}/s{s}"
                a,b=age.worker(0,[(path/p,s,r,on,True) for p,on in (("a",first),("b",not first))],run)
                samples.append(age.timing(a,b,fields))
    passed=passes(samples)
    atomic_json(root/"summary.json",dict(identity=contract(),samples=samples,attempt=attempt.name,passed=passed))
    print("CALIBRATION",passed,flush=True)
    return passed


def interval(values):
    assert len(values)==len(hold.SEEDS)
    center=mean(values)
    half=2.570581835636314*stdev(values)/len(values)**.5
    return dict(mean=center,ci95=[center-half,center+half],per_history=values)


def extra(rows,h):
    def gain(a):
        return a["after"]["new_interaction"]-a["before"]["new_interaction"]
    def gap(row,key):
        keep,reset=(row["arms"][a][key]["old_kl"][h] for a in (h,"reset"))
        return math.log1p(reset)-math.log1p(keep)
    return dict(kl_before=mean(gap(q,"before") for q in rows),kl_after=mean(gap(q,"after") for q in rows),
                keep_gain=mean(gain(q["arms"][h]) for q in rows),
                repair_gain=mean(gain(q["arms"]["reset"])-gain(q["arms"][h]) for q in rows))


def summarize(rows):
    by={(q["seed"],q["repeat"]):q for q in rows}
    assert len(by)==len(rows)==24
    _,book,held=archive()
    old_cases=hold.probe.pilot_cases()
    cases={(q["seed"],q["history"]):q for q in held["cases"]}
    training=[dict(q,features=q["features"]|extra([by[q["seed"],r] for r in REPEATS],q["history"])) for q in old_cases]
    models={k:hold.probe.fit(training,kset) for k,kset in (("base",BASE),("risk",RISK),("diagnostic",KEYS))}
    out=[]
    for q in book["cases"]:
        s,h=q["seed"],q["history"]
        f=q["features"]|extra([by[s,r] for r in REPEATS],h)
        predictions={k:hold.probe.predict(m,h,f) for k,m in models.items()}
        options={k:"reset" if v>0 else "keep" for k,v in predictions.items()}
        options.update(frozen=q["actions"]["cheap"],keep="keep")
        values=cases[s,h]
        old={a:v["old"] for a,v in values["arms"].items()}
        scores={a:hold.probe.constrained(v["auc"],v["old"],values["source_rate"],FLOOR) for a,v in values["arms"].items()}
        out.append(dict(seed=s,history=h,features=f,predictions=predictions,options=options,score=scores,old=old))
    index={(q["seed"],q["history"]):q for q in out}
    def score(q,k):
        return q["score"][q["options"][k]]
    scores={k:mean(score(q,k) for q in out) for k in out[0]["options"]}
    contrasts={k:interval([mean(score(index[s,h],"diagnostic")-score(index[s,h],k) for h in HISTORIES)
                           for s in hold.SEEDS]) for k in scores if k!="diagnostic"}
    disagreements=sorted({q["seed"] for q in out if q["options"]["diagnostic"]!=q["options"]["risk"]})
    association={}
    for h in HISTORIES:
        relevant=[q for q in out if q["history"]==h]
        x=[-q["features"]["kl_after"] for q in relevant]
        y=[q["old"]["reset"]-q["old"]["keep"] for q in relevant]
        sign=lambda a,b:(a>b)-(a<b)
        pairs=[sign(x[i],x[j])*sign(y[i],y[j]) for i,j in combinations(range(len(x)),2)]
        association[h]=mean(pairs)
    nominated=len(disagreements)>=4 and contrasts["risk"]["mean"]>.02
    return dict(models=models,training=training,cases=out,scores=scores,contrasts=contrasts,disagreements=disagreements,
                retention_rank_tau=association,nominated=nominated)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("calibrate","science"))
    args=p.parse_args()
    runner.worker_init()
    path=OUT/"dependency_manifest.json"
    if not path.exists():
        atomic_json(path,contract())
    assert read(path)==contract()
    if args.phase=="calibrate":
        if not calibrate():
            raise SystemExit(1)
        return
    gate_path=OUT/"calibration/summary.json"
    gate=read(gate_path)
    assert gate["identity"]==contract() and gate["passed"] and passes(gate["samples"])
    jobs=[(OUT/"science"/f"s{s}/r{r}",s,r,True,False) for s in (*pilot.SEEDS,*hold.SEEDS) for r in REPEATS]
    rows=age.worker(0,jobs,run)
    result=summarize(rows)
    atomic_json(OUT/"summary.json",dict(identity=contract(),gate_sha256=digest(gate_path),rows=rows,**result))
    print("FIRST_UPDATE_CHOICE",json.dumps({k:result[k] for k in ("scores","contrasts","disagreements","retention_rank_tau","nominated")}),flush=True)


if __name__=="__main__":
    main()
