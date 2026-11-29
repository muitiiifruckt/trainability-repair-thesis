"""Evaluate frozen retention-constrained repair choices on independent PPO histories."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean, stdev
from time import perf_counter

import torch

from causal_trainability import hybrids
from causal_trainability.ppo_minatar import seed_of
from causal_trainability.telemetry import Telemetry, code_revision, config_hash, record_artifact
from scripts import sprint07_cue_holdout_probe as probe

pilot,source,age,cue,runner=probe.pilot,probe.source,probe.age,probe.cue,probe.runner
live=pilot.live
read,digest,fingerprint,atomic_json=probe.read,probe.digest,probe.fingerprint,probe.atomic_json
OUT=probe.OUT
SEEDS,TECH,REPEATS,HISTORIES=probe.SEEDS,probe.TECH,probe.REPEATS,probe.HISTORIES
ARMS,STEPS,CAL_STEPS,GOAL=pilot.ARMS,pilot.STEPS,pilot.CAL_STEPS,probe.GOAL


@lru_cache(maxsize=1)
def contract():
    paths=dict(script=__file__,probe=probe.__file__,pilot=pilot.__file__,reward=live.__file__,
               raw_metrics=live.live.__file__,probe_gate=OUT/"probe_calibration/summary.json",
               decisions=OUT/"decisions_before_live.json",probes=OUT/"probe_summary.json")
    return dict(files={k:digest(p) for k,p in paths.items()},revision=code_revision(),probe=probe.contract(),
                arms=list(ARMS),steps=STEPS,cal_steps=CAL_STEPS)


@lru_cache(maxsize=1)
def frozen():
    gate=read(OUT/"probe_calibration/summary.json")
    path=OUT/"probe_summary.json"
    summary=read(path)
    decision=read(OUT/"decisions_before_live.json")
    assert gate["passed"] and age.passes(gate["samples"])
    assert gate["identity"]==summary["identity"]==decision["identity"]==probe.contract()
    assert summary["gate_sha256"]==digest(OUT/"probe_calibration/summary.json") and decision["probe_sha256"]==digest(path)
    probes={(r["seed"],r["repeat"]):r for r in summary["rows"]}
    assert len(probes)==len(summary["rows"])==len(SEEDS)*len(REPEATS)
    return decision,probes


@lru_cache(maxsize=3)
def sources(seed,technical):
    states,rows=probe.REVERSAL.sources(seed,True) if technical else source.source_pair(seed)
    assert dict(rows["native"]["config"],run_name=None)==dict(rows["useful"]["config"],run_name=None)
    shas={h:rows[h]["final_sha256"] for h in HISTORIES}
    if not technical:
        assert all(shas==frozen()[1][seed,r]["source_sha256"] for r in REPEATS)
    return states,rows,shas


def make_agent(folder,seed,repeat,arm,technical):
    states,rows,_=sources(seed,technical)
    base="native" if arm=="reset" else arm
    theta0=states[base]["theta0"]
    steps=CAL_STEPS if technical else STEPS
    cfg=dict(rows[base]["config"],total_steps=steps,run_name=arm,run_kind="s07_cue_retention_holdout",cue_mapping=GOAL,
             telemetry_every=steps//2048,snapshot_fractions=[0.,.5,1.],checkpoint_fractions=[0.,1.])
    keys=("environment","cue","policy","eval_env","eval_cue","eval_policy")
    seeds={k:seed_of("s07-cue-retention-live",seed,repeat,k) for k in keys}
    with torch.random.fork_rng(devices=[]):
        agent=live.Agent(cfg,folder)
    weights=dict(theta0 if arm=="reset" else states[base]["model"])
    weights.update({k:v for k,v in theta0.items() if k.startswith("actor.")})
    weights.update({k:torch.zeros_like(v) for k,v in theta0.items() if k.startswith("critic.")})
    agent.model.load_state_dict(weights)
    agent.theta0=theta0
    agent.model=pilot.UniformDelta(agent.model)
    agent.envs=live.reward_vec(cfg,seeds["environment"],seeds["cue"],GOAL)
    agent.obs=torch.tensor(agent.envs.observations())
    agent.generator.manual_seed(seeds["policy"])
    assert {id(p) for g in agent.optimizer.param_groups for p in g["params"]}=={
        id(p) for p in agent.model.parameters() if p.requires_grad}
    return agent,seeds


def old_skill(folder,cfg,seeds,final,seed,arm):
    states,_,_=sources(seed,False)
    with torch.random.fork_rng(devices=[]):
        agent=live.PPO(cfg,folder)
    body={k.removeprefix("core."):v for k,v in final["model"].items() if k.startswith(("core.conv.","core.fc."))}
    values={}
    for h in HISTORIES if arm=="reset" else (arm,):
        original=states[h]["model"]
        assert set(body)=={k for k in original if k.startswith(("conv.","fc."))}
        goal=GOAL if h=="useful" else "novel"
        agent.model.load_state_dict(original | body)
        values[h]=dict(adapted=live.evaluate(folder,cfg,agent.model,seeds,goal,None,old=True))
        if arm=="reset":
            agent.model.load_state_dict(original)
            values[h]["source"]=live.evaluate(folder,cfg,agent.model,seeds,goal,None,old=True)
    return values


def replay(folder,row,final,raw):
    first,last=(hybrids.load(folder,tag) for tag in ("age0.00","age1.00"))
    learner,_=make_agent(folder/"audit",row["seed"],row["repeat"],row["arm"],row["technical"])
    assert fingerprint(first["model"])==fingerprint(learner.model.state_dict()) and not first["optimizer"]["state"]
    assert all(torch.equal(v,final["model"][k]) for k,v in first["model"].items() if k.startswith("anchor."))
    with torch.no_grad():
        fn=learner.model(first["rollout"]["obs"])
        assert all(not torch.count_nonzero(v) for v in fn)
    batch=learner.rollout()
    assert fingerprint(batch)==fingerprint(first["rollout"]) and torch.equal(learner.generator.get_state(),first["generator"])
    for b,rewards in ((first["rollout"],raw[0]),(last["rollout"],raw[-1])):
        assert torch.equal((live.labels(b["obs"],GOAL)==b["actions"]).to(torch.uint8),rewards)
    state=age.transfer.replay_last(learner,last)
    assert fingerprint(dict(state,theta0=learner.theta0))==fingerprint(final)
    return dict(first_rollout=fingerprint(batch),first_rng=fingerprint(first["generator"]),initial_function=fingerprint(fn),
                successor=fingerprint(learner.rollout()))


def verify(folder,row):
    cfg=row["config"]
    assert row["identity"]==contract() and config_hash(cfg)==row["config_sha256"]
    for name in ("artifacts","checkpoints"):
        path=folder/f"{name}.jsonl"
        assert digest(path)==row[f"{name}_sha256"]
        files={r["path"]:r["sha256"] for r in map(json.loads,path.read_text(encoding="utf-8").splitlines())}
        assert all(digest(folder/p)==h for p,h in files.items())
        if name=="checkpoints":
            assert set(files)=={"checkpoints/age0.00.pt","checkpoints/age1.00.pt"}
            continue
        assert {"theta0.pt","final.pt","raw_rewards.pt"} <= files.keys() and files["final.pt"]==row["final_sha256"]
        if row["logging"]:
            arm,half=row["arm"],cfg["telemetry_every"]
            trace=f"telemetry/{arm}.jsonl"
            assert {trace,"telemetry/initial.jsonl","runs_index.jsonl",*(f"snapshots/{arm}_u{i}.pt" for i in (0,half,2*half))}<=files.keys()
            lines=list(map(json.loads,(folder/trace).read_text(encoding="utf-8").splitlines()))
            assert [r["update"] for r in lines]==[half,2*half]
            assert all({k for k,v in r["layers"].items() if "adam_step" in v}=={"conv","fc","actor","critic"} for r in lines)
    raw=torch.load(folder/"raw_rewards.pt",weights_only=True)
    assert raw.numel()==cfg["total_steps"] and fingerprint(raw)==row["raw_sha256"]
    assert live.live.density(raw)=={k:row[k] for k in ("windows","auc")}


def branch(job,seed,repeat,arm,logging,technical):
    *_,shas=sources(seed,technical)
    attrs=dict(seed=seed,repeat=repeat,arm=arm,technical=technical,logging=logging,source_sha256=shas)
    if (job/"done.json").exists():
        folder,row=age.source_path(job)
        assert all(row[k]==v for k,v in attrs.items())
        verify(folder,row)
        return row
    folder=job/f"attempt_{len(list(job.glob('attempt_*'))):03d}"
    folder.mkdir(parents=True)
    agent,seeds=make_agent(folder,seed,repeat,arm,technical)
    cfg=agent.cfg
    rng=torch.get_rng_state().clone()
    torch.save(agent.theta0,folder/"theta0.pt")
    record_artifact(folder,folder/"theta0.pt","theta0")
    start=perf_counter()
    log=Telemetry(folder,"initial",agent.model.layers(),agent.optimizer,meta=dict(config_hash=config_hash(cfg)),enabled=logging)
    log.step(0,force=True)
    log.close()
    agent.train(telemetry_enabled=logging)
    seconds=perf_counter()-start
    assert agent.global_step==cfg["total_steps"]
    if logging:
        record_artifact(folder,folder/"runs_index.jsonl","runs_index")
    raw=torch.stack(agent.raw)
    final=dict(age.transfer.state(agent),theta0=agent.theta0)
    for name,data in (("raw_rewards",raw),("final",final)):
        path=folder/f"{name}.pt"
        torch.save(data,path)
        record_artifact(folder,path,name)
    proof=replay(folder,attrs,final,raw)
    assert proof["successor"]==fingerprint(agent.rollout())
    old=None if technical else old_skill(folder,cfg,seeds,final,seed,arm)
    assert torch.equal(torch.get_rng_state(),rng)
    row=dict(**attrs,**proof,**live.live.density(raw),identity=contract(),config=cfg,config_sha256=config_hash(cfg),
             seeds=seeds,old=old,initial_reward=float(raw[0].double().mean()),seconds=seconds,
             final_fingerprint=fingerprint(final),raw_sha256=fingerprint(raw),final_sha256=digest(folder/"final.pt"),
             artifacts_sha256=digest(folder/"artifacts.jsonl"),checkpoints_sha256=digest(folder/"checkpoints.jsonl"))
    verify(folder,row)
    atomic_json(folder/"result.json",row)
    atomic_json(job/"done.json",dict(attempt=folder.name,sha256=digest(folder/"result.json")))
    print("HOLDOUT_LIVE",seed,repeat,arm,technical,round(seconds,2),flush=True)
    return row


def calibrate(pool):
    root=OUT/"live_calibration"
    trial=root/f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    age.launch(pool,[(trial/"warm"/f"s{s}",s,9,"reset",True,True) for s in TECH],branch)
    groups={}
    for arm in ARMS:
        times=[]
        for r in REPEATS:
            flags=(not r,bool(r))
            a,b=(age.launch(pool,[(trial/arm/f"r{r}"/p/f"s{s}",s,r,arm,on,True) for s,on in zip(TECH,mask,strict=True)],branch)
                 for p,mask in (("a",flags),("b",flags[::-1])))
            keys=("config","seeds","first_rollout","first_rng","initial_function","successor","final_fingerprint","raw_sha256")
            times.extend(age.timing(x,y,keys) for x,y in zip(a,b,strict=True))
        groups[arm]=times
    passed=all(age.passes(v) for v in groups.values())
    atomic_json(root/"summary.json",dict(identity=contract(),attempt=trial.name,passed=passed,groups=groups))
    print("LIVE_GATE",passed,flush=True)
    return passed


def summarize(rows,book):
    by={(r["seed"],r["repeat"],r["arm"]):r for r in rows}
    assert len(by)==len(rows)==len(SEEDS)*len(REPEATS)*len(ARMS)
    for (s,r,a),row in by.items():
        assert all(row[k]==by[s,r,"reset"][k] for k in ("first_rollout","first_rng","initial_function","seeds","initial_reward"))
    actions={(c["seed"],c["history"]):c["actions"] for c in book["cases"]}
    table={}
    for h in HISTORIES:
        for s in SEEDS:
            source_rate=mean(by[s,r,"reset"]["old"][h]["source"]["rate"] for r in REPEATS)
            arms={}
            for a in ("keep","reset"):
                repeats=[by[s,r,h if a=="keep" else "reset"] for r in REPEATS]
                auc=mean(row["auc"] for row in repeats)
                old=mean(row["old"][h]["adapted"]["rate"] for row in repeats)
                arms[a]=dict(auc=auc,first=mean(row["windows"][0] for row in repeats),
                             last=mean(row["windows"][-1] for row in repeats),old=old,
                             relative_retention=old/source_rate if source_rate else None,
                             retention_margin=old-probe.FLOOR*source_rate)
            table[s,h]=dict(seed=s,history=h,source_rate=source_rate,arms=arms,actions=actions[s,h])
    rules=("diagnostic","cheap","same_horizon","diagnostic_matched","history_only","keep","reset")
    def chosen(c,rule):
        return c["arms"][c["actions"].get(rule,rule)]
    def evaluate(c,rule,floor):
        arm=chosen(c,rule)
        return probe.constrained(arm["auc"],arm["old"],c["source_rate"],floor)
    def outcome(floor):
        result={}
        for name in rules:
            choices=[chosen(c,name) for c in table.values()]
            result[name]=dict(score=mean(evaluate(c,name,floor) for c in table.values()),
                              new_auc=mean(a["auc"] for a in choices),old_rate=mean(a["old"] for a in choices),
                              failures=sum(a["old"]<floor*c["source_rate"] for a,c in zip(choices,table.values(),strict=True)))
        return result
    fixed=outcome(probe.FLOOR)
    def compare(a,b):
        per_history=[mean(evaluate(table[s,h],a,probe.FLOOR)-evaluate(table[s,h],b,probe.FLOOR)
                          for h in HISTORIES) for s in SEEDS]
        center=mean(per_history)
        half=2.570581835636314*stdev(per_history)/len(SEEDS)**.5
        return dict(mean=center,ci95=[center-half,center+half],per_history=per_history)
    paired={n:compare("diagnostic",n) for n in rules[1:]}
    paired["matched_horizon_added_value"]=compare("diagnostic_matched","same_horizon")
    oracle=mean(max(evaluate(c,a,probe.FLOOR) for a in ("keep","reset")) for c in table.values())
    feasible={h:sum(any(a["old"]>=probe.FLOOR*table[s,h]["source_rate"] for a in table[s,h]["arms"].values())
                    for s in SEEDS) for h in HISTORIES}
    lo,hi=paired["cheap"]["ci95"]
    return dict(cases=list(table.values()),paired=paired,main=fixed,oracle=oracle,feasible=feasible,
                sensitivity={str(f):outcome(f) for f in (.80,.90)},disagreements=book["disagreements"],
                same_horizon_disagreements=book["same_horizon_disagreements"],
                verdict="benefit" if lo>probe.MARGIN else "below_margin" if hi<probe.MARGIN else "uncertain")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("calibrate","science"))
    args=p.parse_args()
    runner.worker_init()
    decision,_=frozen()
    path=OUT/"live_dependency_manifest.json"
    if not path.exists():
        atomic_json(path,contract())
    assert read(path)==contract()
    with ProcessPoolExecutor(max_workers=2,initializer=runner.worker_init) as pool:
        if args.phase=="calibrate":
            if not calibrate(pool):
                raise SystemExit(1)
            return
        gate_path=OUT/"live_calibration/summary.json"
        gate=read(gate_path)
        assert gate["identity"]==contract() and gate["passed"] and all(age.passes(v) for v in gate["groups"].values())
        jobs=[(OUT/"science"/f"s{s}/r{r}"/a,s,r,a,True,False) for r in REPEATS for s in SEEDS for a in ARMS]
        rows=age.launch(pool,jobs,branch)
        result=summarize(rows,decision)
        atomic_json(OUT/"summary.json",dict(identity=contract(),gate_sha256=digest(gate_path),rows=rows,**result))
        print("HOLDOUT_RESULT",result["verdict"],json.dumps(result["paired"]["cheap"]),flush=True)


if __name__=="__main__":
    main()
