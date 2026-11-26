"""Pretrained CNNs and matched-data adaptation to a newly useful cue."""
import argparse
import io
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean, median
from time import perf_counter

import torch

from causal_trainability import hybrids
from causal_trainability.ppo_minatar import CONFIG, PPO, seed_of
from causal_trainability.telemetry import Telemetry, code_revision, config_hash, record_artifact
from scripts import sprint07_cue_pilot as cue, sprint07_transfer as transfer

ROOT, runner = cue.ROOT, cue.runner
read, digest, atomic_json, fingerprint = cue.read, cue.digest, cue.atomic_json, cue.fingerprint
OUT = ROOT / "runs/causal-trainability/sprint07_cue_age_v1"
PROTOCOL = ROOT / "notes/sprint07_cue_age.md"
PILOT = ROOT / "research/results/sprint07-cue-pilot"
SEEDS, TECH = tuple(range(500,506)), cue.SEEDS
TRAIN, CAL, REPEATS = 524288, 65536, (0,1)
SOURCES, ARMS = ("native","useful"), ("fresh","native","useful","masked")
MARGIN = .02


@lru_cache(maxsize=1)
def contract():
    prior = read(PILOT/"manifest.json")
    for name,h in prior["files"].items():
        assert digest(PILOT/name) in {h,prior["git_lf_files"][name]}
    assert read(PILOT/"summary.json")["passed"]
    files = dict(script=__file__,protocol=PROTOCOL,cue=cue.__file__,fixed=cue.fixed.__file__,
                 stream=runner.__file__,logger=runner.base.__file__,pilot=PILOT/"manifest.json")
    return dict(files={k:digest(p) for k,p in files.items()},revision=code_revision(),seeds=list(SEEDS),tech=list(TECH),
                horizon=TRAIN,calibration_horizon=CAL,source_goals=list(SOURCES),arms=list(ARMS),repeats=list(REPEATS),margin=MARGIN)


def source_agent(folder, seed, goal, steps):
    cfg = dict(CONFIG,input_channels=5,seed=seed,total_steps=steps,run_name=goal,run_kind="s07_cue_age_source",
               telemetry_every=64,snapshot_fractions=[0.,.5,1.],checkpoint_fractions=[0.,.5,1.])
    seeds = {k:seed_of("cue-age-source",seed,k) for k in ("environment","cue","policy")}
    seeds["init"] = seed_of("init",cfg["game"],cfg["arch"],seed)
    with torch.random.fork_rng(devices=[]):
        agent = PPO(cfg,folder)
    agent.envs = cue.CueVec(cfg,seeds["environment"],seeds["cue"],goal=="useful")
    agent.obs = torch.tensor(agent.envs.observations())
    agent.generator.manual_seed(seeds["policy"])
    return agent,seeds


def check_files(folder, row):
    assert row["identity"] == contract() and row["config_sha256"] == config_hash(row["config"])
    for index, field in (("artifacts.jsonl","artifacts_sha256"),("checkpoints.jsonl","checkpoints_sha256")):
        path = folder/index
        assert digest(path) == row[field]
        files = {x["path"]:x["sha256"] for x in map(json.loads,path.read_text(encoding="utf-8").splitlines())}
        assert all(digest(folder/p) == h for p,h in files.items())
        if index.startswith("checkpoints"):
            assert {"checkpoints/age0.00.pt","checkpoints/age0.50.pt","checkpoints/age1.00.pt"} <= files.keys()
        else:
            assert {"theta0.pt","final.pt"} <= files.keys() and files["final.pt"] == row["final_sha256"]
            if row["logging"]:
                goal = row["goal"]
                n = row["steps"]//1024
                assert {f"snapshots/{goal}_u{i}.pt" for i in (0,max(1,n//2),n)} <= files.keys()
                path = f"telemetry/{goal}.jsonl"
                assert {path,"telemetry/initial.jsonl","runs_index.jsonl"} <= files.keys()
                trace = list(map(json.loads,(folder/path).read_text(encoding="utf-8").splitlines()))
                assert [r["update"] for r in trace] == sorted(set(range(64,n+1,64)) | {n})
                assert all(set(r["layers"]) == {"conv","fc","actor","critic"}
                           and all("adam_step" in d for d in r["layers"].values()) for r in trace)


def source_path(job):
    seal = read(job/"done.json")
    folder = job/seal["attempt"]
    path = folder/"result.json"
    assert digest(path) == seal["sha256"]
    return folder,read(path)


def source(job, seed, goal, steps, logging):
    wanted = dict(seed=seed,goal=goal,steps=steps,logging=logging)
    if (job/"done.json").exists():
        folder,row = source_path(job)
        check_files(folder,row)
        assert all(row[k] == v for k,v in wanted.items())
        return row
    folder = job/f"attempt_{len(list(job.glob('attempt_*'))):03d}"
    folder.mkdir(parents=True)
    agent,seeds = source_agent(folder,seed,goal,steps)
    cfg = agent.cfg
    before = torch.get_rng_state().clone()
    torch.save(agent.theta0,folder/"theta0.pt")
    record_artifact(folder,folder/"theta0.pt","theta0")
    started = perf_counter()
    initial = Telemetry(folder,"initial",agent.model.layers(),agent.optimizer,
                        meta=dict(kind="s07_cue_age_source",config_hash=config_hash(cfg)),enabled=logging)
    initial.step(0,force=True)
    initial.close()
    agent.train(telemetry_enabled=logging)
    elapsed = perf_counter()-started
    assert agent.global_step == steps and torch.equal(before,torch.get_rng_state())
    if logging:
        record_artifact(folder,folder/"runs_index.jsonl","runs_index")
    final = dict(**transfer.state(agent),theta0=agent.theta0)
    torch.save(final,folder/"final.pt")
    record_artifact(folder,folder/"final.pt","final_state")
    first,last = (hybrids.load(folder,tag) for tag in ("age0.00","age1.00"))
    assert fingerprint(first["model"]) == fingerprint(agent.theta0) and not first["optimizer"]["state"]
    restored,_ = source_agent(folder/"replay",seed,goal,steps)
    assert fingerprint(transfer.replay_last(restored,last)) == fingerprint(transfer.state(agent))
    successor = fingerprint(restored.rollout())
    assert successor == fingerprint(agent.rollout())
    first_exogenous = {k:first["rollout"][k] for k in ("obs","actions","dones","logprobs","next_obs")}
    row = dict(**wanted,identity=contract(),config=cfg,config_sha256=config_hash(cfg),seeds=seeds,
               first_exogenous=fingerprint(first_exogenous),initial=fingerprint(agent.theta0),
               final_fingerprint=fingerprint(final),final_sha256=digest(folder/"final.pt"),successor=successor,
               rollout=fingerprint(last["rollout"]),artifacts_sha256=digest(folder/"artifacts.jsonl"),
               checkpoints_sha256=digest(folder/"checkpoints.jsonl"),seconds=elapsed)
    check_files(folder,row)
    atomic_json(folder/"result.json",row)
    atomic_json(job/"done.json",dict(attempt=folder.name,sha256=digest(folder/"result.json")))
    print("SOURCE",seed,goal,steps,round(elapsed,1),flush=True)
    return row


def snapshot_bundles(folder):
    view = memoryview((folder/runner.SNAPSHOTS).read_bytes())
    for name in ARMS:
        size = int.from_bytes(view[:8],"little")
        assert 0 < size <= len(view)-8
        b = torch.load(io.BytesIO(view[8:8+size]),weights_only=True,map_location="cpu")
        view = view[8+size:]
        assert set(b) == {f"{name}_u{p}" for p in cue.POINTS}
        yield name,b
    assert not view


def source_pair(root, seed):
    rows, models = {}, {}
    for goal in SOURCES:
        job = root[goal] if isinstance(root,dict) else root/f"s{seed}"/goal
        folder,row = source_path(job)
        check_files(folder,row)
        models[goal] = torch.load(folder/"final.pt",weights_only=True,map_location="cpu")
        assert fingerprint(models[goal]) == row["final_fingerprint"]
        rows[goal] = row
    assert all(rows["native"][k] == rows["useful"][k] for k in ("initial","first_exogenous","seeds","steps"))
    assert fingerprint(models["native"]["theta0"]) == fingerprint(models["useful"]["theta0"])
    return models,rows


def game_skill(cfg, folder, model, theta0, seeds):
    agent = runner.base.learner(cfg,folder,theta0)
    if model is not None:
        agent.model.load_state_dict(model)
    agent.envs = cue.CueVec(cfg,seeds["environment"],seeds["cue"],False)
    agent.obs = torch.tensor(agent.envs.observations())
    agent.generator.manual_seed(seeds["policy"])
    batch = agent.rollout()
    completed = agent.envs.finished
    assert completed
    return dict(mean_return=mean(x[0] for x in completed),episodes=len(completed),reward=float(batch["raw_rewards"].sum()))


class NamedLogger:
    def __init__(self, logger, name):
        self.logger,self.name = logger,name

    def log(self, _arm, point, agent):
        self.logger.log(self.name,point,agent)


def verify_probe(folder,row):
    assert row["identity"] == contract() and digest(folder/"inputs.pt") == row["inputs_sha256"]
    assert row["config_sha256"] == config_hash(row["config"])
    if not row["logging"]:
        return
    index = folder/"artifacts.jsonl"
    assert digest(index) == row["index_sha256"]
    artifacts = {x["path"]:x["sha256"] for x in map(json.loads,index.read_text(encoding="utf-8").splitlines())}
    assert all(digest(folder/p) == h for p,h in artifacts.items())
    trace = list(map(json.loads,(folder/"telemetry/actor_probe.jsonl").read_text(encoding="utf-8").splitlines()))
    assert len(trace) == len(ARMS)*len(cue.POINTS)
    for name,b in snapshot_bundles(folder):
        final = b[f"{name}_u32"]
        assert not b[f"{name}_u0"]["optimizer"]["state"] and len(final["optimizer"]["state"]) == 4
        assert fingerprint({k:final[k] for k in ("model","optimizer")}) == row["cells"][name]["state"]
        items = [r for r in trace if r["run_id"]==name]
        assert tuple(r["update"] for r in items) == cue.POINTS
        assert all({k for k,d in r["layers"].items() if "adam_step" in d} == {"conv","fc"} for r in items[1:])


def probe(job, sources, seed, repeat, logging):
    models,rows = source_pair(sources,seed)
    sha = {g:rows[g]["final_sha256"] for g in SOURCES}
    if (job/"done.json").exists():
        folder,row = source_path(job)
        verify_probe(folder,row)
        assert (row["seed"],row["repeat"],row["logging"],row["source_sha256"]) == (seed,repeat,logging,sha)
        return row
    folder = job/f"attempt_{len(list(job.glob('attempt_*'))):03d}"
    folder.mkdir(parents=True)
    started = perf_counter()
    global_rng = torch.get_rng_state().clone()
    cfg = dict(cue.CFG,seed=seed)
    ev_cfg = dict(cfg,num_steps=1024,total_steps=8192)
    theta0 = models["native"]["theta0"]
    head = cue.fixed.heads(theta0,seed)["initial"]
    ns = ("s07-cue-age-probe",seed,repeat)
    seeds = [{k:seed_of(*ns,i,k) for k in ("environment","cue","policy","shuffle")} for i in range(5)]
    assert all(len({s[k] for s in seeds})==len(seeds) for k in ("environment","cue","policy","shuffle"))
    rng = seed_of(*ns,"minibatch")
    batches = [cue.collect(cfg if i<4 else ev_cfg,folder,theta0,s) for i,s in enumerate(seeds)]
    torch.save(dict(theta0=theta0,batches=batches),folder/"inputs.pt")
    hashes = [fingerprint(b) for b in batches]
    native_eval = {k:game_skill(ev_cfg,folder,m,theta0,seeds[-1]) for k,m in (("uniform",None),("native",models["native"]["model"]))}
    own_policy = runner.base.learner(cfg,folder,theta0)
    own_policy.model.load_state_dict(models["useful"]["model"])
    useful_eval = cue.score(own_policy.model,batches[-1]["obs"],False)
    logger = cue.fixed.Logger(folder,cfg) if logging else None
    states = dict(fresh=theta0,masked=theta0,**{g:models[g]["model"] for g in SOURCES})
    cells = {k:cue.cell("masked" if k=="masked" else "visible",folder,cfg,states[k],head,batches,seeds,rng,
                       NamedLogger(logger,k) if logger else None) for k in ARMS}
    if logger:
        logger.close()
    assert torch.equal(global_rng,torch.get_rng_state())
    assert [fingerprint(b) for b in batches] == hashes
    assert all(c["scores"]["0"] == cells["fresh"]["scores"]["0"] and c["generator"] == cells["fresh"]["generator"] for c in cells.values())
    row = dict(identity=contract(),seed=seed,repeat=repeat,logging=logging,config=cfg,config_sha256=config_hash(cfg),
               seeds=seeds,order=rng,
               native_eval=native_eval,useful_eval=useful_eval,cells=cells,batch_hashes=hashes,source_sha256=sha,
               inputs_sha256=digest(folder/"inputs.pt"),index_sha256=digest(folder/"artifacts.jsonl") if logging else None,
               seconds=perf_counter()-started)
    verify_probe(folder,row)
    atomic_json(folder/"result.json",row)
    atomic_json(job/"done.json",dict(attempt=folder.name,sha256=digest(folder/"result.json")))
    return row


def worker(slot, jobs, operation):
    if sys.platform == "win32":
        cores = runner.CORES[slot]
        os.environ["THESIS_ACTOR_PROBE_CPUS"] = ",".join(map(str,cores))
        runner.base.pin_thread(cores[0])
    return [operation(*job) for job in jobs]


def launch(pool, jobs, operation):
    handles = [pool.submit(worker,i,jobs[i::2],operation) for i in range(2)]
    columns = [h.result() for h in handles]
    return [columns[i%2][i//2] for i in range(len(jobs))]


def timing(a,b,keys):
    on,off = (a,b) if a["logging"] else (b,a)
    assert on["logging"] and not off["logging"]
    return dict(seed=a["seed"],on=on["seconds"],off=off["seconds"],bit_equal=all(a[k] == b[k] for k in keys))


def passes(samples):
    if len(samples)!=4 or not all(r["bit_equal"] for r in samples):
        return False
    costs = [r["on"]/r["off"]-1 for r in samples]
    return max(mean(costs),median(costs)) <= .05


def calibrate(pool):
    root = OUT/"calibration"
    attempt = root/f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    launch(pool,[(attempt/"warm"/f"s{s}",s,"native",4096,True) for s in TECH],source)
    source_samples = {}
    for goal in SOURCES:
        samples = []
        for repeat in REPEATS:
            flags = (not repeat,bool(repeat))
            first, second = (launch(pool,[(attempt/goal/f"r{repeat}"/tag/f"s{s}"/goal,s,goal,CAL,z)
                             for s,z in zip(TECH,mode,strict=True)],source)
                             for tag,mode in (("a",flags),("b",flags[::-1])))
            keys = ("seed","goal","config","seeds","first_exogenous","initial","final_fingerprint","successor","rollout")
            samples.extend(timing(a,b,keys) for a,b in zip(first,second,strict=True))
        source_samples[goal] = samples
    diag = []
    archived_sources = {s:{g:attempt/g/"r0"/tag/f"s{s}"/g for g in SOURCES}
                        for s,tag in zip(TECH,("a","b"),strict=True)}
    for repeat in REPEATS:
        flags = (not repeat,bool(repeat))
        first, second = (launch(pool,[(attempt/"probe"/f"r{repeat}"/tag/f"s{s}",archived_sources[s],s,repeat,z)
                         for s,z in zip(TECH,mode,strict=True)],probe)
                         for tag,mode in (("a",flags),("b",flags[::-1])))
        keys = ("seed","repeat","cells","source_sha256","batch_hashes","native_eval","useful_eval","seeds","order")
        diag.extend(timing(a,b,keys) for a,b in zip(first,second,strict=True))
    groups = dict(**source_samples,probe=diag)
    passed = all(passes(v) for v in groups.values())
    atomic_json(root/"summary.json",dict(identity=contract(),attempt=attempt.name,passed=passed,groups=groups))
    print("GATE",passed,{k:[round(100*(r["on"]/r["off"]-1),2) for r in v] for k,v in groups.items()},flush=True)
    return passed


def summarize(rows):
    by = {(r["seed"],r["repeat"]):r for r in rows}
    assert len(rows)==len(by)==len(SEEDS)*len(REPEATS)
    value = {a:[[by[s,r]["cells"][a]["scores"]["32"]["interaction"] for r in REPEATS] for s in SEEDS] for a in ARMS}
    def contrast(a,b):
        return cue.fixed.baseline.interval([[x-y for x,y in zip(u,v,strict=True)] for u,v in zip(value[a],value[b],strict=True)])
    effects = dict(deficit=contrast("fresh","native"),prior_useful=contrast("useful","native"),masked=contrast("fresh","masked"))
    fresh = cue.fixed.baseline.interval(value["fresh"])
    directional = sum(all(mean(by[s,r]["cells"]["fresh"]["scores"]["32"]["directions"][d] for r in REPEATS)>0
                          for d in (0,1)) for s in SEEDS)
    native_ok = sum(mean(by[s,r]["native_eval"]["native"]["mean_return"]-by[s,r]["native_eval"]["uniform"]["mean_return"]
                         for r in REPEATS)>0 for s in SEEDS)
    useful_ok = sum(mean(by[s,r]["useful_eval"]["interaction"] for r in REPEATS)>=.40 for s in SEEDS)
    d = effects["deficit"]
    verdict = "uncertain"
    if directional<5 or fresh["ci95"][0]<=MARGIN or native_ok<5:
        verdict = "control_inadequate"
    elif d["ci95"][0]>MARGIN and d["positive"]>=5 and d["mean"]>d["rms_repeat_sd"]:
        verdict = "deficit"
    elif d["ci95"][1]<MARGIN:
        verdict = "below_margin"
    return dict(effects=effects,interactions={a:cue.fixed.baseline.interval(v) for a,v in value.items()},fresh=fresh,
                directional=directional,native_ok=native_ok,useful_ok=useful_ok,verdict=verdict)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("calibrate","sources","science"))
    args = parser.parse_args()
    runner.worker_init()
    path = OUT/"dependency_manifest.json"
    if path.exists():
        assert read(path)==contract()
    else:
        atomic_json(path,contract())
    with ProcessPoolExecutor(max_workers=2,initializer=runner.worker_init) as pool:
        if args.phase=="calibrate":
            if not calibrate(pool):
                raise SystemExit(1)
            return
        gate_path = OUT/"calibration/summary.json"
        gate = read(gate_path)
        assert gate["identity"]==contract() and gate["passed"] and all(passes(v) for v in gate["groups"].values())
        roots = OUT/"sources"
        if args.phase=="sources":
            jobs = [(roots/f"s{s}"/g,s,g,TRAIN,True) for s in SEEDS for g in SOURCES]
            rows = launch(pool,jobs,source)
            for s in SEEDS:
                source_pair(roots,s)
            atomic_json(OUT/"sources.json",dict(identity=contract(),rows=rows,gate_sha256=digest(gate_path)))
            return
        source_pathname = OUT/"sources.json"
        source_book = read(source_pathname)
        assert source_book["identity"]==contract() and source_book["gate_sha256"]==digest(gate_path)
        for r in source_book["rows"]:
            _,archived = source_path(roots/f"s{r['seed']}"/r["goal"])
            assert archived==r and r["steps"]==TRAIN and r["logging"]
        jobs = [(OUT/"science"/f"s{s}/r{r}",roots,s,r,True) for r in REPEATS for s in SEEDS]
        rows = launch(pool,jobs,probe)
        result = summarize(rows)
        atomic_json(OUT/"summary.json",dict(identity=contract(),rows=rows,source_sha256=digest(source_pathname),
                    gate_sha256=digest(gate_path),**result))
        print("RESULT",json.dumps(result),flush=True)


if __name__=="__main__":
    main()
