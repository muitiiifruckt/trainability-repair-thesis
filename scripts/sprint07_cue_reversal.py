"""Compare matched-data trainability and startup diagnostics on unseen cue histories."""
import argparse
import io
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean
from time import perf_counter

import torch

from causal_trainability.ppo_minatar import seed_of
from causal_trainability.telemetry import code_revision, config_hash
from scripts import sprint07_cue_age as age

cue,runner = age.cue,age.runner
read,digest,atomic_json,fingerprint = age.read,age.digest,age.atomic_json,age.fingerprint
OUT = age.ROOT/"runs/causal-trainability/sprint07_cue_reversal_v1"
PROTOCOL = age.ROOT/"notes/sprint07_cue_reversal.md"
PUBLISHED = age.ROOT/"research/results/sprint07-cue-age"
SEEDS,TECH,REPEATS = tuple(range(600,606)),age.TECH,age.REPEATS
GOALS = ("novel","reversed")
BODIES = ("fresh","aged")
SOURCE_GOAL = {"novel":"native","reversed":"useful"}
MARGIN, MIN_DISAGREEMENTS = .02, 4


@lru_cache(maxsize=1)
def training_gate():
    manifest = read(PUBLISHED/"manifest.json")
    gate_path = age.OUT/"calibration/summary.json"
    assert digest(gate_path)==manifest["files"]["calibration.json"]
    gate = read(gate_path)
    live = age.contract()
    old = gate["identity"]
    assert gate["passed"] and all(age.passes(gate["groups"][k]) for k in age.SOURCES)
    assert old["files"]==live["files"] and old["revision"]["files"]==live["revision"]["files"]
    assert all(old["revision"][k]==v for k,v in live["revision"].items() if k!="git_head")
    assert all(old[k]==live[k] for k in ("source_goals","horizon","calibration_horizon","tech"))
    return gate, digest(gate_path)


@lru_cache(maxsize=1)
def contract():
    paths = dict(script=__file__,protocol=PROTOCOL,age=age.__file__,cue=cue.__file__,fixed=cue.fixed.__file__,
                 stream=runner.__file__,prior=PUBLISHED/"manifest.json")
    return dict(files={k:digest(v) for k,v in paths.items()},revision=code_revision(),seeds=list(SEEDS),tech=list(TECH),
                goals=list(GOALS),repeats=list(REPEATS),sources=age.TRAIN,margin=MARGIN,min_disagreements=MIN_DISAGREEMENTS,
                training_gate_sha256=training_gate()[1])


@lru_cache(maxsize=3)
def sources(seed,technical):
    if not technical:
        return age.source_pair(OUT/"sources",seed)
    gate,_ = training_gate()
    root = age.OUT/"calibration"/gate["attempt"]
    phase = "a" if seed==TECH[0] else "b"
    models,rows = {},{}
    for g in age.SOURCES:
        folder,r = age.source_path(root/g/"r0"/phase/f"s{seed}"/g)
        assert (r["identity"],r["seed"],r["goal"],r["logging"],r["steps"])==(gate["identity"],seed,g,True,age.CAL)
        final = folder/"final.pt"
        assert digest(final)==r["final_sha256"]
        models[g] = torch.load(final,weights_only=True,map_location="cpu")
        assert fingerprint(models[g])==r["final_fingerprint"]
        rows[g] = r
    assert all(rows["native"][k]==rows["useful"][k] for k in ("first_exogenous","seeds","initial"))
    return models,rows


def reverse(batch,cfg):
    label = cue.LEFT + cue.RIGHT - cue.labels(batch["obs"])
    reward = (label==batch["actions"]).float()
    assert not (reward.bool() & batch["raw_rewards"].bool()).any()
    assert .12 < float(reward.mean()) < .22
    adv = cue.targets.zero_gae(reward,batch["dones"],batch["shape"],cfg)
    assert not batch["values"].any() and adv.var()>1e-8
    return dict(batch,raw_rewards=reward,rewards=reward,advantages=adv,returns=adv)


def orient(score,goal):
    if goal=="novel":
        return score
    pair = score["probability"]
    d = [pair[0][1]-pair[1][1],pair[1][0]-pair[0][0]]
    assert mean(d)==-score["interaction"]
    return dict(score,directions=d,interaction=mean(d),correct=mean((pair[0][1],pair[1][0])))


def bundles(folder):
    view = memoryview((folder/runner.SNAPSHOTS).read_bytes())
    for g in GOALS:
        for b in BODIES:
            name = f"{g}_{b}"
            n = int.from_bytes(view[:8],"little")
            assert 0 < n <= len(view)-8
            snap = torch.load(io.BytesIO(view[8:8+n]),weights_only=True,map_location="cpu")
            view = view[8+n:]
            assert set(snap)=={f"{name}_u{t}" for t in cue.POINTS}
            yield g,b,snap
    assert not view


def verify(folder,row):
    assert row["identity"]==contract() and row["config_sha256"]==config_hash(row["config"])
    assert digest(folder/"inputs.pt")==row["inputs_sha256"]
    if not row["logging"]:
        return
    index = folder/"artifacts.jsonl"
    assert digest(index)==row["index_sha256"]
    files = {x["path"]:x["sha256"] for x in map(json.loads,index.read_text(encoding="utf-8").splitlines())}
    assert all(digest(folder/p)==h for p,h in files.items())
    log = list(map(json.loads,(folder/"telemetry/actor_probe.jsonl").read_text(encoding="utf-8").splitlines()))
    for g,b,snap in bundles(folder):
        name = f"{g}_{b}"
        assert not snap[f"{name}_u0"]["optimizer"]["state"]
        final = snap[f"{name}_u32"]
        assert len(final["optimizer"]["state"])==4
        assert fingerprint({k:final[k] for k in ("model","optimizer")})==row["cells"][g][b]["state"]
        trace = [x for x in log if x["run_id"]==name]
        assert tuple(x["update"] for x in trace)==cue.POINTS
        assert all({k for k,v in r["layers"].items() if "adam_step" in v}=={"conv","fc"} for r in trace[1:])
    assert len(log)==len(GOALS)*len(BODIES)*len(cue.POINTS)


def experiment(job,seed,repeat,logging,technical):
    models,orig = sources(seed,technical)
    shas = {g:orig[g]["final_sha256"] for g in age.SOURCES}
    expected = dict(seed=seed,repeat=repeat,logging=logging,technical=technical,source_sha256=shas)
    if (job/"done.json").exists():
        folder,row = age.source_path(job)
        assert all(row[k]==v for k,v in expected.items())
        verify(folder,row)
        return row
    folder = job/f"attempt_{len(list(job.glob('attempt_*'))):03d}"
    folder.mkdir(parents=True)
    started = perf_counter()
    cfg = dict(cue.CFG,seed=seed)
    ecfg = dict(cfg,num_steps=1024,total_steps=8192)
    theta0 = models["native"]["theta0"]
    assert fingerprint(theta0)==fingerprint(models["useful"]["theta0"])
    head = cue.fixed.heads(theta0,seed)["initial"]
    namespace = ("cue-reversal",seed,repeat)
    seeds = [{k:seed_of(*namespace,i,k) for k in ("environment","cue","policy","shuffle")} for i in range(5)]
    order = seed_of(*namespace,"minibatch")
    rng = torch.get_rng_state().clone()
    batches = [cue.collect(cfg if i<4 else ecfg,folder,theta0,s) for i,s in enumerate(seeds)]
    goals = dict(novel=batches,reversed=[reverse(b,cfg) for b in batches])
    hashes = {g:[fingerprint(b) for b in stream] for g,stream in goals.items()}
    torch.save(dict(theta0=theta0,batches=batches),folder/"inputs.pt")
    prev = {}
    logger = cue.fixed.Logger(folder,cfg) if logging else None
    cells = {}
    for g,stream in goals.items():
        source = models[SOURCE_GOAL[g]]["model"]
        agent = runner.base.learner(cfg,folder,theta0)
        agent.model.load_state_dict(source)
        prev[g] = orient(cue.score(agent.model,batches[-1]["obs"],False),g)
        cells[g] = {}
        for name,weights in zip(BODIES,(theta0,source),strict=True):
            log = age.NamedLogger(logger,f"{g}_{name}") if logger else None
            cell = cue.cell("visible",folder,cfg,weights,head,stream,seeds,order,log)
            cells[g][name] = dict(cell,scores={p:orient(v,g) for p,v in cell["scores"].items()})
        assert cells[g]["fresh"]["scores"]["0"]==cells[g]["aged"]["scores"]["0"]
        assert cells[g]["fresh"]["generator"]==cells[g]["aged"]["generator"]
    if logger:
        logger.close()
    skill = {k:age.game_skill(ecfg,folder,m,theta0,seeds[-1])
             for k,m in (("native",models["native"]["model"]),("uniform",None))}
    assert torch.equal(torch.get_rng_state(),rng)
    assert {g:[fingerprint(b) for b in stream] for g,stream in goals.items()}==hashes
    row = dict(**expected,identity=contract(),config=cfg,config_sha256=config_hash(cfg),seeds=seeds,order=order,
               initial=prev,skill=skill,cells=cells,batch_hashes=hashes,inputs_sha256=digest(folder/"inputs.pt"),
               index_sha256=digest(folder/"artifacts.jsonl") if logging else None,seconds=perf_counter()-started)
    verify(folder,row)
    atomic_json(folder/"result.json",row)
    atomic_json(job/"done.json",dict(attempt=folder.name,sha256=digest(folder/"result.json")))
    print("PROBE",seed,repeat,technical,round(row["seconds"],1),flush=True)
    return row


def calibrate(pool):
    root = OUT/"calibration"
    trial = root/f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    age.launch(pool,[(trial/"warm"/f"s{s}",s,0,b,True) for s,b in zip(TECH,(True,False),strict=True)],experiment)
    samples = []
    for r in REPEATS:
        flags = (not r,bool(r))
        first,second = (age.launch(pool,[(trial/f"r{r}"/p/f"s{s}",s,r,b,True)
                                        for s,b in zip(TECH,m,strict=True)],experiment)
                        for p,m in (("a",flags),("b",flags[::-1])))
        paths = ("seed","repeat","source_sha256","seeds","batch_hashes","initial","skill","cells","order")
        samples.extend(age.timing(a,b,paths) for a,b in zip(first,second,strict=True))
    passed = age.passes(samples)
    atomic_json(root/"summary.json",dict(identity=contract(),attempt=trial.name,samples=samples,passed=passed))
    print("GATE",passed,[round(100*(r["on"]/r["off"]-1),2) for r in samples],flush=True)
    return passed


def summarize(rows):
    d = {(r["seed"],r["repeat"]):r for r in rows}
    assert len(d)==len(rows)==len(SEEDS)*len(REPEATS)
    def endpoint(s,r,g,b):
        return d[s,r]["cells"][g][b]["scores"]["32"]
    stat = cue.fixed.baseline.interval
    deficits = {g:[[endpoint(s,r,g,"fresh")["interaction"]-endpoint(s,r,g,"aged")["interaction"]
                    for r in REPEATS] for s in SEEDS] for g in GOALS}
    effects = {g:stat(x) for g,x in deficits.items()}
    difference = stat([[x-y for x,y in zip(a,b,strict=True)] for a,b in zip(deficits["novel"],deficits["reversed"],strict=True)])
    initial = {g:stat([[d[s,r]["initial"][g]["interaction"] for r in REPEATS] for s in SEEDS]) for g in GOALS}
    fresh = {g:stat([[endpoint(s,r,g,"fresh")["interaction"] for r in REPEATS] for s in SEEDS]) for g in GOALS}
    directional = {g:sum(all(mean(endpoint(s,r,g,"fresh")["directions"][i] for r in REPEATS)>0
                          for i in (0,1)) for s in SEEDS) for g in GOALS}
    useful_count = sum(x < -.40 for x in initial["reversed"]["per_history"])
    native_count = sum(mean(d[s,r]["skill"]["native"]["mean_return"]-d[s,r]["skill"]["uniform"]["mean_return"]
                            for r in REPEATS)>0 for s in SEEDS)
    cases = [dict(seed=s,shift=g,deficit=effects[g]["per_history"][i],startup=initial[g]["per_history"][i])
             for i,s in enumerate(SEEDS) for g in GOALS]
    key = lambda r:(r["startup"],r["seed"],r["shift"])
    for c in cases:
        c["diagnostic"] = "full" if c["deficit"]>MARGIN else "adapter"
        c["context_start"] = c["pooled_start"] = "adapter"
    for g in GOALS:
        block = [c for c in cases if c["shift"]==g]
        for c in sorted(block,key=key)[:sum(c["diagnostic"]=="full" for c in block)]:
            c["context_start"] = "full"
    for c in sorted(cases,key=key)[:sum(c["diagnostic"]=="full" for c in cases)]:
        c["pooled_start"] = "full"
    disagree = {k:sorted({c["seed"] for c in cases if c["diagnostic"]!=c[k]}) for k in ("context_start","pooled_start")}
    baseline_ok = all(fresh[g]["ci95"][0]>MARGIN and directional[g]>=5 for g in GOALS) and useful_count>=5 and native_count>=5
    return dict(effects=effects,difference=difference,startup_effects=initial,fresh=fresh,directional=directional,
                useful_sources=useful_count,native_sources=native_count,choices=cases,disagreements=disagree,
                live_eligible=baseline_ok and len(disagree["context_start"])>=MIN_DISAGREEMENTS)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("calibrate","sources","diagnose"))
    args = p.parse_args()
    runner.worker_init()
    path = OUT/"dependency_manifest.json"
    if not path.exists():
        atomic_json(path,contract())
    assert read(path)==contract()
    with ProcessPoolExecutor(max_workers=2,initializer=runner.worker_init) as pool:
        if args.phase=="calibrate":
            if not calibrate(pool):
                raise SystemExit(1)
            return
        gate_path = OUT/"calibration/summary.json"
        gate = read(gate_path)
        assert gate["identity"]==contract() and gate["passed"] and age.passes(gate["samples"])
        source_path = OUT/"sources.json"
        if args.phase=="sources":
            rows = age.launch(pool,[(OUT/"sources"/f"s{s}"/g,s,g,age.TRAIN,True) for s in SEEDS for g in age.SOURCES],age.source)
            assert {(r["seed"],r["goal"]) for r in rows}=={(s,g) for s in SEEDS for g in age.SOURCES}
            assert all(r["logging"] and r["steps"]==age.TRAIN for r in rows)
            for s in SEEDS:
                sources(s,False)
            atomic_json(source_path,dict(identity=contract(),rows=rows))
            return
        book = read(source_path)
        assert book["identity"]==contract()
        for r in book["rows"]:
            _, current = age.source_path(OUT/"sources"/f"s{r['seed']}"/r["goal"])
            assert r==current and r["steps"]==age.TRAIN and r["logging"]
        rows = age.launch(pool,[(OUT/"science"/f"s{s}/r{r}",s,r,True,False) for r in REPEATS for s in SEEDS],experiment)
        result = summarize(rows)
        atomic_json(OUT/"summary.json",dict(identity=contract(),rows=rows,sources_sha256=digest(source_path),
                    gate_sha256=digest(gate_path),**result))
        print("RESULT",result["live_eligible"],json.dumps({k:v for k,v in result.items() if k!="choices"}),flush=True)


if __name__=="__main__":
    main()
