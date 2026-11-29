"""Live cue adaptation with a task-local offset on the fifth input channel."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean
from time import perf_counter

import torch
from torch.nn.utils import parametrize

from causal_trainability import hybrids
from causal_trainability.telemetry import Telemetry, code_revision, config_hash, record_artifact
from scripts import sprint07_cue_retention as retention

live, age, cue, runner = retention.live, retention.age, retention.cue, retention.runner
read, digest, atomic_json, fingerprint = retention.read, retention.digest, retention.atomic_json, retention.fingerprint
OUT = live.ROOT/"runs/causal-trainability/sprint07_cue_adapter_v1"
PROTOCOL = live.ROOT/"notes/sprint07_cue_adapter.md"
PUBLISHED = live.ROOT/"research/results/sprint07-cue-retention"
STEPS, SEEDS, TECH, REPEATS = live.STEPS, live.SEEDS, live.TECH, live.REPEATS
ARMS = ("head", "adapter", "full")
BASE_WEIGHT = "core.conv.parametrizations.weight.original"
DELTA = "core.conv.parametrizations.weight.0.delta"
MARGIN, CHANNEL = .02, cue.CHANNEL


class CueDelta(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        assert weight.shape[1]==CHANNEL+1
        self.delta = torch.nn.Parameter(torch.zeros_like(weight[:,CHANNEL:CHANNEL+1]))

    def forward(self, weight):
        return torch.cat((weight[:,:CHANNEL], weight[:,CHANNEL:CHANNEL+1] + self.delta),dim=1)


class Adapted(torch.nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core
        parametrize.register_parametrization(core.conv,"weight",CueDelta(core.conv.weight))

    def forward(self, obs):
        return self.core(obs)

    def features(self, obs):
        return self.core.features(obs)

    def layers(self):
        layer = self.core.conv.parametrizations.weight
        return dict(self.core.layers(),conv=[layer.original,self.core.conv.bias],adapter=[layer[0].delta])


@lru_cache(maxsize=1)
def archive():
    manifest = read(PUBLISHED/"manifest.json")
    for n,h in manifest["files"].items():
        assert digest(PUBLISHED/n) in {h, manifest["git_lf_files"][n]}
    assert digest(retention.OUT/"summary.json")==manifest["raw_summary_sha256"]
    old = read(retention.OUT/"summary.json")
    gate = read(retention.OUT/"calibration/summary.json")
    assert digest(retention.OUT/"calibration/summary.json")==old["gate_sha256"]
    assert old["identity"]==gate["identity"] and gate["passed"]
    assert old["identity"]["seeds"]==list(SEEDS) and old["identity"]["steps"]==STEPS
    return {(r["seed"],r["repeat"]):r for r in old["rows"]}, gate["attempt"], old["identity"]


@lru_cache(maxsize=1)
def contract():
    paths = dict(script=__file__,protocol=PROTOCOL,retention=retention.__file__,live=live.__file__,
                 age=age.__file__,frozen=PUBLISHED/"manifest.json",full=retention.PUBLISHED/"manifest.json")
    return dict(files={k:digest(v) for k,v in paths.items()},revision=code_revision(),steps=STEPS,
                seeds=list(SEEDS),repeats=list(REPEATS),arms=list(ARMS),margin=MARGIN)


def controls(seed,repeat,technical):
    frozen,attempt,identity = archive()
    if technical:
        phase = "a" if (not repeat,bool(repeat))[TECH.index(seed)] else "b"
        folder,row = age.source_path(retention.OUT/"calibration"/attempt/f"r{repeat}"/phase/f"s{seed}")
    else:
        folder,row = age.source_path(retention.OUT/"science"/f"s{seed}/r{repeat}")
        assert row==frozen[seed,repeat]
    assert (row["identity"],row["seed"],row["repeat"],row["logging"]) == (identity,seed,repeat,True)
    full_folder,full = retention.comparison(seed,repeat,technical)
    assert row["trainable_sha256"]==digest(full_folder/"result.json")
    assert all(row[k]==full[k] for k in ("config","source_sha256","first_rollout","initial_function"))
    return (row,full),dict(head=digest(folder/"result.json"),full=row["trainable_sha256"])


def make_agent(folder,seed,repeat,source):
    agent,seeds = retention.make_agent(folder,seed,repeat,source,True)
    agent.model = Adapted(agent.model)
    params = [p for p in agent.model.parameters() if p.requires_grad]
    cfg = agent.cfg
    agent.optimizer = torch.optim.Adam(params,lr=cfg["lr"],eps=cfg["adam_eps"])
    return agent,seeds


def plain_state(saved, enabled):
    model = {k[5:]:v for k,v in saved.items() if k.startswith("core.") and not k.startswith("core.conv.parametrizations.")}
    w = saved[BASE_WEIGHT].clone()
    if enabled:
        w[:,CHANNEL:CHANNEL+1] += saved[DELTA]
    return dict(model,**{"conv.weight":w})


def verify_frozen(first,last,source):
    assert not first["model"][DELTA].any()
    live.verify_initial(dict(first,model=plain_state(first["model"],False)),source,"actor")
    core = plain_state(last["model"],False)
    assert all(torch.equal(v,source[0]["model"][k]) for k,v in core.items() if k.startswith(retention.BODY))
    assert torch.equal(plain_state(last["model"],True)["conv.weight"][:,:CHANNEL],core["conv.weight"][:,:CHANNEL])
    assert last["model"][DELTA].numel()==144 and last["model"][DELTA].norm()>0
    assert len(last["optimizer"]["state"])==5
    return core


def verify(folder,row):
    assert row["identity"]==contract() and row["config_sha256"]==config_hash(row["config"])
    for stem in ("artifacts","checkpoints"):
        index = folder/f"{stem}.jsonl"
        assert digest(index)==row[f"{stem}_sha256"]
        paths = {x["path"]:x["sha256"] for x in map(json.loads,index.read_text(encoding="utf-8").splitlines())}
        assert all(digest(folder/p)==h for p,h in paths.items())
        if stem=="checkpoints":
            assert set(paths)=={"checkpoints/age0.00.pt","checkpoints/age1.00.pt"}
        else:
            assert {"theta0.pt","raw_rewards.pt","final.pt"} <= paths.keys() and paths["final.pt"]==row["final_sha256"]
            if row["logging"]:
                trace = "telemetry/actor.jsonl"
                assert {trace,"telemetry/initial.jsonl","runs_index.jsonl",*[f"snapshots/actor_u{u}.pt" for u in (0,16,32)]} <= paths.keys()
                data = list(map(json.loads,(folder/trace).read_text(encoding="utf-8").splitlines()))
                assert [r["update"] for r in data]==[16,32]
                assert all(set(r["layers"])=={"conv","fc","actor","critic","adapter"} and
                           {k for k,v in r["layers"].items() if "adam_step" in v}=={"actor","critic","adapter"} for r in data)
    raw = torch.load(folder/"raw_rewards.pt",weights_only=True)
    assert raw.numel()==STEPS and fingerprint(raw)==row["raw_sha256"]
    assert live.density(raw)=={k:row[k] for k in ("windows","auc")}


def branch(job,seed,repeat,logging,technical):
    source = live.load_source(seed,technical)
    (head,full), lineage = controls(seed,repeat,technical)
    source_sha = source[1]["final_sha256"]
    assert source_sha==head["source_sha256"]==full["source_sha256"]
    expected = dict(seed=seed,repeat=repeat,logging=logging,technical=technical,source_sha256=source_sha,lineage=lineage)
    if (job/"done.json").exists():
        folder,row = age.source_path(job)
        assert all(row[k]==v for k,v in expected.items())
        verify(folder,row)
        return row
    folder = job/f"attempt_{len(list(job.glob('attempt_*'))):03d}"
    folder.mkdir(parents=True)
    agent,seeds = make_agent(folder,seed,repeat,source)
    cfg = agent.cfg
    assert cfg==head["config"] and all(head["seeds"][k]==v for k,v in seeds.items())
    rng = torch.get_rng_state().clone()
    torch.save(agent.theta0,folder/"theta0.pt")
    record_artifact(folder,folder/"theta0.pt","theta0")
    t = perf_counter()
    logger = Telemetry(folder,"initial",agent.model.layers(),agent.optimizer,
                       meta=dict(kind="s07_cue_adapter",config_hash=config_hash(cfg)),enabled=logging)
    logger.step(0,force=True)
    logger.close()
    agent.train(telemetry_enabled=logging)
    elapsed = perf_counter()-t
    assert agent.global_step==STEPS
    if logging:
        record_artifact(folder,folder/"runs_index.jsonl","runs_index")
    raw = torch.stack(agent.raw)
    torch.save(raw,folder/"raw_rewards.pt")
    record_artifact(folder,folder/"raw_rewards.pt","raw_rewards")
    final = dict(**live.transfer.state(agent),theta0=agent.theta0)
    torch.save(final,folder/"final.pt")
    record_artifact(folder,folder/"final.pt","final")
    first,last = (hybrids.load(folder,tag) for tag in ("age0.00","age1.00"))
    plain = verify_frozen(first,final,source)
    assert head["first_rollout"]==fingerprint(first["rollout"]) and full["first_rng"]==fingerprint(first["generator"])
    replay,_ = make_agent(folder/"resume",seed,repeat,source)
    with torch.no_grad():
        initial = fingerprint(replay.model(first["rollout"]["obs"]))
    assert initial==head["initial_function"]
    assert fingerprint(live.transfer.replay_last(replay,last))==fingerprint(live.transfer.state(agent))
    successor = fingerprint(replay.rollout())
    assert successor==fingerprint(agent.rollout())
    ev = {}
    if not technical:
        obs = cue.collect(dict(cue.CFG,seed=seed),folder,agent.theta0,full["seeds"]["reference_seeds"])["obs"]
        ev["new"] = retention.eval_model(folder,cfg,plain_state(final["model"],True),seeds,True,obs)
        with torch.no_grad():
            assert ev["new"]["cue"]==cue.score(agent.model,obs,False)
        source_model = source[0]["model"]
        old = {k:(source_model[k] if k.startswith(("actor.","critic.")) else v) for k,v in plain.items()}
        assert fingerprint(old)==fingerprint(source_model)
        ev["old"] = retention.eval_model(folder,cfg,old,seeds,False)
        assert ev["old"]==head["evaluation"]["old"]
    assert torch.equal(torch.get_rng_state(),rng)
    row = dict(**expected,identity=contract(),config=cfg,config_sha256=config_hash(cfg),seeds=seeds,evaluation=ev,
               first_rollout=head["first_rollout"],initial_function=initial,successor=successor,
               final_fingerprint=fingerprint(final),delta_norm=float(final["model"][DELTA].norm()),
               raw_sha256=fingerprint(raw),final_sha256=digest(folder/"final.pt"),seconds=elapsed,
               artifacts_sha256=digest(folder/"artifacts.jsonl"),checkpoints_sha256=digest(folder/"checkpoints.jsonl"),
               **live.density(raw))
    verify(folder,row)
    atomic_json(folder/"result.json",row)
    atomic_json(job/"done.json",dict(attempt=folder.name,sha256=digest(folder/"result.json")))
    print("BRANCH",seed,repeat,logging,round(elapsed,2),flush=True)
    return row


def calibrate(pool):
    root = OUT/"calibration"
    attempt = root/f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    age.launch(pool,[(attempt/"warm"/f"s{s}",s,0,True,True) for s in TECH],branch)
    samples = []
    for r in REPEATS:
        flags = (not r,bool(r))
        first,second = (age.launch(pool,[(attempt/f"r{r}"/p/f"s{s}",s,r,b,True)
                                        for s,b in zip(TECH,m,strict=True)],branch)
                        for p,m in (("a",flags),("b",flags[::-1])))
        fields = ("seed","repeat","config","seeds","first_rollout","initial_function","final_fingerprint","raw_sha256","successor")
        samples.extend(age.timing(a,b,fields) for a,b in zip(first,second,strict=True))
    passed = age.passes(samples)
    atomic_json(root/"summary.json",dict(identity=contract(),attempt=attempt.name,passed=passed,samples=samples))
    print("GATE",passed,[round(100*(r["on"]/r["off"]-1),2) for r in samples],flush=True)
    return passed


def planned_rules():
    data = live.archive()[1]
    assert data["identity"]["seeds"]==list(SEEDS)
    d = dict(zip(SEEDS,data["effects"]["deficit"]["per_history"],strict=True))
    full = retention.archive()[2]
    initial = {s:mean(full[s,r,"adam"]["evaluation"]["before"]["cue"]["interaction"] for r in REPEATS) for s in SEEDS}
    n = sum(x>MARGIN for x in d.values())
    low = sorted(SEEDS,key=lambda s:(initial[s],s))[:n]
    rows = [dict(seed=s,deficit=d[s],initial=initial[s],diagnostic="full" if d[s]>MARGIN else "adapter",
                 startup="full" if s in low else "adapter") for s in SEEDS]
    return dict(rows=rows,full_count=n,archive_sha256=digest(age.OUT/"summary.json"))


def summarize(rows,rules):
    new = {(r["seed"],r["repeat"]):r for r in rows}
    head = archive()[0]
    full = retention.archive()[2]
    assert len(rows)==len(new)==12 and new.keys()==head.keys()
    scheduled = {r["seed"]:r for r in rules["rows"]}
    fields = {"auc":lambda r:r["auc"],"early":lambda r:r["windows"][0],"late":lambda r:r["windows"][-1]}
    outcomes = {}
    for s,r in new:
        peers = dict(head=head[s,r],adapter=new[s,r],full=full[s,r,"actor"])
        values = {arm:{m:fn(row) for m,fn in fields.items()} for arm,row in peers.items()}
        for arm,row in peers.items():
            e = row["evaluation"]["after" if arm=="full" else "new"]
            values[arm].update(correct=e["correct"],interaction=e["cue"]["interaction"])
        outcomes[s,r] = values
    basic = (("adapter","head"),("adapter","full"))
    choices = (("diagnostic","startup"),*((p,a) for p in ("diagnostic","startup") for a in ARMS))
    def value(s,r,arm,m):
        selected = scheduled[s].get(arm,arm)
        return outcomes[s,r][selected][m]
    stat = cue.fixed.baseline.interval
    effects = {m:{f"{a}_minus_{b}":stat([[value(s,r,a,m)-value(s,r,b,m) for r in REPEATS] for s in SEEDS])
                  for a,b in basic+(choices if m=="auc" else ())} for m in (*fields,"correct","interaction")}
    coeff = live.load_source(SEEDS[0],False)[0]["model"]
    size = {"head":0,"adapter":144,"full":sum(x.numel() for k,x in coeff.items() if k.startswith(retention.BODY))}
    for p in ("diagnostic","startup"):
        size[p] = mean(size[x[p]] for x in rules["rows"])
    gain,cost = (effects["auc"][f"adapter_minus_{a}"]["ci95"][0] for a in ("head","full"))
    return dict(effects=effects,representation_parameters=size,passed_both=gain>MARGIN and cost>-MARGIN,
                policy_disagreements=sum(r["startup"]!=r["diagnostic"] for r in rules["rows"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("calibrate","science"))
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
        rules = planned_rules()
        path = OUT/"rule.json"
        if not path.exists():
            atomic_json(path,rules)
        assert read(path)==rules
        rows = age.launch(pool,[(OUT/"science"/f"s{s}/r{r}",s,r,True,False) for r in REPEATS for s in SEEDS],branch)
        result = summarize(rows,rules)
        atomic_json(OUT/"summary.json",dict(identity=contract(),rows=rows,gate_sha256=digest(gate_path),
                    rule_sha256=digest(path),**result))
        print("RESULT",result["passed_both"],json.dumps(result["effects"]["auc"]),flush=True)


if __name__=="__main__":
    main()
