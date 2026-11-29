"""Test full body reinitialization with matched live starts on the reverse cue map."""

import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean
from time import perf_counter

import torch

from causal_trainability import hybrids
from causal_trainability.ppo_minatar import seed_of
from causal_trainability.telemetry import Telemetry, code_revision, config_hash, record_artifact
from scripts import sprint07_cue_history_cross as cross
from scripts import sprint07_cue_reversal_live as live

age, cue, runner = live.age, live.cue, live.runner
read, digest, atomic_json, fingerprint = age.read, age.digest, age.atomic_json, age.fingerprint
OUT = age.ROOT / "runs/causal-trainability/sprint07_cue_body_reset_v1"
PROTOCOL = age.ROOT / "notes/sprint07_cue_body_reset.md"
PRIOR = age.ROOT / "research/results/sprint07-cue-history-cross"
SEEDS, TECH, REPEATS, HISTORIES = live.SEEDS, live.TECH, live.REPEATS, cross.HISTORIES
ARMS = (*HISTORIES, "reset")
GOAL, STEPS, CAL_STEPS, MARGIN = "reversed", 32768, 16384, .02


class UniformDelta(torch.nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core
        self.anchor = copy.deepcopy(core).requires_grad_(False)

    def forward(self, obs):
        logits, values = self.core(obs)
        with torch.no_grad():
            old_logits, old_values = self.anchor(obs)
        return logits - old_logits, values - old_values

    def features(self, obs):
        return self.core.features(obs)

    def layers(self):
        return dict(self.core.layers(), anchors=list(self.anchor.parameters()))


@lru_cache(maxsize=1)
def archived_cross():
    manifest = read(PRIOR / "manifest.json")
    for name, sha in manifest["files"].items():
        assert digest(PRIOR / name) in {sha, manifest["git_lf_files"][name]}
    assert manifest["prior_manifest_sha256"] == digest(live.PUBLISHED / "manifest.json")
    rows = read(PRIOR / "summary.json")["rows"]
    out = {(row["seed"], row["repeat"]): row for row in rows}
    assert len(out) == len(rows) == len(SEEDS) * len(REPEATS)
    return out


@lru_cache(maxsize=1)
def contract():
    files = dict(script=__file__, protocol=PROTOCOL, cross=cross.__file__, live=live.__file__,
                 raw_metrics=live.live.__file__, reversal=live.reversal.__file__, source=age.__file__,
                 cue=cue.__file__, stream=runner.__file__, prior=PRIOR / "manifest.json",
                 source_archive=live.PUBLISHED / "manifest.json")
    return dict(files={k: digest(v) for k,v in files.items()}, revision=code_revision(),
                arms=list(ARMS), seeds=list(SEEDS), repeats=list(REPEATS), tech=list(TECH),
                steps=STEPS, cal_steps=CAL_STEPS, goal=GOAL, margin=MARGIN)


@lru_cache(maxsize=3)
def sources(seed, technical):
    records = {h: live.source(seed, g, technical) for g,h in live.reversal.SOURCE_GOAL.items()}
    theta0 = records["native"][0]["theta0"]
    assert fingerprint(theta0) == fingerprint(records["useful"][0]["theta0"])
    native_cfg,useful_cfg = (dict(records[h][1]["config"],run_name=None) for h in HISTORIES)
    assert native_cfg == useful_cfg
    hashes = {h: records[h][1]["final_sha256"] for h in HISTORIES}
    if not technical:
        assert all(hashes == archived_cross()[seed,r]["source_sha256"] for r in REPEATS)
    return theta0, records, hashes


def make_agent(folder, seed, repeat, arm, technical):
    theta0, records, _ = sources(seed, technical)
    saved, row = records["native" if arm == "reset" else arm]
    steps = CAL_STEPS if technical else STEPS
    cfg = dict(row["config"], total_steps=steps, run_name=arm, run_kind="s07_cue_body_reset", cue_mapping=GOAL,
               telemetry_every=steps//2048, snapshot_fractions=[0., .5, 1.], checkpoint_fractions=[0., 1.])
    keys = ("environment", "cue", "policy", "eval_env", "eval_cue", "eval_policy")
    seeds = {k: seed_of("s07-cue-body-reset",seed,repeat,k) for k in keys}
    with torch.random.fork_rng(devices=[]):
        agent = live.Agent(cfg, folder)
    weights = dict(theta0 if arm == "reset" else saved["model"])
    weights.update({k: v for k,v in theta0.items() if k.startswith("actor.")})
    weights.update({k: torch.zeros_like(v) for k,v in theta0.items() if k.startswith("critic.")})
    agent.model.load_state_dict(weights)
    agent.theta0 = theta0
    agent.model = UniformDelta(agent.model)
    agent.envs = live.reward_vec(cfg,seeds["environment"],seeds["cue"],GOAL)
    agent.obs = torch.tensor(agent.envs.observations())
    agent.generator.manual_seed(seeds["policy"])
    assert {id(p) for g in agent.optimizer.param_groups for p in g["params"]} == {
        id(p) for p in agent.model.parameters() if p.requires_grad}
    return agent, seeds


def verify(folder, row):
    cfg = row["config"]
    assert row["identity"] == contract() and config_hash(cfg) == row["config_sha256"]
    for name in ("artifacts", "checkpoints"):
        path = folder / f"{name}.jsonl"
        assert digest(path) == row[f"{name}_sha256"]
        entries = {x["path"]: x["sha256"] for x in map(json.loads,path.read_text(encoding="utf-8").splitlines())}
        assert all(digest(folder/p) == h for p,h in entries.items())
        if name == "checkpoints":
            assert set(entries) == {"checkpoints/age0.00.pt", "checkpoints/age1.00.pt"}
            continue
        assert {"theta0.pt", "raw_rewards.pt", "final.pt"} <= entries.keys() and entries["final.pt"] == row["final_sha256"]
        if row["logging"]:
            arm = row["arm"]
            half = cfg["telemetry_every"]
            trace = f"telemetry/{arm}.jsonl"
            assert {"runs_index.jsonl", "telemetry/initial.jsonl", trace,
                    *(f"snapshots/{arm}_u{i}.pt" for i in (0,half,2*half))} <= entries.keys()
            rows = list(map(json.loads,(folder/trace).read_text(encoding="utf-8").splitlines()))
            assert [r["update"] for r in rows] == [half,2*half]
            assert all({k for k,v in r["layers"].items() if "adam_step" in v} == {"conv", "fc", "actor", "critic"}
                       for r in rows)
    raw = torch.load(folder / "raw_rewards.pt", weights_only=True)
    assert raw.numel() == cfg["total_steps"] and fingerprint(raw) == row["raw_sha256"]
    assert live.live.density(raw) == {k: row[k] for k in ("windows", "auc")}


def replay(folder, seed, repeat, arm, technical, final, raw):
    first,last = (hybrids.load(folder,tag) for tag in ("age0.00", "age1.00"))
    learner,_ = make_agent(folder / "audit", seed, repeat, arm, technical)
    assert not first["optimizer"]["state"]
    assert fingerprint(first["model"]) == fingerprint(learner.model.state_dict())
    for k,v in first["model"].items():
        if k.startswith("anchor."):
            assert torch.equal(v,final["model"][k])
    with torch.no_grad():
        result = learner.model(first["rollout"]["obs"])
        assert all(not torch.count_nonzero(v) for v in result)
    replayed = learner.rollout()
    assert fingerprint(replayed) == fingerprint(first["rollout"])
    assert torch.equal(learner.generator.get_state(),first["generator"])
    for batch, rewards in ((first["rollout"], raw[0]), (last["rollout"], raw[-1])):
        assert torch.equal((live.labels(batch["obs"],GOAL) == batch["actions"]).to(torch.uint8), rewards)
    state = age.transfer.replay_last(learner,last)
    assert fingerprint(dict(state,theta0=learner.theta0)) == fingerprint(final)
    return dict(first_rollout=fingerprint(replayed),first_rng=fingerprint(first["generator"]),
                initial_function=fingerprint(result),successor=fingerprint(learner.rollout()))


def branch(job, seed, repeat, arm, logging, technical):
    _,_,hashes = sources(seed,technical)
    expected = dict(seed=seed, repeat=repeat, arm=arm, logging=logging, technical=technical, source_sha256=hashes)
    if (job / "done.json").exists():
        folder,row = age.source_path(job)
        assert all(row[k] == v for k,v in expected.items())
        verify(folder,row)
        return row
    folder = job / f"attempt_{len(list(job.glob('attempt_*'))):03d}"
    folder.mkdir(parents=True)
    agent,seeds = make_agent(folder,seed,repeat,arm,technical)
    cfg = agent.cfg
    rng = torch.get_rng_state().clone()
    theta_path = folder / "theta0.pt"
    torch.save(agent.theta0,theta_path)
    record_artifact(folder,theta_path,"theta0")
    started = perf_counter()
    initial = Telemetry(folder,"initial",agent.model.layers(),agent.optimizer,
                        meta=dict(config_hash=config_hash(cfg)),enabled=logging)
    initial.step(0,force=True)
    initial.close()
    agent.train(telemetry_enabled=logging)
    seconds = perf_counter() - started
    assert agent.global_step == cfg["total_steps"]
    if logging:
        record_artifact(folder,folder / "runs_index.jsonl","runs_index")
    raw = torch.stack(agent.raw)
    final = dict(age.transfer.state(agent),theta0=agent.theta0)
    for name,data in (("raw_rewards",raw),("final",final)):
        path = folder / f"{name}.pt"
        torch.save(data,path)
        record_artifact(folder,path,name)
    paired = replay(folder,seed,repeat,arm,technical,final,raw)
    assert paired["successor"] == fingerprint(agent.rollout())
    evaluation = None if technical else live.evaluate(folder,cfg,agent.model,seeds,GOAL,live.reference(seed,repeat))
    assert torch.equal(torch.get_rng_state(),rng)
    row = dict(**expected, **paired, **live.live.density(raw), identity=contract(), config=cfg,
               config_sha256=config_hash(cfg), seeds=seeds, evaluation=evaluation, seconds=seconds,
               final_sha256=digest(folder / "final.pt"), final_fingerprint=fingerprint(final), raw_sha256=fingerprint(raw),
               artifacts_sha256=digest(folder / "artifacts.jsonl"), checkpoints_sha256=digest(folder / "checkpoints.jsonl"))
    verify(folder,row)
    atomic_json(folder / "result.json",row)
    atomic_json(job / "done.json",dict(attempt=folder.name,sha256=digest(folder / "result.json")))
    print("RESET", seed, repeat, arm, technical, round(seconds,1),flush=True)
    return row


def calibrate(pool):
    root = OUT / "calibration"
    attempt = root / f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    age.launch(pool, [(attempt / "warm" / f"s{s}",s,9,"reset",True,True) for s in TECH],branch)
    groups = {}
    for arm in ARMS:
        records = []
        for r in REPEATS:
            flags = (not r,bool(r))
            a,b = (age.launch(pool, [(attempt / arm / f"r{r}" / p / f"s{s}",s,r,arm,on,True)
                                      for s,on in zip(TECH,mask,strict=True)],branch)
                   for p,mask in (("a",flags),("b",flags[::-1])))
            keys = ("config", "seeds", "first_rollout", "first_rng", "initial_function", "successor", "final_fingerprint", "raw_sha256")
            records.extend(age.timing(x,y,keys) for x,y in zip(a,b,strict=True))
        groups[arm] = records
    passed = all(age.passes(records) for records in groups.values())
    atomic_json(root / "summary.json",dict(identity=contract(),passed=passed,groups=groups))
    print("GATE", passed, {k:[round(100*(x["on"]/x["off"]-1),2) for x in v] for k,v in groups.items()},flush=True)
    return passed


def choices():
    cross_rows = archived_cross()
    _,old,_ = live.archive()
    cases = []
    quotas = {}
    for h in HISTORIES:
        group = []
        for s in SEEDS:
            rows = [cross_rows[s,r] for r in REPEATS]
            deficits = {p: mean(row["fresh"][GOAL][p]["interaction"] - row["cells"][GOAL][h]["scores"][p]["interaction"]
                                for row in rows) for p in ("8","32")}
            goal = GOAL if h == "useful" else "novel"
            startup = mean(old[s,r]["initial"][goal]["interaction"] for r in REPEATS) * (1 if h == "useful" else -1)
            group.append(dict(seed=s,history=h,deficits=deficits,startup=startup,diagnostic=deficits["32"] > MARGIN,
                              short=False,start=False))
        quotas[h] = quota = sum(c["diagnostic"] for c in group)
        for name,key in (("short",lambda c:-c["deficits"]["8"]),("start",lambda c:c["startup"])):
            for c in sorted(group,key=lambda c:(key(c),c["seed"]))[:quota]:
                c[name] = True
        cases.extend(group)
    return dict(cases=cases,quotas=quotas,prior_sha256=digest(PRIOR / "summary.json"))


def summarize(rows, rules):
    by = {(r["seed"],r["repeat"],r["arm"]):r for r in rows}
    assert len(by) == len(rows) == len(SEEDS)*len(REPEATS)*len(ARMS)
    for (s,r,a),row in by.items():
        assert all(row[k] == by[s,r,"reset"][k] for k in ("first_rollout","first_rng","initial_function","seeds"))
    stat = cue.fixed.baseline.interval
    measures = dict(auc=lambda x:x["auc"],early=lambda x:x["windows"][0],late=lambda x:x["windows"][-1],
                    final=lambda x:x["evaluation"]["rate"],interaction=lambda x:x["evaluation"]["cue"]["interaction"])
    outcomes, gains = {}, {}
    for name,value in measures.items():
        delta = {h:[[value(by[s,r,"reset"])-value(by[s,r,h]) for r in REPEATS] for s in SEEDS] for h in HISTORIES}
        native,useful = (delta[h] for h in HISTORIES)
        outcomes[name] = dict(**{h:stat(d) for h,d in delta.items()},
                              excess_native=stat([[a-b for a,b in zip(x,y,strict=True)] for x,y in zip(native,useful,strict=True)]))
        if name == "auc":
            gains = delta
    assignments = {(c["seed"],c["history"]):c for c in rules["cases"]}
    comparisons = {}
    for rule in ("start","short","random","keep","reset"):
        def contrast(s,i,r,h):
            c = assignments[s,h]
            q = dict(random=rules["quotas"][h]/len(SEEDS),keep=0,reset=1)
            return gains[h][i][r]*(int(c["diagnostic"])-q.get(rule,c.get(rule)))
        comparisons[rule] = stat([[mean(contrast(s,i,r,h) for h in HISTORIES) for r in REPEATS]
                                  for i,s in enumerate(SEEDS)])
    stable = {h:dict(positive=[s for s,g in zip(SEEDS,d,strict=True) if min(g)>MARGIN],
                     negative=[s for s,g in zip(SEEDS,d,strict=True) if max(g)<-MARGIN]) for h,d in gains.items()}
    per_history = {h:[mean(x) for x in d] for h,d in gains.items()}
    oracle = {h:mean(max(0,g) for g in d)-max(0,mean(d)) for h,d in per_history.items()}
    cross_repeat = [mean(mean(x[1-r] if x[r]>0 else 0 for x in d)-max(0,mean(x[1-r] for x in d))
                         for d in gains.values()) for r in REPEATS]
    supported = any(min(len(v["positive"]),len(v["negative"]))>=2 for v in stable.values()) and min(cross_repeat)>MARGIN
    return dict(outcomes=outcomes,gains=gains,comparisons=comparisons,stable=stable,oracle_over_constant=oracle,
                repeat_transfer=cross_repeat,selection_pilot_passed=supported)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("calibrate","science"))
    args = parser.parse_args()
    runner.worker_init()
    path = OUT / "dependency_manifest.json"
    if not path.exists():
        atomic_json(path,contract())
    assert read(path) == contract()
    with ProcessPoolExecutor(max_workers=2,initializer=runner.worker_init) as pool:
        if args.phase == "calibrate":
            if not calibrate(pool):
                raise SystemExit(1)
            return
        gate_path = OUT / "calibration/summary.json"
        gate = read(gate_path)
        assert gate["identity"] == contract() and gate["passed"] and all(age.passes(v) for v in gate["groups"].values())
        path = OUT / "rules.json"
        rules = choices()
        if not path.exists():
            atomic_json(path,rules)
        assert read(path) == rules
        jobs = [(OUT / "science" / f"s{s}/r{r}" / a,s,r,a,True,False) for r in REPEATS for s in SEEDS for a in ARMS]
        rows = age.launch(pool,jobs,branch)
        result = summarize(rows,rules)
        atomic_json(OUT / "summary.json",dict(identity=contract(),gate_sha256=digest(gate_path),rules_sha256=digest(path),
                                             rows=rows,**result))
        print("RESULT",result["selection_pilot_passed"],json.dumps(result["outcomes"]["auc"]),flush=True)


if __name__ == "__main__":
    main()
