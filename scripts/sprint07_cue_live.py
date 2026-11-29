"""Test cue-local resets during on-policy adaptation and evaluate retained skill."""
import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean
from time import perf_counter

import torch

from causal_trainability import hybrids
from causal_trainability.ppo_minatar import PPO, seed_of
from causal_trainability.telemetry import Telemetry, code_revision, config_hash, record_artifact
from scripts import sprint07_cue_age as age

cue, runner, transfer = age.cue, age.runner, age.transfer
read, digest, atomic_json, fingerprint = age.read, age.digest, age.atomic_json, age.fingerprint
ROOT = age.ROOT
OUT = ROOT / "runs/causal-trainability/sprint07_cue_live_v1"
PROTOCOL = ROOT / "notes/sprint07_cue_live.md"
PUBLISHED = ROOT / "research/results/sprint07-cue-age"
ARMS = ("continue", "adam", "actor", "cue", "cue_matched")
SEEDS, TECH, REPEATS = age.SEEDS, age.TECH, age.REPEATS
STEPS, WINDOW, EVAL_STEPS = 32768, 8192, 8192
ADAPT_MARGIN, SKILL_MARGIN = .02, .5


@lru_cache(maxsize=1)
def archive():
    manifest = read(PUBLISHED / "manifest.json")
    for name, sha in manifest["files"].items():
        assert digest(PUBLISHED / name) in {sha, manifest["git_lf_files"][name]}
        path = age.OUT / ("calibration/summary.json" if name == "calibration.json" else name)
        assert digest(path) == sha
    lineage, probes, gate = (read(age.OUT / n) for n in ("sources.json", "summary.json", "calibration/summary.json"))
    assert lineage["identity"] == probes["identity"] == gate["identity"] and gate["passed"]
    assert probes["source_sha256"] == digest(age.OUT / "sources.json")
    return {(r["seed"], r["goal"]): r for r in lineage["rows"]}, probes, gate


@lru_cache(maxsize=1)
def contract():
    deps = dict(script=__file__, protocol=PROTOCOL, age=age.__file__, cue=cue.__file__,
                transfer=transfer.__file__, archive=PUBLISHED / "manifest.json")
    return dict(files={k: digest(v) for k,v in deps.items()}, revision=code_revision(), arms=list(ARMS),
                seeds=list(SEEDS), repeats=list(REPEATS), steps=STEPS, eval_steps=EVAL_STEPS,
                adapt_margin=ADAPT_MARGIN, skill_margin=SKILL_MARGIN)


@lru_cache(maxsize=3)
def load_source(seed, technical):
    source_rows, prior, gate = archive()
    if technical:
        phase = "a" if seed == TECH[0] else "b"
        job = age.OUT / "calibration" / gate["attempt"] / "native/r0" / phase / f"s{seed}/native"
    else:
        job = age.OUT / "sources" / f"s{seed}/native"
    folder,row = age.source_path(job)
    assert (row["seed"],row["goal"],row["logging"],row["identity"]) == (seed,"native",True,prior["identity"])
    if not technical:
        assert source_rows[seed,"native"] == row
    path = folder / "final.pt"
    assert digest(path) == row["final_sha256"]
    state = torch.load(path, weights_only=True, map_location="cpu")
    assert fingerprint(state) == row["final_fingerprint"]
    return state,row


class MatchedCue(torch.nn.Module):
    def __init__(self, core, source):
        super().__init__()
        self.core = core
        self.anchor = copy.deepcopy(core).requires_grad_(False)
        self.source = source.requires_grad_(False)

    def forward(self, obs):
        logits,value = self.core(obs)
        with torch.no_grad():
            initial_logits,initial_value = self.anchor(obs)
            source_logits,source_value = self.source(obs)
        return source_logits + (logits-initial_logits), source_value + (value-initial_value)

    def features(self, obs):
        return self.core.features(obs)

    def layers(self):
        return dict(self.core.layers(), anchors=[*self.anchor.parameters(), *self.source.parameters()])


class CuePPO(PPO):
    def __init__(self, cfg, folder):
        super().__init__(cfg,folder)
        self.raw = []

    def rollout(self):
        batch = super().rollout()
        rewards = (cue.labels(batch["obs"]) == batch["actions"]).to(torch.uint8)
        assert torch.equal(rewards.float(),batch["raw_rewards"])
        self.raw.append(rewards)
        return batch


def make_agent(folder, seed, repeat, arm, source, steps):
    weights,row = source
    cfg = dict(row["config"], total_steps=steps, run_name=arm, run_kind="s07_cue_live",telemetry_every=16,
               snapshot_fractions=[0.,.5,1.], checkpoint_fractions=[0.,1.])
    seeds = {k:seed_of("cue-live",seed,repeat,k) for k in ("environment","cue","policy","eval_env","eval_cue","eval_policy","reference")}
    with torch.random.fork_rng(devices=[]):
        agent = CuePPO(cfg,folder)
    agent.model.load_state_dict(weights["model"])
    agent.theta0 = weights["theta0"]
    original = copy.deepcopy(agent.model) if arm == "cue_matched" else None
    with torch.no_grad():
        if arm == "actor":
            agent.model.actor.load_state_dict({k.removeprefix("actor."):v for k,v in agent.theta0.items() if k.startswith("actor.")})
        if arm in ("cue","cue_matched"):
            agent.model.conv.weight[:,cue.CHANNEL].copy_(agent.theta0["conv.weight"][:,cue.CHANNEL])
    if original is not None:
        agent.model = MatchedCue(agent.model,original)
    if arm == "continue":
        agent.optimizer.load_state_dict(copy.deepcopy(weights["optimizer"]))
    agent.envs = cue.CueVec(cfg,seeds["environment"],seeds["cue"],True)
    agent.obs = torch.tensor(agent.envs.observations())
    agent.generator.manual_seed(seeds["policy"])
    return agent,seeds


def evaluate(model, cfg, folder, seeds, reference):
    ecfg = dict(cfg,num_steps=EVAL_STEPS//cfg["num_envs"],total_steps=EVAL_STEPS)
    with torch.random.fork_rng(devices=[]):
        agent = PPO(ecfg,folder)
    agent.model = model
    values = {}
    for name,active in (("new",True),("old",False)):
        agent.envs = cue.CueVec(ecfg,seeds["eval_env"],seeds["eval_cue"],active)
        agent.obs = torch.tensor(agent.envs.observations())
        agent.generator.manual_seed(seeds["eval_policy"])
        batch = agent.rollout()
        if active:
            values["correct"] = float(batch["raw_rewards"].mean())
        else:
            assert agent.envs.finished
            values.update(skill=mean(r[0] for r in agent.envs.finished), episodes=len(agent.envs.finished))
    return dict(**values, cue=cue.score(model,reference,False))


def density(raw):
    data = raw.flatten()
    assert len(data)%WINDOW == 0 and not bool((data>1).any())
    windows = [float(x.double().mean()) for x in data.split(WINDOW)]
    return dict(windows=windows,auc=mean(windows))


def verify_initial(cp, source, arm):
    weights,_ = source
    original = weights["model"]
    expected = dict(original)
    if arm == "actor":
        expected.update({k:v for k,v in weights["theta0"].items() if k.startswith("actor.")})
    if arm in ("cue","cue_matched"):
        expected["conv.weight"] = original["conv.weight"].clone()
        expected["conv.weight"][:,cue.CHANNEL] = weights["theta0"]["conv.weight"][:,cue.CHANNEL]
    actual = cp["model"]
    if arm == "cue_matched":
        assert fingerprint({k[7:]:v for k,v in actual.items() if k.startswith("source.")}) == fingerprint(original)
        assert fingerprint({k[7:]:v for k,v in actual.items() if k.startswith("anchor.")}) == fingerprint(expected)
        actual = {k[5:]:v for k,v in actual.items() if k.startswith("core.")}
    assert fingerprint(actual) == fingerprint(expected)
    assert fingerprint(cp["theta0"]) == fingerprint(weights["theta0"])
    if arm == "continue":
        assert fingerprint(cp["optimizer"]) == fingerprint(weights["optimizer"])
    else:
        assert not cp["optimizer"]["state"]


def verify(folder,row):
    assert row["identity"] == contract() and row["config_sha256"] == config_hash(row["config"])
    for stem in ("artifacts","checkpoints"):
        path = folder/f"{stem}.jsonl"
        assert digest(path) == row[f"{stem}_sha256"]
        files = {r["path"]:r["sha256"] for r in map(json.loads,path.read_text(encoding="utf-8").splitlines())}
        assert all(digest(folder/p) == h for p,h in files.items())
        if stem == "checkpoints":
            assert set(files) == {"checkpoints/age0.00.pt","checkpoints/age1.00.pt"}
        else:
            assert {"theta0.pt","raw_rewards.pt","final.pt"} <= files.keys() and files["final.pt"] == row["final_sha256"]
            if row["logging"]:
                arm = row["arm"]
                n = row["steps"]//1024
                trace = f"telemetry/{arm}.jsonl"
                assert {"runs_index.jsonl","telemetry/initial.jsonl",trace,*[f"snapshots/{arm}_u{i}.pt" for i in (0,n//2,n)]} <= files.keys()
                data = list(map(json.loads,(folder/trace).read_text(encoding="utf-8").splitlines()))
                assert [x["update"] for x in data] == sorted(set(range(16,n+1,16)) | {n})
                for x in data:
                    assert set(x["layers"]) == set(row["layers"])
                    assert {k for k,v in x["layers"].items() if "adam_step" in v} == {"actor","critic","fc","conv"}
    raw = torch.load(folder/"raw_rewards.pt",weights_only=True)
    assert raw.numel() == row["steps"] and fingerprint(raw) == row["raw_sha256"]
    assert density(raw) == {k:row[k] for k in ("auc","windows")}


def branch(job,seed,repeat,arm,steps,logging,technical):
    source = load_source(seed,technical)
    source_sha = source[1]["final_sha256"]
    expected = dict(seed=seed,repeat=repeat,arm=arm,steps=steps,logging=logging,technical=technical,source_sha256=source_sha)
    if (job/"done.json").exists():
        folder,row = age.source_path(job)
        assert all(row[k] == v for k,v in expected.items())
        verify(folder,row)
        return row
    folder = job/f"attempt_{len(list(job.glob('attempt_*'))):03d}"
    folder.mkdir(parents=True)
    agent,seeds = make_agent(folder,seed,repeat,arm,source,steps)
    cfg = agent.cfg
    rng = torch.get_rng_state().clone()
    ev = {}
    if not technical:
        ref_cfg = dict(cue.CFG,seed=seed)
        ref_seeds = {k:seed_of("cue-live-reference",seeds["reference"],k) for k in ("environment","cue","policy")}
        reference = cue.collect(ref_cfg,folder,agent.theta0,ref_seeds)["obs"]
        seeds["reference_seeds"] = ref_seeds
        ev["before"] = evaluate(agent.model,cfg,folder,seeds,reference)
    torch.save(agent.theta0,folder/"theta0.pt")
    record_artifact(folder,folder/"theta0.pt","theta0")
    start = perf_counter()
    logger = Telemetry(folder,"initial",agent.model.layers(),agent.optimizer,
                       meta=dict(kind="cue_live_initial",config_hash=config_hash(cfg)),enabled=logging)
    logger.step(0,force=True)
    logger.close()
    agent.train(telemetry_enabled=logging)
    seconds = perf_counter()-start
    assert agent.global_step == steps
    if logging:
        record_artifact(folder,folder/"runs_index.jsonl","runs_index")
    raw = torch.stack(agent.raw)
    torch.save(raw,folder/"raw_rewards.pt")
    record_artifact(folder,folder/"raw_rewards.pt","raw_rewards")
    final = dict(**transfer.state(agent),theta0=agent.theta0)
    torch.save(final,folder/"final.pt")
    record_artifact(folder,folder/"final.pt","final")
    first,last = (hybrids.load(folder,tag) for tag in ("age0.00","age1.00"))
    verify_initial(first,source,arm)
    if arm == "cue_matched":
        assert all(torch.equal(v,final["model"][k]) for k,v in first["model"].items() if not k.startswith("core."))
    copy_agent,_ = make_agent(folder/"resume",seed,repeat,arm,source,steps)
    with torch.no_grad():
        initial_function = fingerprint(copy_agent.model(first["rollout"]["obs"]))
    assert fingerprint(transfer.replay_last(copy_agent,last)) == fingerprint(transfer.state(agent))
    if not technical:
        ev["after"] = evaluate(agent.model,cfg,folder,seeds,reference)
    successor = fingerprint(copy_agent.rollout())
    assert successor == fingerprint(agent.rollout()) and torch.equal(rng,torch.get_rng_state())
    row = dict(**expected,identity=contract(),config=cfg,config_sha256=config_hash(cfg),evaluation=ev,seeds=seeds,
               layers=list(agent.model.layers()), first_rollout=fingerprint(first["rollout"]),first_rng=fingerprint(first["generator"]),
               first_values=fingerprint(first["rollout"]["values"]), first_logprobs=fingerprint(first["rollout"]["logprobs"]),
               initial_function=initial_function,
               initial=fingerprint(first["model"]),initial_adam=fingerprint(first["optimizer"]),successor=successor,
               final_fingerprint=fingerprint(final),raw_sha256=fingerprint(raw),final_sha256=digest(folder/"final.pt"),
               artifacts_sha256=digest(folder/"artifacts.jsonl"),checkpoints_sha256=digest(folder/"checkpoints.jsonl"),
               seconds=seconds,**density(raw))
    verify(folder,row)
    atomic_json(folder/"result.json",row)
    atomic_json(job/"done.json",dict(attempt=folder.name,sha256=digest(folder/"result.json")))
    print("BRANCH",seed,repeat,arm,round(seconds,2),flush=True)
    return row


def calibrate(pool):
    root = OUT/"calibration"
    attempt = root/f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    groups = {}
    age.launch(pool,[(attempt/"warm"/f"s{s}",s,9,"cue_matched",STEPS,True,True) for s in TECH],branch)
    for arm in ARMS:
        samples = []
        for r in REPEATS:
            flags = (not r,bool(r))
            first,second = (age.launch(pool,[(attempt/arm/f"r{r}"/p/f"s{s}",s,r,arm,STEPS,b,True)
                                            for s,b in zip(TECH,mode,strict=True)],branch)
                            for p,mode in (("a",flags),("b",flags[::-1])))
            keys = ("seed","repeat","arm","config","seeds","first_rollout","first_rng","initial","initial_adam","initial_function",
                    "source_sha256","raw_sha256","final_fingerprint","successor")
            samples.extend(age.timing(a,b,keys) for a,b in zip(first,second,strict=True))
        groups[arm] = samples
    passed = all(age.passes(x) for x in groups.values())
    atomic_json(root/"summary.json",dict(identity=contract(),attempt=attempt.name,passed=passed,groups=groups))
    print("GATE",passed,{a:[round(100*(t["on"]/t["off"]-1),2) for t in x] for a,x in groups.items()},flush=True)
    return passed


def summarize(rows, choice):
    lookup = {(r["seed"],r["repeat"],r["arm"]):r for r in rows}
    assert len(rows)==len(lookup)==len(SEEDS)*len(REPEATS)*len(ARMS)
    for s in SEEDS:
        for r in REPEATS:
            base = lookup[s,r,"adam"]
            for a in ("continue","cue_matched"):
                other = lookup[s,r,a]
                assert all(base[k]==other[k] for k in ("source_sha256","seeds","first_rollout","first_rng","first_values",
                                                      "first_logprobs","initial_function"))
                assert base["evaluation"]["before"] == other["evaluation"]["before"]
    pairs = [("cue","adam"),("adam","continue"),("actor","adam"),("cue","actor"),("cue_matched","adam")]
    pairs += [("rule",a) for a in ARMS]
    metrics = dict(auc=lambda row:row["auc"], early=lambda row:row["windows"][0], late=lambda row:row["windows"][-1],
                   final_correct=lambda row:row["evaluation"]["after"]["correct"],
                   final_reaction=lambda row:row["evaluation"]["after"]["cue"]["interaction"],
                   final_skill=lambda row:row["evaluation"]["after"]["skill"])
    stat = cue.fixed.baseline.interval
    effects = {metric:{f"{a}_minus_{b}":stat([[
        fn(lookup[s,r,choice[s] if a=="rule" else a])-fn(lookup[s,r,b]) for r in REPEATS] for s in SEEDS])
        for a,b in pairs} for metric,fn in metrics.items()}
    drift = {a:stat([[lookup[s,r,a]["evaluation"]["after"]["skill"]-lookup[s,r,"adam"]["evaluation"]["before"]["skill"]
                     for r in REPEATS] for s in SEEDS]) for a in ARMS}
    return dict(effects=effects,skill_change_from_source=drift,
                useful=(effects["auc"]["cue_minus_adam"]["ci95"][0]>ADAPT_MARGIN
                        and effects["final_skill"]["cue_minus_adam"]["ci95"][0]>-SKILL_MARGIN))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("calibrate","science"))
    args = parser.parse_args()
    runner.worker_init()
    identity = contract()
    path = OUT/"dependency_manifest.json"
    if not path.exists():
        atomic_json(path,identity)
    assert read(path)==identity
    with ProcessPoolExecutor(max_workers=2,initializer=runner.worker_init) as pool:
        if args.phase=="calibrate":
            if not calibrate(pool):
                raise SystemExit(1)
            return
        gate_path = OUT/"calibration/summary.json"
        gate = read(gate_path)
        assert gate["identity"]==identity and gate["passed"] and all(age.passes(v) for v in gate["groups"].values())
        values = archive()[1]["effects"]["deficit"]["per_history"]
        choice = {s:"cue" if d>ADAPT_MARGIN else "adam" for s,d in zip(SEEDS,values,strict=True)}
        plan = OUT/"rule.json"
        frozen = dict(archived_summary_sha256=digest(age.OUT/"summary.json"),choices={str(s):a for s,a in choice.items()})
        if not plan.exists():
            atomic_json(plan,frozen)
        assert read(plan)==frozen
        rows = age.launch(pool,[(OUT/"science"/f"s{s}/r{r}"/a,s,r,a,STEPS,True,False)
                                for r in REPEATS for s in SEEDS for a in ARMS],branch)
        result = summarize(rows,choice)
        atomic_json(OUT/"summary.json",dict(identity=identity,rows=rows,gate_sha256=digest(gate_path),
                    rule_sha256=digest(plan),**result))
        print("RESULT",result["useful"],json.dumps(result["effects"]["auc"]),flush=True)


if __name__=="__main__":
    main()
