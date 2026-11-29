"""Learn a new head with the previous policy representation frozen."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean
from time import perf_counter

import torch

from causal_trainability import hybrids
from causal_trainability.telemetry import Telemetry, code_revision, config_hash, record_artifact
from scripts import sprint07_cue_live as live

age, cue, runner, transfer = live.age, live.cue, live.runner, live.transfer
read, digest, atomic_json, fingerprint = live.read, live.digest, live.atomic_json, live.fingerprint
OUT = live.ROOT / "runs/causal-trainability/sprint07_cue_retention_v1"
PROTOCOL = live.ROOT / "notes/sprint07_cue_retention.md"
PUBLISHED = live.ROOT / "research/results/sprint07-cue-live"
STEPS, SEEDS, TECH, REPEATS = live.STEPS, live.SEEDS, live.TECH, live.REPEATS
MARGIN = .02
BODY = ("conv.", "fc.")


@lru_cache(maxsize=1)
def archive():
    manifest = read(PUBLISHED / "manifest.json")
    for n, h in manifest["files"].items():
        assert digest(PUBLISHED/n) in {h,manifest["git_lf_files"][n]}
        if n in ("summary.json","calibration.json"):
            p = live.OUT/("calibration/summary.json" if n=="calibration.json" else n)
            assert digest(p)==h
    prior = read(live.OUT/"summary.json")
    gate = read(live.OUT/"calibration/summary.json")
    assert gate["passed"] and prior["identity"]==gate["identity"]
    assert prior["identity"]["seeds"]==list(SEEDS) and prior["identity"]["steps"]==STEPS
    raw = {(r["seed"],r["repeat"],r["arm"]):r for r in prior["rows"]}
    swap = read(PUBLISHED/"head_swap_exploratory.json")
    assert swap["summary_sha256"]==digest(live.OUT/"summary.json") and swap["exploratory"]
    old = {(r["seed"],r["repeat"]):r for r in swap["rows"]}
    aux = {(r["seed"],r["repeat"],r["arm"]):r for r in read(PUBLISHED/"original_skill_checks.json")["rows"]}
    assert len(raw)==60 and len(old)==12 and len(aux)==60
    return prior["identity"], gate["attempt"], raw, old, aux


@lru_cache(maxsize=1)
def contract():
    files = dict(script=__file__,protocol=PROTOCOL,live=live.__file__,age=age.__file__,archive=PUBLISHED/"manifest.json")
    return dict(files={k:digest(v) for k,v in files.items()},revision=code_revision(),steps=STEPS,
                seeds=list(SEEDS),repeats=list(REPEATS),margin=MARGIN)


def comparison(seed,repeat,technical):
    identity, attempt, data, _, _ = archive()
    if technical:
        flags = (not repeat,bool(repeat))
        phase = "a" if flags[TECH.index(seed)] else "b"
        job = live.OUT/"calibration"/attempt/"actor"/f"r{repeat}"/phase/f"s{seed}"
    else:
        job = live.OUT/"science"/f"s{seed}/r{repeat}/actor"
    folder,row = age.source_path(job)
    assert (row["identity"],row["seed"],row["repeat"],row["arm"],row["logging"],row["steps"]) == (identity,seed,repeat,"actor",True,STEPS)
    if not technical:
        assert row==data[seed,repeat,"actor"]
    return folder,row


def make_agent(folder,seed,repeat,source,freeze=True):
    agent,seeds = live.make_agent(folder,seed,repeat,"actor",source,STEPS)
    if freeze:
        for name,param in agent.model.named_parameters():
            if name.startswith(BODY):
                param.requires_grad_(False)
    return agent,seeds


def eval_model(folder, cfg, state, seeds, active, reference=None):
    ecfg = dict(cfg,num_steps=live.EVAL_STEPS//cfg["num_envs"],total_steps=live.EVAL_STEPS)
    with torch.random.fork_rng(devices=[]):
        agent = live.PPO(ecfg,folder)
    agent.model.load_state_dict(state)
    agent.envs = cue.CueVec(ecfg,seeds["eval_env"],seeds["eval_cue"],active)
    agent.obs = torch.tensor(agent.envs.observations())
    agent.generator.manual_seed(seeds["eval_policy"])
    batch = agent.rollout()
    rate = float(batch["raw_rewards"].mean())
    if active:
        return dict(correct=rate,cue=cue.score(agent.model,reference,False))
    trajectory = {k:batch[k] for k in ("obs","actions","raw_rewards","dones","next_obs","logprobs")}
    completed = agent.envs.finished
    assert completed
    return dict(skill=mean(e[0] for e in completed),episodes=len(completed),reward_per_step=rate,
                trajectory=fingerprint(trajectory),successor_rng=fingerprint(agent.generator.get_state()))


def apply_old_head(state,original):
    return dict(state,**{k:v for k,v in original.items() if k.startswith("actor.")})


def verify(folder,row):
    assert row["identity"]==contract() and row["config_sha256"]==config_hash(row["config"])
    for stem in ("artifacts","checkpoints"):
        path = folder/f"{stem}.jsonl"
        assert digest(path)==row[f"{stem}_sha256"]
        files = {r["path"]:r["sha256"] for r in map(json.loads,path.read_text(encoding="utf-8").splitlines())}
        assert all(digest(folder/p)==h for p,h in files.items())
        if stem=="checkpoints":
            assert set(files)=={"checkpoints/age0.00.pt","checkpoints/age1.00.pt"}
        else:
            assert {"theta0.pt","final.pt","raw_rewards.pt"} <= files.keys()
            assert files["final.pt"]==row["final_sha256"]
            if row["logging"]:
                assert {"runs_index.jsonl","telemetry/initial.jsonl","telemetry/actor.jsonl",
                        "snapshots/actor_u0.pt","snapshots/actor_u16.pt","snapshots/actor_u32.pt"} <= files.keys()
                rows = list(map(json.loads,(folder/"telemetry/actor.jsonl").read_text(encoding="utf-8").splitlines()))
                assert [r["update"] for r in rows]==[16,32]
                assert all(set(r["layers"])=={"conv","fc","actor","critic"} for r in rows)
                assert all({k for k,v in r["layers"].items() if "adam_step" in v}=={"actor","critic"} for r in rows)
    raw = torch.load(folder/"raw_rewards.pt",weights_only=True)
    assert fingerprint(raw)==row["raw_sha256"] and raw.numel()==STEPS
    assert live.density(raw)=={k:row[k] for k in ("auc","windows")}


def branch(job,seed,repeat,logging,technical):
    source = live.load_source(seed,technical)
    archive_folder,control = comparison(seed,repeat,technical)
    expected = dict(seed=seed,repeat=repeat,logging=logging,technical=technical,source_sha256=source[1]["final_sha256"],
                    trainable_sha256=digest(archive_folder/"result.json"))
    if (job/"done.json").exists():
        folder,row = age.source_path(job)
        assert all(row[k]==v for k,v in expected.items())
        verify(folder,row)
        return row
    folder = job/f"attempt_{len(list(job.glob('attempt_*'))):03d}"
    folder.mkdir(parents=True)
    agent,seeds = make_agent(folder,seed,repeat,source)
    cfg = agent.cfg
    assert control["config"]==cfg
    assert all(control["seeds"][k]==v for k,v in seeds.items())
    rng = torch.get_rng_state().clone()
    torch.save(agent.theta0,folder/"theta0.pt")
    record_artifact(folder,folder/"theta0.pt","theta0")
    start = perf_counter()
    logger = Telemetry(folder,"initial",agent.model.layers(),agent.optimizer,
                       meta=dict(kind="s07_cue_retention",config_hash=config_hash(cfg)),enabled=logging)
    logger.step(0,force=True)
    logger.close()
    agent.train(telemetry_enabled=logging)
    seconds = perf_counter()-start
    assert agent.global_step==STEPS
    if logging:
        record_artifact(folder,folder/"runs_index.jsonl","runs_index")
    raw = torch.stack(agent.raw)
    torch.save(raw,folder/"raw_rewards.pt")
    record_artifact(folder,folder/"raw_rewards.pt","raw_rewards")
    final = dict(**transfer.state(agent),theta0=agent.theta0)
    torch.save(final,folder/"final.pt")
    record_artifact(folder,folder/"final.pt","final")
    first,last = (hybrids.load(folder,tag) for tag in ("age0.00","age1.00"))
    live.verify_initial(first,source,"actor")
    assert all(torch.equal(v,final["model"][k]) for k,v in first["model"].items() if k.startswith(BODY))
    slots = dict(zip(first["model"],final["optimizer"]["param_groups"][0]["params"],strict=True))
    assert set(final["optimizer"]["state"])=={i for k,i in slots.items() if not k.startswith(BODY)}
    assert control["first_rollout"]==fingerprint(first["rollout"]) and control["first_rng"]==fingerprint(first["generator"])
    assert control["initial"]==fingerprint(first["model"]) and control["initial_adam"]==fingerprint(first["optimizer"])
    replay,_ = make_agent(folder/"resume",seed,repeat,source)
    with torch.no_grad():
        initial_function = fingerprint(replay.model(first["rollout"]["obs"]))
    assert initial_function==control["initial_function"]
    assert fingerprint(transfer.replay_last(replay,last))==fingerprint(transfer.state(agent))
    successor = fingerprint(replay.rollout())
    assert successor==fingerprint(agent.rollout())
    ev = {}
    if not technical:
        ref = cue.collect(dict(cue.CFG,seed=seed),folder,agent.theta0,control["seeds"]["reference_seeds"])["obs"]
        original = source[0]["model"]
        ev["new"] = eval_model(folder,cfg,final["model"],seeds,True,ref)
        ev["old"] = eval_model(folder,cfg,apply_old_head(final["model"],original),seeds,False)
        preservation = eval_model(folder,cfg,original,seeds,False)
        assert ev["old"]==preservation
        assert all(preservation[k]==archive()[2][seed,repeat,"adam"]["evaluation"]["before"][k] for k in ("skill","episodes"))
        assert preservation["reward_per_step"]==archive()[4][seed,repeat,"adam"]["before"]["reward_per_step"]
        archived_final = archive_folder/"final.pt"
        assert digest(archived_final)==control["final_sha256"]
        trained = torch.load(archived_final,weights_only=True,map_location="cpu")
        assert fingerprint(trained)==control["final_fingerprint"]
        ev["old_trainable"] = eval_model(folder,cfg,apply_old_head(trained["model"],original),seeds,False)
        assert all(ev["old_trainable"][k]==archive()[3][seed,repeat]["restored"][k] for k in ("skill","episodes"))
    assert torch.equal(torch.get_rng_state(),rng)
    row = dict(**expected,identity=contract(),config=cfg,config_sha256=config_hash(cfg),seeds=seeds,evaluation=ev,
               first_rollout=control["first_rollout"],initial_function=initial_function,successor=successor,
               final_fingerprint=fingerprint(final),raw_sha256=fingerprint(raw),final_sha256=digest(folder/"final.pt"),
               artifacts_sha256=digest(folder/"artifacts.jsonl"),checkpoints_sha256=digest(folder/"checkpoints.jsonl"),
               seconds=seconds,**live.density(raw))
    verify(folder,row)
    atomic_json(folder/"result.json",row)
    atomic_json(job/"done.json",dict(attempt=folder.name,sha256=digest(folder/"result.json")))
    print("BRANCH",seed,repeat,logging,round(seconds,2),flush=True)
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


def summarize(rows):
    _,_,control,_,_ = archive()
    index = {(r["seed"],r["repeat"]):r for r in rows}
    assert len(rows)==len(index)==12 and all(r["evaluation"] for r in rows)
    values = {}
    for s,r in index:
        a,b = index[s,r],control[s,r,"actor"]
        ae,be = a["evaluation"], b["evaluation"]["after"]
        values[s,r] = dict(auc=a["auc"]-b["auc"], early=a["windows"][0]-b["windows"][0],
                           late=a["windows"][-1]-b["windows"][-1], correct=ae["new"]["correct"]-be["correct"],
                           reaction=ae["new"]["cue"]["interaction"]-be["cue"]["interaction"],
                           old_skill=ae["old"]["skill"]-ae["old_trainable"]["skill"],
                           old_reward_rate=ae["old"]["reward_per_step"]-ae["old_trainable"]["reward_per_step"])
    stat = cue.fixed.baseline.interval
    out = {m:stat([[values[s,r][m] for r in REPEATS] for s in SEEDS]) for m in next(iter(values.values()))}
    lo,hi = out["auc"]["ci95"]
    verdict = "noninferior" if lo>-MARGIN else "material_cost" if hi<-MARGIN else "uncertain"
    return dict(effects=out,verdict=verdict,exactly_preserved_rollouts=12)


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
        rows = age.launch(pool,[(OUT/"science"/f"s{s}/r{r}",s,r,True,False) for r in REPEATS for s in SEEDS],branch)
        result = summarize(rows)
        atomic_json(OUT/"summary.json",dict(identity=contract(),rows=rows,gate_sha256=digest(gate_path),**result))
        print("RESULT",result,flush=True)


if __name__=="__main__":
    main()
