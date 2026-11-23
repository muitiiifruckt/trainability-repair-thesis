"""Measure trainability after equal-exposure curricula on a held-fixed stream."""
import argparse
import hashlib
import io
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean
from time import perf_counter

import torch

from causal_trainability.hybrids import model_from
from causal_trainability.ppo_minatar import VecMinAtar, seed_of
from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import code_revision, config_hash, record_artifact
from scripts import sprint07_age_reward as age_probe
from scripts import sprint07_goal_schedule as schedule


base, runner, read = schedule.base, schedule.runner, schedule.read
OUT = schedule.transfer.ROOT / "runs/causal-trainability/sprint07_goal_schedule_probe_v2"
GOALS = ("left", "right")
CELLS = (*schedule.ARMS, "fresh")
SEEDS, REPEATS, MARGIN = schedule.SEEDS, base.REPEATS, base.MARGIN
PROBE_POINTS = (0, 16, 32)


class ProbeLogger(runner.PackedLogger):
    def __init__(self, folder, cfg):
        super().__init__(folder, cfg)
        self.points = PROBE_POINTS

    def log(self, name, update, agent):
        if update in self.points:
            super().log(name, update, agent)


@lru_cache(maxsize=1)
def archives():
    old = read(base.OUT / "summary.json")
    old_export = schedule.transfer.ROOT / "research/results/sprint07-independent-reward/manifest.json"
    assert digest(base.OUT / "summary.json") == read(old_export)["raw_summary_sha256"]
    new = read(schedule.OUT / "summary.json")
    gate_file = schedule.OUT / "calibration/summary.json"
    gate = read(gate_file)
    assert digest(gate_file) == new["gate_sha256"] and gate["passed"] and new["matched_first_blocks"] == len(SEEDS)
    assert new["identity"] == gate["identity"] and new["identity"]["files"] == schedule.contract()["files"]
    return new, old


@lru_cache(maxsize=1)
def contract():
    archives()
    deps = dict(script=__file__, schedule=schedule.__file__, protocol=schedule.PROTOCOL, base=base.__file__,
                logger=age_probe.__file__,
                runner=runner.__file__, new=schedule.OUT / "summary.json", old=base.OUT / "summary.json")
    return dict(files={k: digest(v) for k, v in deps.items()}, revision=code_revision(), goals=list(GOALS),
                schedules=schedule.SCHEDULES, seeds=list(SEEDS), margin=MARGIN, repeats=list(REPEATS))


def weights(seed, technical):
    archive, _ = archives()
    root = schedule.OUT / "science"
    gate = read(schedule.OUT / "calibration/summary.json") if technical else None
    states, provenance = {}, {}
    origin = None
    for arm in schedule.ARMS:
        if technical:
            location = "first" if seed == schedule.TECH[0] else "second"
            root = schedule.OUT / "calibration" / gate["attempt"] / arm / "r0" / location
        job = root / f"s{seed}" / arm
        folder, row = schedule.sealed(job, dict(seed=seed, arm=arm, logging=True), archive["identity"])
        if not technical:
            expected, = [r for r in archive["rows"] if (r["seed"], r["arm"]) == (seed, arm)]
            assert expected == row
        assert row["config"]["block_steps"] == (schedule.TECH_BLOCK if technical else schedule.BLOCK)
        assert row["config"]["schedule"] == schedule.SCHEDULES[arm]
        assert origin is None or origin == row["source_sha256"]
        origin = row["source_sha256"]
        states[arm] = torch.load(folder / "final.pt", weights_only=True, map_location="cpu")
        provenance[arm] = dict(final_sha256=row["final_sha256"], result_sha256=digest(folder/"result.json"))
    return states, origin, provenance


def right_label(batch, cfg):
    shape = batch["shape"]
    paddle = batch["obs"][:, 0, 9].reshape((*shape, 10))
    tail = batch["next_obs"][:, 0, 9]
    assert (paddle.sum(-1) == 1).all() and (tail.sum(-1) == 1).all()
    after = torch.cat((paddle[1:], tail[None]), dim=0)
    right = after[..., 7:].any(-1).flatten() & ~batch["dones"].bool()
    rewards = right.to(batch["raw_rewards"].dtype)
    adv = base.targets.zero_gae(rewards, batch["dones"], shape, cfg)
    assert not batch["values"].any()
    return dict(batch, raw_rewards=rewards, rewards=rewards, advantages=adv, returns=adv)


def archived(seed, repeat, technical):
    archive = archives()[1]
    root = base.OUT / "science"
    if technical:
        gate = read(base.OUT / "calibration/summary.json")
        root = base.OUT / "calibration" / gate["attempt"] / f"r{repeat}/first"
    job = root / f"s{seed}/r{repeat}"
    seal = read(job/"done.json")
    folder = job / seal["attempt"]
    result = folder / "result.json"
    assert digest(result) == seal["sha256"]
    row = read(result)
    assert row["identity"] == archive["identity"] and (row["seed"], row["repeat"], row["calibration"]) == (seed, repeat, technical)
    if not technical:
        expected, = [r for r in archive["rows"] if (r["seed"], r["repeat"]) == (seed, repeat)]
        assert expected == row
    path = folder / "inputs.pt"
    assert digest(path) == row["inputs_sha256"]
    raw = torch.load(path, weights_only=True, map_location="cpu")
    batches = [*raw["train"], raw["evaluation"]]
    assert [fingerprint(b) for b in batches] == row["goals"]["native"]["batch_hashes"]
    cfg, cl = row["goals"]["left"]["configs"]
    configs = [cfg] * runner.BLOCKS + [cl]
    left = [base.targets.relabel(b,c)[0] for b,c in zip(batches, configs, strict=True)]
    assert [fingerprint(b) for b in left] == row["goals"]["left"]["batch_hashes"]
    right = [right_label(b,c) for b,c in zip(batches, configs, strict=True)]
    support = [dict(n=len(b["raw_rewards"]), rewards=int(b["raw_rewards"].sum()),
                    variance=float(b["advantages"].var())) for b in right]
    return row, raw["theta0"], dict(left=left, right=right), support, seal["sha256"]


@torch.no_grad()
def right_score(model, cfg, seeds):
    env = VecMinAtar(cfg, seeds["environment"])
    generator = torch.Generator().manual_seed(seeds["policy"])
    total = 0
    for _ in range(8192//cfg["num_envs"]):
        logits,_ = model(torch.tensor(env.observations()))
        actions = torch.multinomial(logits.softmax(-1), 1, generator=generator).flatten().numpy()
        _, done, _ = env.step(actions)
        total += sum(not ended and g.env.pos >= 7 for g, ended in zip(env.envs,done,strict=True))
    return dict(n=8192,total=int(total),rate=float(total)/8192)


def starts(folder, cfg, seed, repeat, states, theta0):
    seeds = {k: seed_of("s07-goal-schedule-eval", seed, repeat, k) for k in ("environment","policy")}
    uniform = runner.base.learner(cfg,folder,theta0).model
    result = {a: right_score(model_from(w["model"],cfg),cfg,seeds) for a,w in states.items()}
    result["uniform"] = right_score(uniform,cfg,seeds)
    return dict(seeds=seeds, evaluations=result)


def probe_right():
    row, theta0, _, _, _ = archived(schedule.TECH[0], 0, True)
    cfg = row["goals"]["left"]["configs"][0]
    cases = []
    for cap in (16, cfg["episode_cap"]):
        test_cfg = dict(cfg, episode_cap=cap)
        seeds = {k: seed_of("s07-goal-schedule-right-oracle", cap, k) for k in ("environment", "policy")}
        native = runner.base.collect(test_cfg, OUT / "probe", theta0, seeds)
        env = VecMinAtar(test_cfg, seeds["environment"])
        shape = native["shape"]
        actions = native["actions"].reshape(shape)
        expected_dones = native["dones"].reshape(shape)
        rewards, caps, terminals = [], 0, 0
        for x, expected in zip(actions, expected_dones, strict=True):
            _, ended, truncated = env.step(x.numpy())
            assert torch.equal(torch.tensor(ended), expected.bool())
            rewards.extend(int(not done and g.env.pos >= 7) for g, done in zip(env.envs, ended, strict=True))
            caps += len(truncated)
            terminals += int(ended.sum()) - len(truncated)
        actual = right_label(native, test_cfg)["raw_rewards"]
        assert len(rewards) == 2048 and torch.equal(actual, torch.tensor(rewards, dtype=actual.dtype))
        cases.append(dict(seeds=seeds, config=test_cfg, count=len(rewards), rewards=sum(rewards),
                          caps=caps, terminals=terminals, sha256=fingerprint(actual)))
    assert cases[0]["caps"] > 0 and cases[1]["terminals"] > 0 and sum(c["rewards"] for c in cases) > 0
    atomic_json(OUT / "probe.json", dict(identity=contract(), cases=cases))


def verify_goal(folder, summary):
    index = folder/"artifacts.jsonl"
    assert digest(index) == summary["index_sha256"]
    paths = {r["path"]:r["sha256"] for r in map(json.loads,index.read_text(encoding="utf-8").splitlines())}
    assert all(digest(folder / p) == h for p, h in paths.items() if p != runner.SNAPSHOTS)
    assert "targets.pt" in paths
    if not summary["logging"]:
        return {}
    trace_path = "telemetry/actor_probe.jsonl"
    assert {trace_path,runner.SNAPSHOTS} <= paths.keys()
    trace = list(map(json.loads,(folder/trace_path).read_text(encoding="utf-8").splitlines()))
    assert len(trace) == len(CELLS) * len(PROBE_POINTS)
    data = (folder / runner.SNAPSHOTS).read_bytes()
    assert hashlib.sha256(data).hexdigest() == paths[runner.SNAPSHOTS]
    raw = memoryview(data)
    outcomes = {}
    for arm in CELLS:
        size = int.from_bytes(raw[:8],"little")
        assert 0 < size <= len(raw)-8
        bundle = torch.load(io.BytesIO(raw[8:8+size]), weights_only=True, map_location="cpu")
        raw = raw[8+size:]
        assert set(bundle) == {f"{arm}_u{p}" for p in PROBE_POINTS}
        rows = [r for r in trace if r["run_id"]==arm]
        assert tuple(r["update"] for r in rows) == PROBE_POINTS
        assert all(set(r["layers"]) == {"conv","fc","actor","critic"} for r in rows)
        assert all(all("adam_step" in r["layers"][k] for k in ("conv","fc","actor")) for r in rows[1:])
        final = bundle[f"{arm}_u{runner.POINTS[-1]}"]
        assert fingerprint({k:final[k] for k in ("model","optimizer")})==summary["cells"][arm]["state"]
        outcomes[arm] = bundle
    assert not raw
    return outcomes


def verify(folder, expected):
    row = read(folder/"result.json")
    assert row["identity"] == contract() and all(row[k] == v for k,v in expected.items())
    for goal in GOALS:
        assert config_hash(row["goals"][goal]["config"]) == row["goals"][goal]["config_sha256"]
        verify_goal(folder/goal,row["goals"][goal])
    return row


def block(job, seed, repeat, weights_entry, logging, technical):
    states, origin, provenance = weights_entry
    arch, theta0, batches, support, prior_sha = archived(seed, repeat, technical)
    assert arch["source_sha256"] == origin and all(fingerprint(w["theta0"]) == fingerprint(theta0) for w in states.values())
    assert all(r["rewards"] >= (8 if i==runner.BLOCKS else 1) and r["variance"] > 1e-8 for i,r in enumerate(support))
    expected = dict(seed=seed,repeat=repeat,logging=logging,technical=technical,source_sha256=origin,
                    inputs_sha256=arch["inputs_sha256"],prior_sha256=prior_sha,provenance=provenance,support=support)
    seal_path = job/"done.json"
    if seal_path.exists():
        seal = read(seal_path)
        folder = job/seal["attempt"]
        assert digest(folder/"result.json") == seal["sha256"]
        return verify(folder,expected)
    folder = job/f"attempt_{len(list(job.glob('attempt_*'))):03d}"
    folder.mkdir(parents=True)
    rng = torch.get_rng_state().clone()
    cells = {}
    for goal, stream in batches.items():
        cfg = dict(arch["goals"]["left"]["configs"][0],reward_goal=goal)
        workspace = folder/goal
        workspace.mkdir()
        logger = ProbeLogger(workspace, cfg) if logging else None
        result = {}
        for arm in CELLS:
            body = states[arm]["model"] if arm!="fresh" else theta0
            logs = age_probe.AgeLogger(logger,arm) if logging else None
            result[arm] = runner.cell("aged_full",cfg,workspace,dict(model=body),stream[:-1],stream[-1],arch["order"],logs)
        if logger is not None:
            logger.close()
        assert len({v["scores"]["0"]["loss"] for v in result.values()})==len({v["generator"] for v in result.values()})==1
        torch.save([{k:b[k] for k in ("raw_rewards","advantages")} for b in stream],workspace/"targets.pt")
        record_artifact(workspace,workspace/"targets.pt","targets_on_archived_transitions")
        cells[goal] = dict(cells=result,logging=logging,config=cfg,config_sha256=config_hash(cfg),
                           index_sha256=digest(workspace/"artifacts.jsonl"),batch_hashes=[fingerprint(b) for b in stream])
    evaluated = starts(folder,arch["goals"]["left"]["configs"][1],seed,repeat,states,theta0)
    assert torch.equal(rng,torch.get_rng_state())
    path = folder/"result.json"
    atomic_json(path,dict(**expected,identity=contract(),goals=cells,start=evaluated))
    row = verify(folder,expected)
    atomic_json(seal_path,dict(attempt=folder.name,sha256=digest(path)))
    if not technical:
        print("SCHEDULE PROBE",seed,repeat,flush=True)
    return row


def work(i, root, tasks, flags, technical):
    if sys.platform=="win32":
        cores = runner.CORES[i]
        os.environ["THESIS_ACTOR_PROBE_CPUS"] = ",".join(map(str,cores))
        runner.base.pin_thread(cores[0])
    states = {s:weights(s,technical) for s in {s for s,_ in tasks}}
    began = perf_counter()
    results = [block(root/f"s{s}/r{r}",s,r,states[s],flags[i],technical) for s,r in tasks]
    return results, perf_counter()-began


def launch(pool,root,tasks,flags,technical):
    jobs = [pool.submit(work,i,root,tasks[i::2],flags,technical) for i in range(2)]
    return [j.result() for j in jobs]


def calibrate(pool):
    probe_right()
    root = OUT/"calibration"
    attempt = root/f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    launch(pool,attempt/"warm",[(s,0) for s in schedule.TECH],(True,False),True)
    samples = []
    for repeat in REPEATS:
        tasks = [(s,repeat) for s in schedule.TECH]
        flags = (not repeat,bool(repeat))
        first = launch(pool,attempt/f"r{repeat}/first",tasks,flags,True)
        second = launch(pool,attempt/f"r{repeat}/second",tasks,flags[::-1],True)
        for i, (([a],at),([b],bt)) in enumerate(zip(first,second,strict=True)):
            on, off = (at,bt) if flags[i] else (bt,at)
            keys = ("seed","repeat","support","provenance","start","inputs_sha256")
            equal = all(a[k]==b[k] for k in keys) and all(a["goals"][g]["cells"]==b["goals"][g]["cells"] for g in GOALS)
            samples.append(dict(seed=a["seed"],repeat=repeat,on=on,off=off,bit_equal=equal))
        atomic_json(attempt/"timing.json",samples)
        print("CAL",repeat,[round(100*(a["on"]/a["off"]-1),2) for a in samples[-2:]],flush=True)
    passed = schedule.passes(samples)
    atomic_json(root/"summary.json",dict(identity=contract(),attempt=attempt.name,samples=samples,passed=passed,
                                         probe_sha256=digest(OUT/"probe.json")))
    print("GATE",passed,flush=True)
    return passed


def gain(row, goal, arm):
    scores = row["goals"][goal]["cells"][arm]["scores"]
    return scores["0"]["loss"] - scores["32"]["loss"]


def verdict(effect):
    lo, hi = effect["ci95"]
    if lo > MARGIN and effect["positive"] >= 5 and effect["mean"] > effect["rms_repeat_sd"]:
        return "above_margin"
    if hi < MARGIN:
        return "material_effect_excluded"
    return "uncertain"


def summarize(rows):
    index = {(r["seed"],r["repeat"]):r for r in rows}
    assert len(rows)==len(index) and set(index)=={(s,r) for s in SEEDS for r in REPEATS}
    contrasts = (("blocked","alternating"),("fresh","blocked"),("fresh","alternating"))
    effects = {}
    for g in GOALS:
        effects[g] = {f"{a}_minus_{b}":base.interval([[gain(index[s,r],g,a)-gain(index[s,r],g,b)
                                      for r in REPEATS] for s in SEEDS]) for a,b in contrasts}
    decisions = {}
    for arm in schedule.ARMS:
        rates = []
        deficits = effects["right"][f"fresh_minus_{arm}"]["per_history"]
        for seed, d in zip(SEEDS,deficits,strict=True):
            avg = {k:mean(index[seed,r]["start"]["evaluations"][k]["rate"] for r in REPEATS) for k in (arm,"uniform")}
            cheap = "reset_actor" if avg[arm] < avg["uniform"] else "continue"
            rule = "reset_body_and_actor" if d > MARGIN and cheap=="reset_actor" else cheap
            rates.append(dict(seed=seed,rates=avg,deficit=d,flag=d>MARGIN,baseline=cheap,rule=rule))
        decisions[arm] = dict(choices=rates,disagreements=[r["seed"] for r in rates if r["baseline"]!=r["rule"]])
    return dict(effects=effects,verdicts={k:verdict(v) for k,v in effects["right"].items()}, decisions=decisions)


def science(pool):
    gate_file = OUT/"calibration/summary.json"
    gate = read(gate_file)
    assert gate["passed"] and gate["identity"] == contract() and schedule.passes(gate["samples"])
    assert gate["probe_sha256"] == digest(OUT/"probe.json")
    tasks = [(s,r) for r in REPEATS for s in SEEDS]
    checks = []
    for s,r in tasks:
        row, _, _, support, prior_sha = archived(s,r,False)
        checks.append(dict(seed=s,repeat=r,support=support,inputs_sha256=row["inputs_sha256"],prior_sha256=prior_sha))
    passed = all(x["rewards"] >= (8 if i==runner.BLOCKS else 1) and x["variance"] > 1e-8
                 for c in checks for i,x in enumerate(c["support"]))
    support_path = OUT/"support.json"
    atomic_json(support_path,dict(identity=contract(),checks=checks,passed=passed))
    assert passed
    runs = launch(pool,OUT/"science",tasks,(True,True),False)
    rows = sorted([row for items,_ in runs for row in items], key=lambda r:(r["seed"],r["repeat"]))
    results = summarize(rows)
    atomic_json(OUT/"summary.json",dict(identity=contract(),gate_sha256=digest(gate_file),
                                      support_sha256=digest(support_path),rows=rows,**results))
    print("RESULT",results,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("calibrate","science"))
    args = p.parse_args()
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
        else:
            science(pool)


if __name__ == "__main__":
    main()
