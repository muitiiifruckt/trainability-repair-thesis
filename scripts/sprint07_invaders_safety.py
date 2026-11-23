"""Train and compare PPO bodies with a penalty for imminent threats and death."""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean, median
from time import perf_counter

import torch

from causal_trainability.hybrids import model_from
from causal_trainability.ppo_minatar import VecMinAtar, seed_of
from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import code_revision, config_hash, record_artifact
from scripts import sprint07_invaders_dodge as dodge


sources, shared, runner, read = dodge.sources, dodge.shared, dodge.runner, dodge.read
OUT = sources.transfer.ROOT / "runs/causal-trainability/sprint07_invaders_safety_v1"
PROTOCOL = sources.transfer.ROOT / "notes/sprint07_invaders_safety.md"
REPEATS, ARMS, MARGIN = dodge.REPEATS, dodge.ARMS, dodge.MARGIN
DEATH_COST = 10


@lru_cache(maxsize=1)
def prior_report():
    path = dodge.OUT / "summary.json"
    exported = sources.transfer.ROOT / "research/results/sprint07-invaders-dodge/manifest.json"
    assert digest(path) == read(exported)["raw_summary_sha256"]
    row = read(path)
    assert row["identity"]["files"] == dodge.contract()["files"]
    assert digest(dodge.OUT / "data_gate.json") == row["data_gate_sha256"]
    return row


@lru_cache(maxsize=1)
def contract():
    prior_report()
    files = dict(script=__file__, protocol=PROTOCOL, dodge=dodge.__file__, common=shared.__file__,
                 runner=runner.__file__, prior=dodge.OUT / "summary.json")
    return dict(files={k: digest(v) for k, v in files.items()}, revision=code_revision(),
                death_cost=DEATH_COST, margin=MARGIN, seeds=list(sources.SEEDS))


def threat_mask(obs):
    cannon = obs[:, dodge.CANNON, 9].bool()
    assert torch.all(cannon.sum(1) == 1)
    return (cannon & obs[:, dodge.BULLET, 8].bool()).any(1)


def penalties(threat, terminal):
    return -threat.float() - DEATH_COST * terminal.float()


def relabel(batch, cfg):
    time, nenv = batch["shape"]
    terminal = batch["dones"].bool().reshape(time, nenv)
    truncated = torch.zeros_like(terminal)
    for t, i, _ in batch["timeouts"]:
        assert terminal[t, i] and not truncated[t, i]
        truncated[t, i] = True
    died = (terminal & ~truncated).flatten()
    threat = threat_mask(batch["obs"])
    reward = penalties(threat, died)
    assert not batch["values"].any()
    advantages = shared.targets.zero_gae(reward, batch["dones"], (time, nenv), cfg)
    data = dict(batch, raw_rewards=reward, rewards=reward, advantages=advantages, returns=advantages)
    support = dict(n=len(reward), threats=int(threat.sum()), deaths=int(died.sum()),
                   timeouts=int(truncated.sum()), reward=float(reward.sum()), variance=float(advantages.var()))
    return data, support


def archived(seed, repeat, technical):
    root = dodge.OUT / ("calibration/inputs" if technical else "science_inputs")
    folder = root / f"s{seed}/r{repeat}"
    design_path = folder / "design.json"
    design = read(design_path)
    assert (design["seed"], design["repeat"], design["technical"]) == (seed, repeat, technical)
    assert design["identity"] == prior_report()["identity"] and design["supported"]
    if not technical:
        all_designs = read(dodge.OUT / "data_gate.json")["data"]
        expected, = [r for r in all_designs if (r["seed"], r["repeat"]) == (seed, repeat)]
        assert design == expected
    common, theta0 = dodge.batches_from(folder, design)
    altered = [relabel(b, design["configs"][int(i == runner.BLOCKS)]) for i, b in enumerate(common["native"])]
    safe, support = zip(*altered, strict=True)
    provenance = dict(design_sha256=digest(design_path), inputs_sha256=design["inputs_sha256"],
                      source_sha256=design["source_sha256"], hashes=[fingerprint(b) for b in safe])
    return design, common, safe, list(support), theta0, provenance


@torch.no_grad()
def evaluate(model, cfg, seeds):
    env = VecMinAtar(cfg, seeds["environment"])
    generator = torch.Generator().manual_seed(seeds["policy"])
    obs = torch.tensor(env.observations())
    threats = deaths = timeouts = 0
    for _ in range(8192 // cfg["num_envs"]):
        logits, _ = model(obs)
        actions = torch.multinomial(logits.softmax(-1), 1, generator=generator).flatten().numpy()
        threats += int(threat_mask(obs).sum())
        _, done, truncated = env.step(actions)
        deaths += int(done.sum()) - len(truncated)
        timeouts += len(truncated)
        obs = torch.tensor(env.observations())
    total = threats + DEATH_COST * deaths
    return dict(n=8192, threats=threats, deaths=deaths, timeouts=timeouts, cost=total, rate=total/8192)


def start_evaluation(weights, design, folder):
    seeds = {k: seed_of("s07-invaders-start", design["seed"], design["repeat"], k)
             for k in ("environment", "policy")}
    cfg = design["configs"][1]
    old = model_from(weights["model"], cfg)
    uniform = runner.base.learner(cfg, folder, weights["theta0"]).model
    return dict(seeds=seeds, evaluations={a: evaluate(m, cfg, seeds) for a, m in (("keep", old), ("actor", uniform))})


def oracle():
    cfg = dict(sources.contract()["config"], sticky_action_prob=dodge.STICKY, episode_cap=64)
    seed = seed_of("s07-invaders-oracle")
    env = VecMinAtar(cfg, seed)
    g = torch.Generator().manual_seed(seed)
    calculated, threat_labels, death_labels = [], [], []
    observations, dones, timeouts = [], [], []
    shapes = (2048 // cfg["num_envs"], cfg["num_envs"])
    for t in range(shapes[0]):
        obs = torch.tensor(env.observations())
        threat = [bool(e.env.e_bullet_map[8, e.env.pos]) for e in env.envs]
        actions = torch.randint(cfg["num_actions"], (cfg["num_envs"],), generator=g).numpy()
        _, done, trunc = env.step(actions)
        died = [bool(d) and i not in trunc for i, d in enumerate(done)]
        objective = [-int(harm) - DEATH_COST * int(dead) for harm, dead in zip(threat, died, strict=True)]
        calculated.extend(objective)
        threat_labels.extend(threat)
        death_labels.extend(died)
        observations.append(obs)
        dones.append(torch.tensor(done))
        timeouts.extend((t, i, None) for i in trunc)
    batch = dict(obs=torch.cat(observations), dones=torch.cat(dones).float(), timeouts=timeouts,
                 values=torch.zeros(2048), shape=shapes)
    values, support = relabel(batch, cfg)
    assert torch.equal(values["raw_rewards"], torch.tensor(calculated, dtype=torch.float32))
    assert (support["threats"], support["deaths"], support["timeouts"]) == (sum(threat_labels), sum(death_labels), len(timeouts))
    assert len(calculated) == 2048 and min(sum(threat_labels), sum(death_labels), len(timeouts)) > 0
    atomic_json(OUT / "oracle.json", dict(identity=contract(), config=cfg, seed=seed, checked=len(calculated),
                threats=sum(threat_labels), deaths=sum(death_labels), timeouts=len(timeouts),
                reward_sha256=fingerprint(calculated)))


def verify(folder, signals, logging):
    row = read(folder / "result.json")
    assert row["identity"] == contract() and row["provenance"] == signals and row["logging"] == logging
    shared.verify_goal(folder / "safety", row["goals"]["safety"])
    return row


def block(job, seed, repeat, weights, source, logging, technical):
    design, _, safety, support, theta0, signals = archived(seed, repeat, technical)
    assert design["source_sha256"] == source["final_sha256"] and fingerprint(theta0) == fingerprint(weights["theta0"])
    assert all(r["deaths"] > 0 and r["variance"] > 1e-8 for r in support)
    seal_path = job / "done.json"
    if seal_path.exists():
        seal = read(seal_path)
        folder = job / seal["attempt"]
        assert digest(folder / "result.json") == seal["sha256"]
        return verify(folder, signals, logging)
    folder = job / f"attempt_{len(list(job.glob('attempt_*'))):03d}"
    trial = folder / "safety"
    trial.mkdir(parents=True)
    rng = torch.get_rng_state().clone()
    configs = [dict(c, reward_goal="avoid_imminent_threat_and_death") for c in design["configs"]]
    cfg = configs[0]
    logger = runner.PackedLogger(trial, cfg) if logging else None
    cells = {arm: runner.cell(arm, cfg, trial, weights, safety[:-1], safety[-1], design["order"], logger)
             for arm in ARMS}
    if logger is not None:
        logger.close()
    assert len({c["scores"]["0"]["loss"] for c in cells.values()}) == 1
    assert len({c["generator"] for c in cells.values()}) == 1
    torch.save([{k: b[k] for k in ("raw_rewards", "advantages")} for b in safety], trial / "targets.pt")
    record_artifact(trial, trial / "targets.pt", "targets_on_common_data")
    outcome = dict(cells=cells, logging=logging, configs=configs, config_sha256=[config_hash(c) for c in configs],
                   artifacts_sha256=digest(trial / "artifacts.jsonl"))
    atomic_json(trial / "result.json", outcome)
    start = start_evaluation(weights, design, folder)
    assert torch.equal(rng, torch.get_rng_state())
    result = folder / "result.json"
    atomic_json(result, dict(identity=contract(), seed=seed, repeat=repeat, provenance=signals, support=support,
                            goals={"safety": outcome}, start=start, logging=logging, technical=technical))
    row = verify(folder, signals, logging)
    atomic_json(seal_path, dict(attempt=folder.name, sha256=digest(result)))
    if not technical:
        print("SAFETY", seed, repeat, flush=True)
    return row


def work(i, root, tasks, logging, technical):
    if sys.platform == "win32":
        cores = runner.CORES[i]
        os.environ["THESIS_ACTOR_PROBE_CPUS"] = ",".join(map(str, cores))
        runner.base.pin_thread(cores[0])
    states = {s: dodge.source(s, technical) for s in {s for s, _ in tasks}}
    started = perf_counter()
    rows = [block(root / f"s{s}/r{r}", s, r, *states[s], logging, technical) for s, r in tasks]
    return rows, perf_counter() - started


def launch(pool, root, tasks, flags, technical):
    jobs = [pool.submit(work, i, root, tasks[i::2], flags[i], technical) for i in range(2)]
    return [j.result() for j in jobs]


def payload(row):
    keys = ("seed", "repeat", "provenance", "support", "start")
    return {**{k: row[k] for k in keys}, "cells": row["goals"]["safety"]["cells"]}


def calibrate(pool):
    oracle()
    root = OUT / "calibration"
    attempt = root / f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    launch(pool, attempt / "warm", [(s, 0) for s in sources.TECH], (True, False), True)
    samples = []
    for rep in REPEATS:
        tasks = [(s, rep) for s in sources.TECH]
        flags = (not rep, bool(rep))
        first = launch(pool, attempt / f"r{rep}/first", tasks, flags, True)
        second = launch(pool, attempt / f"r{rep}/second", tasks, flags[::-1], True)
        for i, (([a], at), ([b], bt)) in enumerate(zip(first, second, strict=True)):
            on, off = (at, bt) if flags[i] else (bt, at)
            samples.append(dict(seed=a["seed"], repeat=rep, on=on, off=off, bit_equal=payload(a) == payload(b)))
        atomic_json(attempt / "timing.json", samples)
        print("CAL", rep, [round(100*(s["on"]/s["off"]-1), 2) for s in samples[-2:]], flush=True)
    costs = [s["on"]/s["off"] - 1 for s in samples]
    passed = all(s["bit_equal"] for s in samples) and max(mean(costs), median(costs)) <= .05
    atomic_json(root / "summary.json", dict(identity=contract(), samples=samples, mean=mean(costs),
                                          median=median(costs), passed=passed, attempt=attempt.name,
                                          oracle_sha256=digest(OUT / "oracle.json")))
    print("GATE", passed, flush=True)
    return passed


def summarize(rows):
    index = {(r["seed"], r["repeat"]): r for r in rows}
    prior = prior_report()
    past = {(r["seed"], r["repeat"]): r for r in prior["rows"]}
    assert len(index) == len(rows) and index.keys() == past.keys()
    for key, row in index.items():
        assert row["start"]["seeds"] == past[key]["start"]["seeds"]
        assert row["provenance"]["inputs_sha256"] == past[key]["inputs_sha256"]
        for arm in ("keep", "actor"):
            assert row["start"]["evaluations"][arm]["threats"] == past[key]["start"]["evaluations"][arm]["threats"]
    d_safe = [[shared.deficit(index[s, r], "safety") for r in REPEATS] for s in sources.SEEDS]
    d_dodge = [[shared.deficit(past[s, r], "dodge") for r in REPEATS] for s in sources.SEEDS]
    delta = [[a - b for a, b in zip(x, y, strict=True)] for x, y in zip(d_safe, d_dodge, strict=True)]
    primary = shared.interval(d_safe)
    lo, hi = primary["ci95"]
    verdict = "uncertain"
    if lo > MARGIN and primary["positive"] >= 5 and primary["mean"] > primary["rms_repeat_sd"]:
        verdict = "deficit"
    elif hi < MARGIN:
        verdict = "material_deficit_not_shown"
    choices = []
    for seed, estimate in zip(sources.SEEDS, primary["per_history"], strict=True):
        rates = {arm: mean(index[seed, rep]["start"]["evaluations"][arm]["rate"] for rep in REPEATS)
                 for arm in ("keep", "actor")}
        baseline = "reset_actor" if rates["actor"] < rates["keep"] else "continue"
        flag = estimate > MARGIN
        decision = "reset_body_and_actor" if baseline == "reset_actor" and flag else baseline
        previous, = [r for r in prior["choices"] if r["seed"] == seed]
        choices.append(dict(seed=seed, rates=rates, deficit=estimate, flag=flag, baseline=baseline, diagnosis=decision,
                            dodge_baseline=previous["baseline"], dodge_diagnosis=previous["diagnosis"]))
    disagreements = [r["seed"] for r in choices if r["baseline"] != r["diagnosis"]]
    return dict(safety=primary, safety_minus_dodge=shared.interval(delta), verdict=verdict, choices=choices,
                disagreements=disagreements, flags=[r["seed"] for r in choices if r["flag"]],
                live_comparison_supported=len(disagreements) >= shared.MIN_DISAGREEMENTS)


def science(pool):
    gate_path, oracle_path = OUT / "calibration/summary.json", OUT / "oracle.json"
    gate = read(gate_path)
    assert gate["passed"] and gate["identity"] == contract() and gate["oracle_sha256"] == digest(oracle_path)
    costs = [s["on"]/s["off"] - 1 for s in gate["samples"]]
    assert len(costs) == 4 and all(s["bit_equal"] for s in gate["samples"]) and max(mean(costs), median(costs)) <= .05
    tasks = [(s, r) for r in REPEATS for s in sources.SEEDS]
    checks = []
    for s, r in tasks:
        _, _, _, support, _, signals = archived(s, r, False)
        checks.append(dict(seed=s, repeat=r, support=support, source=signals))
    support_path = OUT / "support.json"
    passed = all(log["deaths"] > 0 and log["variance"] > 1e-8 for c in checks for log in c["support"])
    atomic_json(support_path, dict(identity=contract(), passed=passed, checks=checks))
    assert passed
    runs = launch(pool, OUT / "science", tasks, (True, True), False)
    rows = sorted([r for worker, _ in runs for r in worker], key=lambda r: (r["seed"], r["repeat"]))
    result = summarize(rows)
    atomic_json(OUT / "summary.json", dict(identity=contract(), rows=rows, gate_sha256=digest(gate_path),
                                          support_sha256=digest(support_path), **result))
    print("RESULT", result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "science"))
    args = parser.parse_args()
    runner.worker_init()
    manifest = OUT / "dependency_manifest.json"
    if manifest.exists():
        assert read(manifest) == contract()
    else:
        atomic_json(manifest, contract())
    with ProcessPoolExecutor(max_workers=2, initializer=runner.worker_init) as pool:
        if args.phase == "calibrate":
            if not calibrate(pool):
                raise SystemExit(1)
        else:
            science(pool)


if __name__ == "__main__":
    main()
