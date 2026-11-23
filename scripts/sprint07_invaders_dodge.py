"""Compare aged and initial PPO bodies after changing reward in Space Invaders."""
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
from scripts import sprint07_independent_reward as shared
from scripts import sprint07_invaders_sources as sources


runner, read = sources.runner, sources.read
OUT = sources.transfer.ROOT / "runs/causal-trainability/sprint07_invaders_dodge_v1"
GOALS = ("native", "dodge")
REPEATS, ARMS = shared.REPEATS, shared.ARMS
STICKY, MARGIN = shared.STICKY, shared.MARGIN
CANNON, BULLET = 0, 5


@lru_cache(maxsize=1)
def source_report():
    summary = read(sources.OUT / "summary.json")
    identity = read(sources.OUT / "dependency_manifest.json")
    assert summary["identity"] == identity and identity["files"] == sources.contract()["files"]
    gate = sources.OUT / "calibration/summary.json"
    assert digest(gate) == summary["gate_sha256"] and read(gate)["passed"]
    assert [r["seed"] for r in summary["sources"]] == list(sources.SEEDS)
    return summary


@lru_cache(maxsize=1)
def contract():
    source_report()
    files = dict(script=__file__, sources=sources.__file__, protocol=sources.PROTOCOL, runner=runner.__file__,
                 common=shared.__file__, collector=runner.base.__file__, targets=shared.targets.__file__,
                 source_summary=sources.OUT / "summary.json")
    return dict(files={k: digest(v) for k, v in files.items()}, revision=code_revision(), goals=list(GOALS),
                seeds=list(sources.SEEDS), repeats=list(REPEATS), sticky=STICKY, margin=MARGIN)


def source(seed, technical):
    summary = source_report()
    root = sources.OUT / "science"
    steps = sources.STEPS
    if technical:
        calibration = read(sources.OUT / "calibration/summary.json")
        stage = "r0/first" if seed == sources.TECH[0] else "r0/second"
        root = sources.OUT / "calibration" / calibration["attempt"] / stage
        steps = sources.TECH_STEPS
    expected = dict(seed=seed, steps=steps, technical=technical, logging=True)
    folder, row = sources.sealed(root / f"s{seed}", expected, summary["identity"])
    if not technical:
        assert row == summary["sources"][sources.SEEDS.index(seed)]
    assert row["config"]["game"] == sources.GAME and row["config"]["sticky_action_prob"] == .10
    return torch.load(folder / "final.pt", weights_only=True, map_location="cpu"), row


def events(before, after, done):
    start, end = before[:, CANNON, 9], after[:, CANNON, 9]
    assert torch.all(start.sum(-1) == 1) and torch.all(end.sum(-1) == 1)
    column = start.argmax(-1, keepdim=True)
    threat = before[:, BULLET, 8].gather(1, column).flatten().bool()
    dodged = threat & (end.argmax(-1) != column.flatten()) & ~done.bool()
    return threat, dodged


def relabel(batch, cfg):
    shape = batch["shape"]
    obs = batch["obs"].reshape((*shape, *batch["obs"].shape[1:]))
    after = torch.cat((obs[1:], batch["next_obs"][None]), dim=0).flatten(0, 1)
    threat, dodged = events(batch["obs"], after, batch["dones"])
    assert not batch["values"].any()
    gae = shared.targets.zero_gae
    assert torch.equal(gae(batch["raw_rewards"], batch["dones"], shape, cfg), batch["advantages"])
    rewards = dodged.to(batch["raw_rewards"].dtype)
    advantages = gae(rewards, batch["dones"], shape, cfg)
    altered = dict(batch, raw_rewards=rewards, rewards=rewards, advantages=advantages, returns=advantages)
    support = dict(n=len(rewards), threats=int(threat.sum()), dodges=int(dodged.sum()),
                   native_reward=float(batch["raw_rewards"].sum()), advantage_variance=float(advantages.var()))
    return altered, support


@torch.no_grad()
def evaluate_dodge(model, cfg, seeds):
    env = VecMinAtar(cfg, seeds["environment"])
    generator = torch.Generator().manual_seed(seeds["policy"])
    before = torch.tensor(env.observations())
    threats = dodges = 0
    for _ in range(8192 // cfg["num_envs"]):
        logits, _ = model(before)
        actions = torch.multinomial(logits.softmax(-1), 1, generator=generator).flatten().numpy()
        _, done, _ = env.step(actions)
        after = torch.tensor(env.observations())
        danger, success = events(before, after, torch.tensor(done))
        threats += int(danger.sum())
        dodges += int(success.sum())
        before = after
    return dict(n=8192, threats=threats, dodges=dodges, rate=dodges/8192)


def compare_start(weights, cfg, seed, repeat, folder):
    seeds = {k: seed_of("s07-invaders-start", seed, repeat, k) for k in ("environment", "policy")}
    old = model_from(weights["model"], cfg)
    uniform = runner.base.learner(cfg, folder, weights["theta0"]).model
    return dict(seeds=seeds, evaluations={arm: evaluate_dodge(model, cfg, seeds)
                                         for arm, model in (("keep", old), ("actor", uniform))})


def oracle(cfg):
    seed = seed_of("s07-invaders-oracle")
    cfg = dict(cfg, episode_cap=64, sticky_action_prob=STICKY)
    env = VecMinAtar(cfg, seed)
    generator = torch.Generator().manual_seed(seed)
    checked = dodges = terminals = timeouts = 0
    for _ in range(2048 // cfg["num_envs"]):
        before = torch.tensor(env.observations())
        prev = [(int(src.env.pos), bool(src.env.e_bullet_map[8, src.env.pos])) for src in env.envs]
        actions = torch.randint(cfg["num_actions"], (cfg["num_envs"],), generator=generator).numpy()
        _, done, truncated = env.step(actions)
        after = torch.tensor(env.observations())
        hazard, found = events(before, after, torch.tensor(done))
        expected = [risk and not end and prev_x != src.env.pos for (prev_x, risk), end, src in
                    zip(prev, done, env.envs, strict=True)]
        assert found.tolist() == expected and hazard.tolist() == [risk for _, risk in prev]
        checked += len(done)
        dodges += int(found.sum())
        terminals += int(done.sum()) - len(truncated)
        timeouts += len(truncated)
    assert checked == 2048 and min(dodges, terminals, timeouts) > 0
    atomic_json(OUT / "oracle.json", dict(identity=contract(), config=cfg, seed=seed, checked=checked,
                                         dodges=dodges, terminals=terminals, timeouts=timeouts))


def prepare(folder, seed, repeat, weights, src, technical):
    path = folder / "design.json"
    if path.exists():
        record = read(path)
        assert record["identity"] == contract() and record["source_sha256"] == src["final_sha256"]
        assert digest(folder / "inputs.pt") == record["inputs_sha256"]
        return record
    folder.mkdir(parents=True, exist_ok=True)
    cfg = dict(src["config"], sticky_action_prob=STICKY, num_steps=256, total_steps=2048,
               update_epochs=2, vf_coef=0., ent_coef=0.)
    evaluation_cfg = dict(cfg, num_steps=1024, total_steps=8192)
    scope = ("s07-invaders-stream", "technical" if technical else "science", seed, repeat)
    seeds = [{k: seed_of(*scope, split, k) for k in ("environment", "policy")} for split in range(runner.BLOCKS + 1)]
    assert all(len({s[k] for s in seeds}) == len(seeds) for k in ("environment", "policy"))
    order = seed_of(*scope, "order")
    configs = [cfg] * runner.BLOCKS + [evaluation_cfg]
    native = [runner.base.collect(c, folder, weights["theta0"], v) for c, v in zip(configs, seeds, strict=True)]
    converted = [relabel(batch, c) for batch, c in zip(native, configs, strict=True)]
    dodge, support = zip(*converted, strict=True)
    supported = all(s["dodges"] >= (8 if i == runner.BLOCKS else 1) and s["advantage_variance"] > 1e-8
                    for i, s in enumerate(support))
    torch.save(dict(batches=native, theta0=weights["theta0"]), folder / "inputs.pt")
    record_artifact(folder, folder / "inputs.pt", "common_stream_and_theta0")
    row = dict(identity=contract(), seed=seed, repeat=repeat, technical=technical, source_sha256=src["final_sha256"],
               inputs_sha256=digest(folder / "inputs.pt"), seeds=seeds, order=order, configs=[cfg, evaluation_cfg],
               support=list(support), supported=supported,
               batch_hashes={g: [fingerprint(b) for b in batches] for g, batches in zip(GOALS, (native, dodge), strict=True)})
    assert len(set(row["batch_hashes"]["native"])) == len(native)
    atomic_json(path, row)
    return row


def batches_from(folder, design):
    path = folder / "inputs.pt"
    assert digest(path) == design["inputs_sha256"]
    inputs = torch.load(path, weights_only=True, map_location="cpu")
    native = inputs["batches"]
    altered = [relabel(b, design["configs"][int(i == runner.BLOCKS)]) for i, b in enumerate(native)]
    dodge, support = zip(*altered, strict=True)
    batches = {g: b for g, b in zip(GOALS, (native, dodge), strict=True)}
    assert list(support) == design["support"]
    assert design["batch_hashes"] == {g: [fingerprint(b) for b in v] for g, v in batches.items()}
    return batches, inputs["theta0"]


def verify_run(folder, design, logging):
    row = read(folder / "result.json")
    assert row["identity"] == contract() and row["logging"] == logging
    for key in ("seed", "repeat", "source_sha256", "inputs_sha256", "batch_hashes"):
        assert row[key] == design[key]
    for g in GOALS:
        shared.verify_goal(folder / g, row["goals"][g])
    return row


def block(job, data, design, weights, logging):
    path = job / "done.json"
    if path.exists():
        seal = read(path)
        folder = job / seal["attempt"]
        assert digest(folder / "result.json") == seal["sha256"]
        return verify_run(folder, design, logging)
    folder = job / f"attempt_{len(list(job.glob('attempt_*'))):03d}"
    folder.mkdir(parents=True)
    assert design["supported"]
    rng = torch.get_rng_state().clone()
    batches, theta0 = batches_from(data, design)
    assert fingerprint(weights["theta0"]) == fingerprint(theta0)
    goals = {}
    for goal, stream in batches.items():
        configs = [dict(c, reward_goal=goal) for c in design["configs"]]
        cfg = configs[0]
        trial = folder / goal
        trial.mkdir()
        logger = runner.PackedLogger(trial, cfg) if logging else None
        cells = {arm: runner.cell(arm, cfg, trial, weights, stream[:-1], stream[-1], design["order"], logger)
                 for arm in ARMS}
        if logger is not None:
            logger.close()
        assert len({c["scores"]["0"]["loss"] for c in cells.values()}) == 1
        assert len({c["generator"] for c in cells.values()}) == 1
        torch.save([{k: b[k] for k in ("raw_rewards", "advantages")} for b in stream], trial / "targets.pt")
        record_artifact(trial, trial / "targets.pt", "targets_on_common_data")
        goals[goal] = dict(cells=cells, logging=logging, configs=configs, config_sha256=[config_hash(c) for c in configs],
                           artifacts_sha256=digest(trial / "artifacts.jsonl"))
        atomic_json(trial / "result.json", goals[goal])
    start = compare_start(weights, design["configs"][1], design["seed"], design["repeat"], folder)
    assert torch.equal(rng, torch.get_rng_state())
    keys = ("seed", "repeat", "source_sha256", "inputs_sha256", "batch_hashes")
    result = folder / "result.json"
    atomic_json(result, dict(**{k: design[k] for k in keys}, identity=contract(), logging=logging, goals=goals, start=start))
    row = verify_run(folder, design, logging)
    atomic_json(path, dict(attempt=folder.name, sha256=digest(result)))
    if not design["technical"]:
        print("DODGE", design["seed"], design["repeat"], flush=True)
    return row


def work(i, root, inputs, tasks, flags, technical, phase):
    if sys.platform == "win32":
        cores = runner.CORES[i]
        os.environ["THESIS_ACTOR_PROBE_CPUS"] = ",".join(map(str, cores))
        runner.base.pin_thread(cores[0])
    source_by_seed = {s: source(s, technical) for s in {s for s, _ in tasks}}
    started = perf_counter()
    results = []
    for seed, rep in tasks:
        data = inputs / f"s{seed}/r{rep}"
        weights, row = source_by_seed[seed]
        design = prepare(data, seed, rep, weights, row, technical)
        results.append(design if phase == "prepare" else block(root / f"s{seed}/r{rep}", data, design, weights, flags[i]))
    return results, perf_counter() - started


def launch(pool, root, inputs, tasks, flags, technical, phase="measure"):
    jobs = [pool.submit(work, i, root, inputs, tasks[i::2], flags, technical, phase) for i in range(2)]
    return [job.result() for job in jobs]


def payload(row):
    return dict(common={k: row[k] for k in ("seed", "repeat", "source_sha256", "inputs_sha256", "batch_hashes", "start")},
                goals={g: row["goals"][g]["cells"] for g in GOALS})


def calibrate(pool):
    root = OUT / "calibration"
    inputs = root / "inputs"
    attempt = root / f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    tasks = [(s, r) for r in REPEATS for s in sources.TECH]
    prep = launch(pool, attempt, inputs, tasks, (True, True), True, "prepare")
    assert all(r["supported"] for group, _ in prep for r in group)
    oracle(sources.contract()["config"])
    launch(pool, attempt / "warm", inputs, tasks[:2], (True, False), True)
    samples = []
    for rep in REPEATS:
        specs = [(s, rep) for s in sources.TECH]
        flags = (not rep, bool(rep))
        first = launch(pool, attempt / f"r{rep}/first", inputs, specs, flags, True)
        second = launch(pool, attempt / f"r{rep}/second", inputs, specs, flags[::-1], True)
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


def cross_score(root, inputs, row):
    key = f"s{row['seed']}/r{row['repeat']}"
    data, job = inputs / key, root / key
    design = read(data / "design.json")
    sealed = read(job / "done.json")
    folder = job / sealed["attempt"]
    assert digest(folder / "result.json") == sealed["sha256"]
    common, _ = batches_from(data, design)
    result = {}
    for goal in GOALS:
        bundle = dict(shared.snapshots_for(folder / goal))
        result[goal] = {}
        for arm, snapshots in bundle.items():
            cfg = design["configs"][0]
            evaluators = {str(u): model_from(snapshots[f"{arm}_u{u}"]["model"], cfg) for u in (0, 32)}
            scores = {target: {t: runner.evaluate(m, stream[-1], cfg) for t, m in evaluators.items()}
                      for target, stream in common.items()}
            assert all(row["goals"][goal]["cells"][arm]["scores"][t] == v for t, v in scores[goal].items())
            result[goal][arm] = scores
    return dict(result_sha256=sealed["sha256"], cross=result, support=design["support"])


def summary(rows):
    index = {(r["seed"], r["repeat"]): r for r in rows}
    assert index.keys() == {(s, r) for s in sources.SEEDS for r in REPEATS}

    def by_history(func):
        return shared.interval([[func(index[s, r]) for r in REPEATS] for s in sources.SEEDS])

    effects = {goal: by_history(lambda row: shared.deficit(row, goal)) for goal in GOALS}
    effects["dodge_minus_native"] = by_history(lambda row: shared.deficit(row, "dodge") - shared.deficit(row, "native"))
    for target, other in (("dodge", "native"), ("native", "dodge")):
        for arm in ARMS:
            def benefit(row):
                own = row["cross"][target][arm][target]
                alternate = row["cross"][other][arm][target]
                return (own["0"]["loss"] - own["32"]["loss"]) - (alternate["0"]["loss"] - alternate["32"]["loss"])
            effects[f"{target}_training_specialization_{arm}"] = by_history(benefit)
    primary = effects["dodge"]
    lo, hi = primary["ci95"]
    verdict = "uncertain"
    if lo > MARGIN and primary["positive"] >= 5 and primary["mean"] > primary["rms_repeat_sd"]:
        verdict = "deficit"
    elif hi < MARGIN:
        verdict = "material_deficit_not_shown"
    choices = []
    for seed, estimate in zip(sources.SEEDS, primary["per_history"], strict=True):
        rates = {arm: mean(index[seed, r]["start"]["evaluations"][arm]["rate"] for r in REPEATS)
                 for arm in ("keep", "actor")}
        baseline = "reset_actor" if rates["keep"] < rates["actor"] else "continue"
        diagnosis = "reset_body_and_actor" if baseline == "reset_actor" and estimate > MARGIN else baseline
        choices.append(dict(seed=seed, rates=rates, deficit=estimate, baseline=baseline, diagnosis=diagnosis))
    disagreements = [c["seed"] for c in choices if c["baseline"] != c["diagnosis"]]
    return dict(effects=effects, verdict=verdict, choices=choices, disagreements=disagreements,
                live_comparison_supported=len(disagreements) >= shared.MIN_DISAGREEMENTS)


def science(pool):
    path = OUT / "calibration/summary.json"
    gate = read(path)
    costs = [s["on"]/s["off"] - 1 for s in gate["samples"]]
    assert len(costs) == 4 and gate["identity"] == contract() and gate["passed"] and source_report()["quality_gate"]
    assert all(s["bit_equal"] for s in gate["samples"]) and max(mean(costs), median(costs)) <= .05
    assert digest(OUT / "oracle.json") == gate["oracle_sha256"]
    root, inputs = OUT / "science", OUT / "science_inputs"
    tasks = [(s, r) for r in REPEATS for s in sources.SEEDS]
    prep = launch(pool, root, inputs, tasks, (True, True), False, "prepare")
    designs = sorted([r for group, _ in prep for r in group], key=lambda r: (r["seed"], r["repeat"]))
    support_path = OUT / "data_gate.json"
    atomic_json(support_path, dict(identity=contract(), data=designs, passed=all(d["supported"] for d in designs)))
    assert all(d["supported"] for d in designs)
    outcomes = launch(pool, root, inputs, tasks, (True, True), False)
    ordered = sorted([r for group, _ in outcomes for r in group], key=lambda r: (r["seed"], r["repeat"]))
    rows = [dict(row, **cross_score(root, inputs, row)) for row in ordered]
    result = summary(rows)
    atomic_json(OUT / "summary.json", dict(identity=contract(), gate_sha256=digest(path), rows=rows,
                                          data_gate_sha256=digest(support_path), **result))
    print("RESULT", result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "science"))
    args = parser.parse_args()
    runner.worker_init()
    path = OUT / "dependency_manifest.json"
    if path.exists():
        assert read(path) == contract()
    else:
        atomic_json(path, contract())
    with ProcessPoolExecutor(max_workers=2, initializer=runner.worker_init) as pool:
        if args.phase == "calibrate":
            if not calibrate(pool):
                raise SystemExit(1)
        else:
            science(pool)


if __name__ == "__main__":
    main()
