"""Run the frozen common-data deficit screen before any live repair outcomes."""
import argparse
import io
import json
import math
import os
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean, median, stdev
from time import perf_counter

import torch

from causal_trainability.ppo_minatar import seed_of
from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import config_hash, record_artifact
from scripts import sprint07_actor_targets as targets
from scripts import sprint07_independent_sources as sources
from scripts import sprint07_live_reward as live


runner, base, read = sources.runner, sources.runner.base, sources.transfer.read
OUT = sources.transfer.ROOT / "runs/causal-trainability/sprint07_independent_reward_v2"
GOALS = ("native", "left")
ARMS = ("aged_full", "fresh_full")
REPEATS = (0, 1)
STICKY, MARGIN, MIN_DISAGREEMENTS = .25, .001, 4


@lru_cache(maxsize=1)
def source_manifest():
    identity = read(sources.OUT / "dependency_manifest.json")
    summary = read(sources.OUT / "summary.json")
    assert identity == summary["identity"]
    assert identity["source"] == sources.transfer.identity()
    assert identity["gate_sha256"] == sources.transfer.gate()
    assert identity["script_sha256"] == digest(sources.__file__)
    assert identity["protocol_sha256"] == digest(sources.PROTOCOL)
    assert identity["seeds"] == list(sources.SEEDS)
    assert [r["seed"] for r in summary["sources"]] == list(sources.SEEDS)
    return summary


@lru_cache(maxsize=1)
def contract():
    source_manifest()
    dependencies = (__file__, sources.__file__, sources.PROTOCOL, runner.__file__, base.__file__,
                    targets.__file__, live.__file__, sources.OUT / "summary.json")
    return dict(files={os.path.basename(p): digest(p) for p in dependencies}, seeds=list(sources.SEEDS),
                revision=sources.transfer.code_revision(), goal=list(GOALS), arms=list(ARMS), sticky=STICKY,
                repeats=list(REPEATS), margin=MARGIN, minimum_disagreements=MIN_DISAGREEMENTS)


def weights_for(seed, calibration):
    if calibration:
        return base.source_weights(seed, True)
    summary = source_manifest()
    attempt, row = sources.sealed(seed, summary["identity"])
    previous, = [r for r in summary["sources"] if r["seed"] == seed]
    assert all(row[k] == previous[k] for k in ("config", "config_sha256", "seeds", "final_sha256"))
    assert digest(attempt / "result.json") == previous["result_sha256"]
    return torch.load(attempt / "final.pt", weights_only=True, map_location="cpu"), row["config"], row["final_sha256"]


def compare_start(folder, seed, repeat, weights, cfg):
    seeds = {name: seed_of("s07-independent-transfer", seed, repeat, name) for name in ("eval_env", "eval_policy")}
    results = {}
    for arm in ("keep", "actor"):
        agent, _ = live.initial_learner(folder, seed, repeat, arm, weights, cfg)
        assert not agent.optimizer.state
        results[arm] = live.compact_eval(live.evaluation(agent.model, cfg, seeds))
    return dict(seeds=seeds, evaluations=results)


def verify(job, expected):
    seal = read(job / "done.json")
    folder = job / seal["attempt"]
    path = folder / "result.json"
    assert digest(path) == seal["sha256"]
    return verify_attempt(folder, expected)


def snapshots_for(folder):
    blob = (folder / runner.SNAPSHOTS).read_bytes()
    offset = 0
    for arm in ARMS:
        size, = struct.unpack_from("<Q", blob, offset)
        offset += 8
        assert 0 < size <= len(blob) - offset
        with io.BytesIO(memoryview(blob)[offset:offset + size]) as stream:
            snapshots = torch.load(stream, weights_only=True, map_location="cpu")
        assert set(snapshots) == {f"{arm}_u{u}" for u in runner.POINTS}
        yield arm, snapshots
        offset += size
    assert offset == len(blob)


def verify_goal(folder, expected):
    row = read(folder / "result.json")
    assert row == expected
    assert row["config_sha256"] == [config_hash(c) for c in row["configs"]]
    index = folder / "artifacts.jsonl"
    assert digest(index) == row["artifacts_sha256"]
    files = {entry["path"]: entry["sha256"] for entry in map(json.loads, index.read_text(encoding="utf-8").splitlines())}
    assert "targets.pt" in files and all(digest(folder / file) == sha for file, sha in files.items())
    if row["logging"]:
        telemetry = "telemetry/actor_probe.jsonl"
        assert {runner.SNAPSHOTS, telemetry} <= files.keys()
        trace = [json.loads(line) for line in (folder / telemetry).read_text(encoding="utf-8").splitlines()]
        assert len(trace) == len(ARMS) * len(runner.POINTS)
        for arm, snapshots in snapshots_for(folder):
            kept = [entry for entry in trace if entry["run_id"] == arm]
            assert tuple(entry["update"] for entry in kept) == runner.POINTS
            assert all(set(entry["layers"]) == {"actor", "critic", "conv", "fc"} for entry in kept)
            final = snapshots[f"{arm}_u{runner.POINTS[-1]}"]
            assert row["cells"][arm]["state"] == fingerprint({k: final[k] for k in ("model", "optimizer")})


def verify_attempt(folder, expected):
    path = folder / "result.json"
    row = read(path)
    assert tuple(row[k] for k in ("seed", "repeat", "source_sha256", "logging", "calibration")) == expected
    assert row["identity"] == contract() and digest(folder / "inputs.pt") == row["inputs_sha256"]
    for goal in GOALS:
        assert digest(folder / goal / "result.json") == row["goal_sha256"][goal]
        verify_goal(folder / goal, row["goals"][goal])
    return row, folder


def block(job, seed, repeat, source, logging, calibration):
    weights, source_cfg, sha = source
    expected = (seed, repeat, sha, logging, calibration)
    if (job / "done.json").exists():
        return verify(job, expected)[0]
    rng = torch.get_rng_state().clone()
    folder = job / f"attempt_{len(list(job.glob('attempt_*'))):03d}"
    folder.mkdir(parents=True, exist_ok=False)
    cfg = dict(source_cfg, sticky_action_prob=STICKY, num_steps=256, total_steps=2048,
               update_epochs=2, vf_coef=0., ent_coef=0.)
    ev_cfg = dict(cfg, num_steps=1024, total_steps=8192)
    namespace = ("s07-independent", "technical" if calibration else "science", seed, repeat)
    seeds = [{k: seed_of(*namespace, i, k) for k in ("environment", "policy")} for i in range(runner.BLOCKS + 1)]
    assert all(len({s[k] for s in seeds}) == len(seeds) for k in ("environment", "policy"))
    order = seed_of(*namespace, "order")
    native = [base.collect(cfg, folder, weights["theta0"], s) for s in seeds[:-1]]
    native.append(base.collect(ev_cfg, folder, weights["theta0"], seeds[-1]))
    native_hashes = [fingerprint(batch) for batch in native]
    assert len(set(native_hashes)) == len(native_hashes)
    label = "left_after_action_if_alive"
    left_cfg, left_eval = (dict(c, reward_goal=label) for c in (cfg, ev_cfg))
    relabelled = [targets.relabel(batch, left_eval if i == len(native) - 1 else left_cfg)
                  for i, batch in enumerate(native)]
    left, support = zip(*relabelled, strict=True)
    start = compare_start(folder, seed, repeat, weights, left_eval)
    per_goal = {}
    goals = ((cfg, ev_cfg, native), (left_cfg, left_eval, left))
    for goal, (train_cfg, eval_cfg, batches) in zip(GOALS, goals, strict=True):
        trial = folder / goal
        trial.mkdir()
        logger = runner.PackedLogger(trial, train_cfg) if logging else None
        cells = {arm: runner.cell(arm, train_cfg, trial, weights, batches[:-1], batches[-1], order, logger)
                 for arm in ARMS}
        if logger is not None:
            logger.close()
        assert len({cell["scores"]["0"]["loss"] for cell in cells.values()}) == 1
        assert len({cell["generator"] for cell in cells.values()}) == 1
        labels = [{k: batch[k] for k in ("raw_rewards", "advantages")} for batch in batches]
        torch.save(labels, trial / "targets.pt")
        record_artifact(trial, trial / "targets.pt", "targets_on_common_data")
        per_goal[goal] = dict(cells=cells, logging=logging, configs=[train_cfg, eval_cfg],
                              config_sha256=[config_hash(c) for c in (train_cfg, eval_cfg)],
                              batch_hashes=[fingerprint(batch) for batch in batches],
                              artifacts_sha256=digest(trial / "artifacts.jsonl"))
        atomic_json(trial / "result.json", per_goal[goal])
    assert native_hashes == [fingerprint(batch) for batch in native]
    assert torch.equal(rng, torch.get_rng_state())
    torch.save(dict(train=native[:-1], evaluation=native[-1], theta0=weights["theta0"]), folder / "inputs.pt")
    record_artifact(folder, folder / "inputs.pt", "common_stream_and_theta0")
    path = folder / "result.json"
    atomic_json(path, dict(identity=contract(), seed=seed, repeat=repeat, source_sha256=sha, logging=logging,
                           calibration=calibration, seeds=seeds, order=order, support=support, start=start,
                           inputs_sha256=digest(folder / "inputs.pt"), goals=per_goal,
                           goal_sha256={goal: digest(folder / goal / "result.json") for goal in GOALS}))
    result, _ = verify_attempt(folder, expected)
    atomic_json(job / "done.json", dict(attempt=folder.name, sha256=digest(path)))
    return result


def slot(number, root, tasks, logging, calibration):
    if sys.platform == "win32":
        cores = runner.CORES[number]
        os.environ["THESIS_ACTOR_PROBE_CPUS"] = ",".join(map(str, cores))
        base.pin_thread(cores[0])
    weights = {seed: weights_for(seed, calibration) for seed in {s for s, _ in tasks}}
    started = perf_counter()
    rows = [block(root / f"s{s}/r{r}", s, r, weights[s], logging, calibration) for s, r in tasks]
    return rows, perf_counter() - started


def run(pool, root, tasks, flags, calibration):
    jobs = [pool.submit(slot, i, root, tasks[i::2], flag, calibration) for i, flag in enumerate(flags)]
    return [job.result() for job in jobs]


def equal_payload(row):
    payload_keys = ("seeds", "order", "support", "start", "source_sha256")
    return dict(common={key: row[key] for key in payload_keys},
                goals={goal: {k: data[k] for k in ("cells", "batch_hashes", "config_sha256")}
                       for goal, data in row["goals"].items()})


def calibrate(pool):
    root = OUT / "calibration"
    attempt = root / f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    run(pool, attempt / "warm", [(100, 0), (101, 0)], (True, False), True)
    samples = []
    for repeat in REPEATS:
        tasks = [(s, repeat) for s in (100, 101, 102, 103)]
        flags = (not repeat, bool(repeat))
        first = run(pool, attempt / f"r{repeat}/first", tasks, flags, True)
        second = run(pool, attempt / f"r{repeat}/second", tasks, flags[::-1], True)
        for i, ((a, at), (b, bt)) in enumerate(zip(first, second, strict=True)):
            equal = all(equal_payload(x) == equal_payload(y) for x, y in zip(a, b, strict=True))
            on, off = (at, bt) if flags[i] else (bt, at)
            samples.append(dict(slot=i, repeat=repeat, on=on, off=off, bit_equal=equal))
        atomic_json(attempt / "timing.json", samples)
        print("CAL", repeat, [round(100*(s["on"]/s["off"] - 1), 2) for s in samples[-2:]], flush=True)
    costs = [s["on"] / s["off"] - 1 for s in samples]
    passed = all(s["bit_equal"] for s in samples) and max(mean(costs), median(costs)) <= .05
    atomic_json(root / "summary.json", dict(identity=contract(), attempt=attempt.name, passed=passed,
                                          samples=samples, mean=mean(costs), median=median(costs)))
    print("GATE", passed, flush=True)
    return passed


def deficit(row, goal):
    cells = row["goals"][goal]["cells"]
    gains = {arm: cells[arm]["scores"]["0"]["loss"] - cells[arm]["scores"]["32"]["loss"] for arm in ARMS}
    return gains["fresh_full"] - gains["aged_full"]


def interval(samples):
    paired = [mean(x) for x in samples]
    assert len(paired) == len(sources.SEEDS) and all(len(x) == len(REPEATS) for x in samples)
    center = mean(paired)
    half = 2.570581835636314 * stdev(paired) / math.sqrt(len(paired))
    return dict(mean=center, ci95=[center-half, center+half], positive=sum(x > 0 for x in paired),
                rms_repeat_sd=math.sqrt(mean(stdev(x)**2 for x in samples)), per_history=paired)


def summarize(rows):
    index = {(r["seed"], r["repeat"]): r for r in rows}
    assert len(index) == len(rows) == len(sources.SEEDS) * len(REPEATS)
    effects = {}
    values = {goal: [[deficit(index[s, r], goal) for r in REPEATS] for s in sources.SEEDS] for goal in GOALS}
    for goal in GOALS:
        effects[goal] = interval(values[goal])
    effects["left_minus_native"] = interval([[l - n for l, n in zip(a, b, strict=True)]
        for a, b in zip(values["left"], values["native"], strict=True)])
    primary = effects["left"]
    lo, hi = primary["ci95"]
    verdict = "uncertain"
    if lo > MARGIN and primary["positive"] >= 5 and primary["mean"] > primary["rms_repeat_sd"]:
        verdict = "deficit"
    elif hi < MARGIN:
        verdict = "material_deficit_not_shown"
    choices = []
    for seed, estimate in zip(sources.SEEDS, primary["per_history"], strict=True):
        rates = {a: mean(index[seed, r]["start"]["evaluations"][a]["rate"] for r in REPEATS)
                 for a in ("keep", "actor")}
        baseline = "reset_actor" if rates["keep"] < rates["actor"] else "continue"
        diagnosis = "reset_body_and_actor" if baseline == "reset_actor" and estimate > MARGIN else baseline
        choices.append(dict(seed=seed, rates=rates, deficit=estimate, baseline=baseline, diagnosis=diagnosis))
    disagreements = [r["seed"] for r in choices if r["baseline"] != r["diagnosis"]]
    return dict(effects=effects, verdict=verdict, choices=choices, disagreements=disagreements,
                live_comparison_supported=len(disagreements) >= MIN_DISAGREEMENTS)


def science(pool):
    path = OUT / "calibration/summary.json"
    gate = read(path)
    costs = [s["on"] / s["off"] - 1 for s in gate["samples"]]
    assert gate["passed"] and gate["identity"] == contract() and len(costs) == 4
    assert all(s["bit_equal"] for s in gate["samples"]) and max(mean(costs), median(costs)) <= .05
    tasks = [(s, r) for r in REPEATS for s in sources.SEEDS]
    runs = run(pool, OUT / "science", tasks, (True, True), False)
    rows = sorted([row for group, _ in runs for row in group], key=lambda r: (r["seed"], r["repeat"]))
    answer = summarize(rows)
    atomic_json(OUT / "summary.json", dict(identity=contract(), gate_sha256=digest(path), rows=rows, **answer))
    print("RESULT", answer, flush=True)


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
