"""Measure the age contrast on sealed common-data streams."""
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

from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from scripts import sprint07_age_sources as age


baseline, runner, read = age.baseline, age.runner, age.read
OUT = age.transfer.ROOT / "runs/causal-trainability/sprint07_age_reward_v1"
AGES = ("middle", "extended")
GOALS, REPEATS = baseline.GOALS, baseline.REPEATS


@lru_cache(maxsize=1)
def archives():
    extension = read(age.OUT / "summary.json")
    prior = read(baseline.OUT / "summary.json")
    age_gate = age.OUT / "calibration/summary.json"
    old_gate = baseline.OUT / "calibration/summary.json"
    assert extension["gate_sha256"] == digest(age_gate) and prior["gate_sha256"] == digest(old_gate)
    assert read(age_gate)["passed"] and read(old_gate)["passed"]
    previous_export = age.transfer.ROOT / "research/results/sprint07-independent-reward/manifest.json"
    assert read(previous_export)["raw_summary_sha256"] == digest(baseline.OUT / "summary.json")
    assert extension["identity"]["files"] == age.contract()["files"]
    assert prior["identity"]["files"] == baseline.contract()["files"]
    assert sorted(r["seed"] for r in extension["sources"]) == list(age.sources.SEEDS)
    assert len(prior["rows"]) == len(age.sources.SEEDS) * len(REPEATS)
    return extension, prior


@lru_cache(maxsize=1)
def contract():
    archives()
    deps = dict(script=__file__, protocol=age.PROTOCOL, source_script=age.__file__, baseline=baseline.__file__,
                extension=age.OUT / "summary.json", prior=baseline.OUT / "summary.json")
    return dict(files={k: digest(v) for k, v in deps.items()}, revision=age.transfer.code_revision(),
                ages=list(AGES), goals=list(GOALS), seeds=list(age.sources.SEEDS), repeats=list(REPEATS))


def attempt(job):
    seal = read(job / "done.json")
    folder = job / seal["attempt"]
    assert digest(folder / "result.json") == seal["sha256"]
    return folder, read(folder / "result.json"), seal["sha256"]


def age_weights(seed, calibration):
    source, old = age.parent(seed, calibration)
    middle = source / f"snapshots/source_u{age.INITIAL // 2}.pt"
    index = source / "artifacts.jsonl"
    assert digest(index) == old["artifacts_sha256"]
    paths = {r["path"]: r["sha256"] for r in map(json.loads, index.read_text(encoding="utf-8").splitlines())}
    middle_sha = paths[middle.relative_to(source).as_posix()]
    assert digest(middle) == middle_sha
    middle_state = torch.load(middle, weights_only=True, map_location="cpu")
    assert middle_state["update"] == age.INITIAL // 2
    folder = age.OUT / "science"
    if calibration:
        gate = read(age.OUT / "calibration/summary.json")
        folder = age.OUT / "calibration" / gate["attempt"] / ("r0/a" if seed == age.TECH[0] else "r0/b")
    ext_dir, extended, sha = attempt(folder / f"s{seed}")
    assert extended["seed"] == seed and extended["logging"] and extended["bridge_equal"] and extended["resume_bit_equal"]
    assert extended["identity"] == archives()[0]["identity"] and extended["parent_sha256"] == old["final_sha256"]
    extra = age.TECH_EXTRA if calibration else age.EXTRA
    assert extended["extra"] == extra and extended["config"]["total_steps"] == (age.INITIAL + extra) * age.BATCH
    if not calibration:
        reported, = [r for r in archives()[0]["sources"] if r["seed"] == seed]
        assert reported == extended
    final = ext_dir / "final.pt"
    assert digest(final) == extended["final_sha256"]
    new = torch.load(final, weights_only=True, map_location="cpu")
    return dict(weights=dict(middle=dict(model=middle_state["model"], theta0=new["theta0"]), extended=new),
                sha256s=dict(middle=middle_sha, extended=extended["final_sha256"]),
                extension_sha256=sha, source_sha256=old["final_sha256"])


def input_data(seed, repeat, calibration):
    root = baseline.OUT / "science"
    if calibration:
        gate = read(baseline.OUT / "calibration/summary.json")
        root = baseline.OUT / "calibration" / gate["attempt"] / f"r{repeat}/first"
    folder, row, prior_sha = attempt(root / f"s{seed}/r{repeat}")
    assert (row["seed"], row["repeat"], row["calibration"]) == (seed, repeat, calibration)
    assert row["identity"] == archives()[1]["identity"]
    if not calibration:
        expected, = [r for r in archives()[1]["rows"] if (r["seed"], r["repeat"]) == (seed, repeat)]
        assert row == expected
    path = folder / "inputs.pt"
    assert digest(path) == row["inputs_sha256"]
    data = torch.load(path, weights_only=True, map_location="cpu")
    native = [*data["train"], data["evaluation"]]
    left_cfg, left_ev = row["goals"]["left"]["configs"]
    left = [baseline.targets.relabel(b, left_ev if i == len(native) - 1 else left_cfg)[0] for i, b in enumerate(native)]
    for goal, lst in (("native", native), ("left", left)):
        assert [fingerprint(b) for b in lst] == row["goals"][goal]["batch_hashes"]
    return row, prior_sha, dict(native=native, left=left), data["theta0"]


class AgeLogger:
    def __init__(self, logger, age_label):
        self.logger = logger
        self.age_label = age_label

    def log(self, _arm, update, agent):
        self.logger.log(self.age_label, update, agent)


def verify_goal(folder, trials):
    index = folder / "artifacts.jsonl"
    sha = digest(index)
    assert all(t["index_sha256"] == sha for t in trials.values())
    paths = {r["path"]: r["sha256"] for r in map(json.loads, index.read_text(encoding="utf-8").splitlines())}
    telemetry = "telemetry/actor_probe.jsonl"
    assert {runner.SNAPSHOTS, telemetry} <= paths.keys()
    assert all(digest(folder / name) == expected for name, expected in paths.items())
    trace = [json.loads(l) for l in (folder / telemetry).read_text(encoding="utf-8").splitlines()]
    assert len(trace) == len(AGES) * len(runner.POINTS)
    assert all(set(r["layers"]) == {"conv", "fc", "actor", "critic"} for r in trace)
    payload = memoryview((folder / runner.SNAPSHOTS).read_bytes())
    result = {}
    for label in AGES:
        size = int.from_bytes(payload[:8], "little")
        assert 0 < size <= len(payload) - 8
        snap = torch.load(io.BytesIO(payload[8:8 + size]), weights_only=True, map_location="cpu")
        payload = payload[8 + size:]
        assert set(snap) == {f"{label}_u{u}" for u in runner.POINTS}
        final = snap[f"{label}_u{runner.POINTS[-1]}"]
        assert fingerprint({k: final[k] for k in ("model", "optimizer")}) == trials[label]["cell"]["state"]
        kept = [r for r in trace if r["run_id"] == label]
        assert tuple(r["update"] for r in kept) == runner.POINTS
        assert all(all("adam_step" in r["layers"][k] for k in ("conv", "fc", "actor")) for r in kept[1:])
        result[label] = snap
    assert not payload
    return result


def verify(folder, expected):
    row = read(folder / "result.json")
    assert row["identity"] == contract() and all(row[k] == v for k, v in expected.items())
    if row["logging"]:
        for goal, trials in row["goals"].items():
            verify_goal(folder / goal, trials)
    return row


def experiment(job, seed, repeat, states, logging, calibration):
    expected = dict(seed=seed, repeat=repeat, logging=logging, calibration=calibration,
                    source_sha256=states["source_sha256"], age_sha256=states["sha256s"],
                    extension_sha256=states["extension_sha256"])
    if (job / "done.json").exists():
        folder, _, _ = attempt(job)
        return verify(folder, expected)
    folder = job / f"attempt_{len(list(job.glob('attempt_*'))):03d}"
    folder.mkdir(parents=True)
    prior, prior_sha, batches, theta0 = input_data(seed, repeat, calibration)
    assert prior["source_sha256"] == states["source_sha256"]
    rng = torch.get_rng_state().clone()
    rows = {}
    for goal, stream in batches.items():
        cfg = prior["goals"][goal]["configs"][0]
        cells = prior["goals"][goal]["cells"]
        trial = folder / goal
        trial.mkdir()
        logger = runner.PackedLogger(trial, cfg) if logging else None
        measured = {}
        for label in AGES:
            weights = states["weights"][label]
            assert fingerprint(weights["theta0"]) == fingerprint(theta0)
            logs = AgeLogger(logger, label) if logger is not None else None
            cell = runner.cell("aged_full", cfg, trial, weights, stream[:-1], stream[-1], prior["order"], logs)
            assert cell["scores"]["0"] == cells["aged_full"]["scores"]["0"]
            assert cell["generator"] == cells["aged_full"]["generator"]
            measured[label] = cell
        if logger is not None:
            logger.close()
        index_sha = digest(trial / "artifacts.jsonl") if logging else None
        rows[goal] = {label: dict(cell=cell, index_sha256=index_sha) for label, cell in measured.items()}
    left_eval = prior["goals"]["left"]["configs"][1]
    start = baseline.compare_start(folder, seed, repeat, states["weights"]["extended"], left_eval)
    assert start["evaluations"]["actor"] == prior["start"]["evaluations"]["actor"]
    assert torch.equal(rng, torch.get_rng_state())
    path = folder / "result.json"
    atomic_json(path, dict(**expected, inputs_sha256=prior["inputs_sha256"], prior_sha256=prior_sha,
                           goals=rows, start=start, identity=contract()))
    result = verify(folder, expected)
    atomic_json(job / "done.json", dict(attempt=folder.name, sha256=digest(path)))
    if not calibration:
        print("AGE", seed, repeat, flush=True)
    return result


def worker(i, root, tasks, flags, tech):
    if sys.platform == "win32":
        cores = runner.CORES[i]
        os.environ["THESIS_ACTOR_PROBE_CPUS"] = ",".join(map(str, cores))
        runner.base.pin_thread(cores[0])
    weights = {seed: age_weights(seed, tech) for seed in {s for s, _ in tasks}}
    started = perf_counter()
    rows = [experiment(root / f"s{s}/r{r}", s, r, weights[s], flags[i], tech) for s, r in tasks]
    return rows, perf_counter() - started


def launch(pool, root, tasks, flags, tech):
    jobs = [pool.submit(worker, i, root, tasks[i::2], flags, tech) for i in range(2)]
    return [j.result() for j in jobs]


def calibrate(pool):
    root = OUT / "calibration"
    attempt_root = root / f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    launch(pool, attempt_root / "warm", [(seed, 0) for seed in age.TECH], (True, False), True)
    samples = []
    for rep in REPEATS:
        tasks = [(seed, rep) for seed in age.TECH]
        flags = (not rep, bool(rep))
        first = launch(pool, attempt_root / f"r{rep}/first", tasks, flags, True)
        second = launch(pool, attempt_root / f"r{rep}/second", tasks, flags[::-1], True)
        for i, (([a], at), ([b], bt)) in enumerate(zip(first, second, strict=True)):
            same_cells = all(a["goals"][g][k]["cell"] == b["goals"][g][k]["cell"] for g in GOALS for k in AGES)
            keys = ("seed", "repeat", "source_sha256", "prior_sha256", "inputs_sha256", "age_sha256", "start")
            equal = same_cells and all(a[k] == b[k] for k in keys)
            on, off = (at, bt) if flags[i] else (bt, at)
            samples.append(dict(seed=a["seed"], repeat=rep, on=on, off=off, bit_equal=equal))
        atomic_json(attempt_root / "timing.json", samples)
        print("CAL", rep, [round(100*(x["on"]/x["off"]-1), 2) for x in samples[-2:]], flush=True)
    costs = [s["on"]/s["off"] - 1 for s in samples]
    passed = all(s["bit_equal"] for s in samples) and max(mean(costs), median(costs)) <= .05
    atomic_json(root / "summary.json", dict(identity=contract(), samples=samples, mean=mean(costs),
                                          median=median(costs), passed=passed, attempt=attempt_root.name))
    print("GATE", passed, flush=True)
    return passed


def gain(cell):
    return cell["scores"]["0"]["loss"] - cell["scores"]["32"]["loss"]


def summarize(rows):
    index = {(r["seed"], r["repeat"]): r for r in rows}
    archived = {(r["seed"], r["repeat"]): r for r in archives()[1]["rows"]}
    assert index.keys() == archived.keys() and len(rows) == len(index)
    effects, values = {}, {}
    for goal in GOALS:
        effects[goal] = {}
        for key, row in index.items():
            prior = archived[key]["goals"][goal]["cells"]
            prior_gains = dict(source=gain(prior["aged_full"]), fresh=gain(prior["fresh_full"]))
            new_gains = {label: gain(row["goals"][goal][label]["cell"]) for label in AGES}
            gains = prior_gains | new_gains
            for label in ("middle", "source", "extended"):
                values[goal, label, key] = gains["fresh"] - gains[label]
        for label in ("middle", "source", "extended"):
            effects[goal][label] = baseline.interval([[values[goal, label, (s, r)] for r in REPEATS]
                                                     for s in age.sources.SEEDS])
        effects[goal]["extended_minus_source"] = baseline.interval([
            [values[goal, "extended", (s, r)] - values[goal, "source", (s, r)] for r in REPEATS]
            for s in age.sources.SEEDS])
    primary = effects["left"]["extended"]
    lo, hi = primary["ci95"]
    verdict = "uncertain"
    if lo > baseline.MARGIN and primary["positive"] >= 5 and primary["mean"] > primary["rms_repeat_sd"]:
        verdict = "deficit"
    elif hi < baseline.MARGIN:
        verdict = "material_deficit_not_shown"
    choices = []
    for seed, estimate in zip(age.sources.SEEDS, primary["per_history"], strict=True):
        rates = {arm: mean(index[seed, r]["start"]["evaluations"][arm]["rate"] for r in REPEATS)
                 for arm in ("keep", "actor")}
        base = "reset_actor" if rates["keep"] < rates["actor"] else "continue"
        decision = "reset_body_and_actor" if base == "reset_actor" and estimate > baseline.MARGIN else base
        choices.append(dict(seed=seed, rates=rates, deficit=estimate, baseline=base, diagnosis=decision))
    differences = [v["seed"] for v in choices if v["baseline"] != v["diagnosis"]]
    return dict(effects=effects, verdict=verdict, disagreements=differences, choices=choices,
                n_disagree=len(differences), live_comparison_supported=len(differences) >= baseline.MIN_DISAGREEMENTS)


def science(pool):
    path = OUT / "calibration/summary.json"
    gate = read(path)
    costs = [s["on"]/s["off"] - 1 for s in gate["samples"]]
    assert gate["passed"] and gate["identity"] == contract() and len(costs) == 4
    assert all(s["bit_equal"] for s in gate["samples"]) and max(mean(costs), median(costs)) <= .05
    root = OUT / "science"
    tasks = [(s, r) for r in REPEATS for s in age.sources.SEEDS]
    rows = sorted([row for group, _ in launch(pool, root, tasks, (True, True), False) for row in group],
                  key=lambda r: (r["seed"], r["repeat"]))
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
