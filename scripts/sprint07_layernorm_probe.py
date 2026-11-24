"""Compare CNN and CNN+LayerNorm bodies on the same archived transitions."""
import argparse
import hashlib
import io
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from time import perf_counter, sleep

import torch

from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import code_revision, config_hash, record_artifact
from scripts import sprint07_goal_schedule_probe as original
from scripts import sprint07_layernorm_schedule as schedule


sources, runner, read = schedule.sources, schedule.runner, schedule.read
OUT = schedule.transfer.ROOT / "runs/causal-trainability/sprint07_layernorm_probe_v3"
SEEDS, TECH, REPEATS = sources.SEEDS, sources.TECH, original.REPEATS


@lru_cache(maxsize=1)
def archives():
    path = original.OUT / "summary.json"
    export = schedule.transfer.ROOT / "research/results/sprint07-goal-schedule/manifest.json"
    assert digest(path) == read(export)["raw_probe_sha256"]
    cnn = read(path)
    ln = read(schedule.OUT / "summary.json")
    gate_file = schedule.OUT / "calibration/summary.json"
    gate = read(gate_file)
    assert ln["matched_first_blocks"] == len(SEEDS) and cnn["identity"]["seeds"] == list(SEEDS)
    assert gate["passed"] and digest(gate_file) == ln["gate_sha256"] and gate["identity"] == ln["identity"]
    assert ln["identity"]["files"] == schedule.contract()["files"]
    return cnn, ln, gate


@lru_cache(maxsize=1)
def contract():
    archives()
    files = dict(script=__file__, protocol=sources.PROTOCOL, schedule=schedule.__file__,
                 prior_probe=original.__file__, cnn_summary=original.OUT / "summary.json",
                 ln_summary=schedule.OUT / "summary.json")
    return dict(files={k: digest(v) for k, v in files.items()}, revision=code_revision(),
                arch=sources.ARCH, goals=list(original.GOALS), seeds=list(SEEDS), repeats=list(REPEATS),
                margin=original.MARGIN)


def load_weights(seed, technical):
    _, ln, gate = archives()
    root = schedule.OUT / "science"
    models, provenance = {}, {}
    for arm in schedule.ARMS:
        if technical:
            side = "first" if seed == TECH[0] else "second"
            root = schedule.OUT / "calibration" / gate["attempt"] / arm / "r0" / side
        job = root / f"s{seed}" / arm
        folder, row = schedule.original.sealed(job, dict(seed=seed, arm=arm, logging=True), ln["identity"])
        if not technical:
            expected, = [r for r in ln["rows"] if (r["seed"], r["arm"]) == (seed, arm)]
            assert row == expected
        assert row["config"]["arch"] == sources.ARCH
        models[arm] = torch.load(folder / "final.pt", weights_only=True, map_location="cpu")
        provenance[arm] = dict(final=row["final_sha256"], result=digest(folder / "result.json"), source=row["source_sha256"])
    first, second = (models[arm]["theta0"] for arm in schedule.ARMS)
    assert fingerprint(first) == fingerprint(second) and "fc_norm.weight" in first
    assert len({data["source"] for data in provenance.values()}) == 1
    return models, first, provenance


def common_data(seed, repeat, technical):
    data_seed = schedule.original.TECH[TECH.index(seed)] if technical else seed
    arch, _, batches, support, prior_sha = original.archived(data_seed, repeat, technical)
    assert all(r["rewards"] >= (8 if i == runner.BLOCKS else 1) and r["variance"] > 1e-8 for i, r in enumerate(support))
    return arch, batches, support, prior_sha


def verify(folder, expected):
    row = read(folder / "result.json")
    assert row["identity"] == contract() and all(row[k] == v for k, v in expected.items())
    for trial in row["goals"].values():
        assert trial["config"]["arch"] == sources.ARCH
        assert trial["config_sha256"] == config_hash(trial["config"])
    assert digest(folder / "targets.pt") == row["targets_sha256"]
    assert digest(folder / "artifacts.jsonl") == row["artifacts_sha256"]
    if row["logging"]:
        snapshots(folder, row)
    return row


def snapshots(folder, row):
    index = (folder / "artifacts.jsonl").read_text(encoding="utf-8").splitlines()
    files = {entry["path"]: entry["sha256"] for entry in map(json.loads, index)}
    trace_path = "telemetry/actor_probe.jsonl"
    bundle_path = runner.SNAPSHOTS
    assert {trace_path, bundle_path, "runs_index.jsonl", "targets.pt"} <= files.keys()
    assert all(digest(folder / name) == sha for name, sha in files.items() if name != bundle_path)
    trace = list(map(json.loads, (folder / trace_path).read_text(encoding="utf-8").splitlines()))
    names = [f"{goal}_{arm}" for goal in original.GOALS for arm in original.CELLS]
    data = (folder / bundle_path).read_bytes()
    assert hashlib.sha256(data).hexdigest() == files[bundle_path]
    frames = memoryview(data)
    packed = {}
    for label in names:
        size = int.from_bytes(frames[:8], "little")
        assert 0 < size <= len(frames) - 8
        part = torch.load(io.BytesIO(frames[8:8 + size]), weights_only=True, map_location="cpu")
        assert set(part) == {f"{label}_u{u}" for u in original.PROBE_POINTS}
        packed.update(part)
        frames = frames[8 + size:]
    assert not frames
    assert set(packed) == {f"{name}_u{u}" for name in names for u in original.PROBE_POINTS}
    assert len(trace) == len(packed)
    for goal in original.GOALS:
        for arm in original.CELLS:
            label = f"{goal}_{arm}"
            entries = [r for r in trace if r["run_id"] == label]
            assert tuple(r["update"] for r in entries) == original.PROBE_POINTS
            assert all(set(r["layers"]) == {"conv", "fc", "actor", "critic"} for r in entries)
            assert all("adam_step" in r["layers"][k] for r in entries[1:] for k in ("conv", "fc", "actor"))
            final = packed[f"{label}_u32"]
            state = {k: final[k] for k in ("model", "optimizer")}
            assert fingerprint(state) == row["goals"][goal]["cells"][arm]["state"]
    return packed


def experiment(job, seed, repeat, weights, logging, technical):
    started = perf_counter()
    states, theta0, provenance = weights
    arch, streams, support, prior_sha = common_data(seed, repeat, technical)
    expected = dict(seed=seed, repeat=repeat, logging=logging, technical=technical,
                    inputs_sha256=arch["inputs_sha256"], prior_sha256=prior_sha, provenance=provenance,
                    support=support, order=arch["order"])
    seal_path = job / "done.json"
    if seal_path.exists():
        seal = read(seal_path)
        folder = job / seal["attempt"]
        assert digest(folder / "result.json") == seal["sha256"]
        return verify(folder, expected)
    folder = job / f"attempt_{len(list(job.glob('attempt_*'))):03d}"
    folder.mkdir(parents=True)
    rng = torch.get_rng_state().clone()
    cfgs = {goal: dict(arch["goals"]["left"]["configs"][0], reward_goal=goal, arch=sources.ARCH)
            for goal in original.GOALS}
    logger = original.ProbeLogger(folder, cfgs["left"]) if logging else None
    if logger is not None:
        logger.cfg_hash = config_hash(cfgs)
    goals = {}
    for goal, stream in streams.items():
        cfg = cfgs[goal]
        cells = {}
        for arm in original.CELLS:
            weights_now = theta0 if arm == "fresh" else states[arm]["model"]
            logs = original.age_probe.AgeLogger(logger, f"{goal}_{arm}") if logger is not None else None
            cells[arm] = runner.cell("aged_full", cfg, folder, dict(model=weights_now),
                                     stream[:-1], stream[-1], expected["order"], logs)
        assert len({v["scores"]["0"]["loss"] for v in cells.values()}) == len({v["generator"] for v in cells.values()}) == 1
        goals[goal] = dict(cells=cells, config=cfg, config_sha256=config_hash(cfg),
                           batch_hashes=[fingerprint(b) for b in stream])
    if logger is not None:
        logger.close()
        for file in ("runs_index.jsonl", "revision.json"):
            record_artifact(folder, folder / file, "telemetry_index")
    targets = {goal: [{k: b[k] for k in ("raw_rewards", "advantages")} for b in stream]
               for goal, stream in streams.items()}
    torch.save(targets, folder / "targets.pt")
    record_artifact(folder, folder / "targets.pt", "targets_on_archived_transitions")
    ev_cfg = dict(arch["goals"]["left"]["configs"][1], arch=sources.ARCH)
    start = original.starts(folder, ev_cfg, seed, repeat, states, theta0)
    assert torch.equal(rng, torch.get_rng_state())
    seconds = perf_counter() - started
    path = folder / "result.json"
    atomic_json(path, dict(**expected, identity=contract(), goals=goals, start=start,
                           targets_sha256=digest(folder / "targets.pt"),
                           artifacts_sha256=digest(folder / "artifacts.jsonl"), seconds=seconds))
    row = verify(folder, expected)
    atomic_json(seal_path, dict(attempt=folder.name, sha256=digest(path)))
    if not technical:
        print("LAYERNORM PROBE", seed, repeat, flush=True)
    return row


def work(i, root, tasks, logging, technical):
    if sys.platform == "win32":
        cores = runner.CORES[i]
        os.environ["THESIS_ACTOR_PROBE_CPUS"] = ",".join(map(str, cores))
        runner.base.pin_thread(cores[0])
    states = {s: load_weights(s, technical) for s in {seed for seed, _ in tasks}}
    if technical:
        atomic_json(root / f"ready{i}.json", dict(slot=i))
        deadline = perf_counter() + 60
        while not (root / f"ready{1-i}.json").exists():
            if perf_counter() > deadline:
                raise TimeoutError("The other calibration worker did not reach the start barrier")
            sleep(.01)
    rows = []
    for seed, repeat in tasks:
        rows.append(experiment(root / f"s{seed}/r{repeat}", seed, repeat, states[seed], logging, technical))
    return rows


def launch(pool, root, tasks, flags, technical):
    futures = [pool.submit(work, i, root, tasks[i::2], flag, technical) for i, flag in enumerate(flags)]
    return [r for job in futures for r in job.result()]


def calibrate(pool):
    root = OUT / "calibration"
    attempt = root / f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    launch(pool, attempt / "warm", [(s, 0) for s in TECH], (True, False), True)
    samples = []
    for repeat in REPEATS:
        tasks = [(s, repeat) for s in TECH]
        flags = (not repeat, bool(repeat))
        a = launch(pool, attempt / f"r{repeat}/first", tasks, flags, True)
        b = launch(pool, attempt / f"r{repeat}/second", tasks, flags[::-1], True)
        keys = ("seed", "order", "prior_sha256", "inputs_sha256", "start", "support", "provenance")
        for x, y in zip(a, b, strict=True):
            on, off = (x, y) if x["logging"] else (y, x)
            equal = all(x[k] == y[k] for k in keys)
            equal &= all(x["goals"][g]["cells"] == y["goals"][g]["cells"] for g in original.GOALS)
            samples.append(dict(seed=x["seed"], repeat=repeat, on=on["seconds"], off=off["seconds"], bit_equal=equal))
        atomic_json(attempt / "timing.json", samples)
        print("CAL", repeat, [round(100*(x["on"]/x["off"]-1), 2) for x in samples[-2:]], flush=True)
    passed = schedule.original.passes(samples)
    atomic_json(root / "summary.json", dict(identity=contract(), samples=samples, attempt=attempt.name, passed=passed))
    print("GATE", passed, flush=True)
    return passed


def comparison(rows):
    result = original.summarize(rows)
    cnn = {(r["seed"], r["repeat"]): r for r in archives()[0]["rows"]}
    ln = {(r["seed"], r["repeat"]): r for r in rows}
    assert len(rows) == len(ln) and ln.keys() == cnn.keys()
    for key, row in ln.items():
        prior = cnn[key]
        assert all(row[k] == prior[k] for k in ("inputs_sha256", "prior_sha256", "support"))
        assert row["start"]["seeds"] == prior["start"]["seeds"]
        assert row["start"]["evaluations"]["uniform"] == prior["start"]["evaluations"]["uniform"]
        for goal in original.GOALS:
            a, b = row["goals"][goal], prior["goals"][goal]
            assert a["batch_hashes"] == b["batch_hashes"] and a["config"] == dict(b["config"], arch=sources.ARCH)
            assert all(a["cells"][arm]["scores"]["0"] == b["cells"][arm]["scores"]["0"] for arm in original.CELLS)
            assert all(a["cells"][arm]["generator"] == b["cells"][arm]["generator"] for arm in original.CELLS)
    contrasts = (("blocked", "alternating"), ("fresh", "blocked"), ("fresh", "alternating"))
    interaction = {}
    for goal in original.GOALS:
        interaction[goal] = {}
        for a, b in contrasts:
            def delta(key):
                gains = [original.gain(model[key], goal, a) - original.gain(model[key], goal, b) for model in (ln, cnn)]
                return gains[0] - gains[1]
            interaction[goal][f"{a}_minus_{b}"] = original.base.interval([[delta((s,r)) for r in REPEATS] for s in SEEDS])
    return dict(**result, interaction=interaction)


def science(pool):
    gate_file = OUT / "calibration/summary.json"
    gate = read(gate_file)
    assert gate["passed"] and gate["identity"] == contract() and schedule.original.passes(gate["samples"])
    tasks = [(s, r) for r in REPEATS for s in SEEDS]
    checks = []
    for seed, repeat in tasks:
        arch, _, support, prior_sha = common_data(seed, repeat, False)
        checks.append(dict(seed=seed, repeat=repeat, inputs_sha256=arch["inputs_sha256"],
                           prior_sha256=prior_sha, order=arch["order"], support=support))
    support_path = OUT / "support.json"
    atomic_json(support_path, dict(identity=contract(), checks=checks, passed=True))
    rows = sorted(launch(pool, OUT / "science", tasks, (True, True), False), key=lambda r: (r["seed"], r["repeat"]))
    result = comparison(rows)
    atomic_json(OUT / "summary.json", dict(identity=contract(), gate_sha256=digest(gate_file),
                                          support_sha256=digest(support_path), rows=rows, **result))
    print("RESULT", result, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("calibrate", "science"))
    args = p.parse_args()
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
