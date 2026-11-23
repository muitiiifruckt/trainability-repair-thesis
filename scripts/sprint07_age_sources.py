"""Continue the source histories without changing PPO or the task."""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean, median
from time import perf_counter

import torch

from causal_trainability import hybrids
from causal_trainability.ppo_minatar import PPO
from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import Telemetry, config_hash, record_artifact
from scripts import sprint07_independent_reward as baseline


sources, runner, read = baseline.sources, baseline.runner, baseline.read
transfer = sources.transfer
OUT = transfer.ROOT / "runs/causal-trainability/sprint07_age_sources_v1"
PROTOCOL = transfer.ROOT / "notes/sprint07_age_reward.md"
TECH = (100, 101)
BATCH = 1024
INITIAL = transfer.SOURCE_STEPS // BATCH
EXTRA, TECH_EXTRA = INITIAL, 64


@lru_cache(maxsize=1)
def contract():
    baseline.source_manifest()
    paths = dict(script=__file__, protocol=PROTOCOL, sources=sources.__file__, baseline=baseline.__file__,
                 runner=runner.__file__, source_summary=sources.OUT / "summary.json",
                 baseline_summary=baseline.OUT / "summary.json")
    return dict(files={name: digest(path) for name, path in paths.items()}, revision=transfer.code_revision(),
                seeds=list(sources.SEEDS), initial=INITIAL, extra=EXTRA, technical=list(TECH), technical_extra=TECH_EXTRA)


def parent(seed, technical):
    if technical:
        return transfer.sealed(seed, "source", 0)
    return sources.sealed(seed, baseline.source_manifest()["identity"])


def checkpoints(first, last):
    return (first + 1, (first + last) // 2, last)


def verify(folder, expected):
    row = read(folder / "result.json")
    assert all(row[k] == v for k, v in expected.items()) and row["identity"] == contract()
    assert row["bridge_equal"] and row["resume_bit_equal"]
    assert digest(folder / "final.pt") == row["final_sha256"] and config_hash(row["config"]) == row["config_sha256"]
    index = folder / "artifacts.jsonl"
    assert digest(index) == row["artifacts_sha256"]
    files = {r["path"]: r["sha256"] for r in map(json.loads, index.read_text(encoding="utf-8").splitlines())}
    assert all(digest(folder / f) == sha for f, sha in files.items())
    assert {"theta0.pt", "final.pt"} <= files.keys()
    checkpoint_index = folder / "checkpoints.jsonl"
    assert digest(checkpoint_index) == row["checkpoint_index_sha256"]
    entries = list(map(json.loads, checkpoint_index.read_text(encoding="utf-8").splitlines()))
    end = INITIAL + row["extra"]
    assert [r["iteration"] for r in entries] == list(checkpoints(INITIAL, end))
    assert all(r["global_step"] == r["iteration"] * BATCH and digest(folder / r["path"]) == r["sha256"] for r in entries)
    assert len(row["curve"]) == row["extra"]
    assert [r["env_steps"] for r in row["curve"]] == list(range((INITIAL + 1) * BATCH, (end + 1) * BATCH, BATCH))
    if row["logging"]:
        snaps = (INITIAL, (INITIAL + end) // 2, end)
        assert {f"snapshots/extended_u{u}.pt" for u in snaps} <= files.keys()
        every = row["config"]["telemetry_every"]
        periodic = range(((INITIAL + every - 1) // every) * every, end, every)
        for label, updates in (("bridge", [INITIAL]), ("extended", [*periodic, end])):
            path = f"telemetry/{label}.jsonl"
            assert path in files
            rows = list(map(json.loads, (folder / path).read_text(encoding="utf-8").splitlines()))
            assert [r["update"] for r in rows] == updates
            assert all(set(r["layers"]) == {"conv", "fc", "critic", "actor"} for r in rows)
            assert all("adam_step" in layer for r in rows for layer in r["layers"].values())
    return row


def new_agent(cfg, folder):
    with torch.random.fork_rng(devices=[]):
        return PPO(cfg, folder)


def run(folder, seed, prior, extra, logging):
    directory, old = prior
    folder.mkdir(parents=True, exist_ok=False)
    origin = hybrids.checkpoint_row(directory, "age1.00")
    assert origin["iteration"] == INITIAL and origin["global_step"] == INITIAL * BATCH
    cp = hybrids.load(directory, "age1.00")
    assert cp["config"] == old["config"]
    end = INITIAL + extra
    points = checkpoints(INITIAL, end)
    cfg = dict(old["config"], total_steps=end * BATCH, run_name="extended", run_kind="s07_age_sources",
               snapshot_fractions=[u / end for u in (INITIAL, points[1], end)],
               checkpoint_fractions=[u / end for u in points])
    tags = [f"age{u/end:.2f}" for u in points]
    assert len(set(tags)) == len(points)
    final = torch.load(directory / "final.pt", weights_only=True, map_location="cpu")
    bridge = new_agent(cfg, folder / "bridge_check")
    replayed = transfer.replay_last(bridge, cp)
    assert fingerprint(replayed) == fingerprint({k: final[k] for k in replayed})
    assert fingerprint(cp["theta0"]) == fingerprint(final["theta0"])
    bridge_hash = fingerprint(replayed)
    agent = new_agent(cfg, folder)
    agent.restore(hybrids.load(directory, "age1.00"))
    assert agent.batch_size == BATCH and agent.iterations == end
    assert torch.equal(agent.obs, torch.tensor(agent.envs.observations()))
    torch.save(dict(theta0=agent.theta0), folder / "theta0.pt")
    record_artifact(folder, folder / "theta0.pt", "theta0")
    rng = torch.get_rng_state().clone()
    started = perf_counter()
    telemetry = Telemetry(folder, "bridge", bridge.model.layers(), bridge.optimizer, every=cfg["telemetry_every"],
                          meta=dict(kind="s07_age_bridge", config_hash=config_hash(cfg)), enabled=logging)
    telemetry.step(INITIAL, force=True)
    telemetry.close()
    agent.train(telemetry_enabled=logging, resume=True)
    seconds = perf_counter() - started
    assert torch.equal(torch.get_rng_state(), rng) and agent.global_step == end * BATCH
    assert agent.curve[0]["iteration"] == INITIAL and agent.curve[0]["returns"] == []
    state = transfer.state(agent)
    torch.save(dict(**state, theta0=agent.theta0), folder / "final.pt")
    record_artifact(folder, folder / "final.pt", "final_state")
    if logging:
        record_artifact(folder, folder / "runs_index.jsonl", "runs_index")
        start_snap = torch.load(folder / f"snapshots/extended_u{INITIAL}.pt", weights_only=True)
        assert all(fingerprint(start_snap[k]) == fingerprint(final[k]) for k in ("model", "optimizer"))
    first = hybrids.load(folder, tags[0])
    assert all(fingerprint(first[k]) == fingerprint(final[k]) for k in ("model", "optimizer"))
    expected_first = bridge.rollout()
    assert first["iteration"] == INITIAL + 1 and fingerprint(first["rollout"]) == fingerprint(expected_first)
    assert torch.equal(first["generator"], bridge.generator.get_state())
    last = hybrids.load(folder, tags[-1])
    resumed = new_agent(cfg, folder / "resume_check")
    assert fingerprint(transfer.replay_last(resumed, last)) == fingerprint(state)
    row = dict(identity=contract(), seed=seed, extra=extra, logging=logging, seconds=seconds, config=cfg,
               config_sha256=config_hash(cfg), seeds=old["seeds"], bridge_sha256=origin["sha256"],
               bridge_equal=True, bridge_fingerprint=bridge_hash, parent_sha256=old["final_sha256"],
               final_sha256=digest(folder / "final.pt"), first_rollout=fingerprint(first["rollout"]),
               last_rollout=fingerprint(last["rollout"]), learner=fingerprint(state),
               curve=agent.curve[1:], resume_bit_equal=True, artifacts_sha256=digest(folder / "artifacts.jsonl"),
               checkpoint_index_sha256=digest(folder / "checkpoints.jsonl"))
    atomic_json(folder / "result.json", row)


def job(root, seed, extra, logging, technical):
    folder = root / f"s{seed}"
    expected = dict(seed=seed, extra=extra, logging=logging)
    path = folder / "done.json"
    if path.exists():
        seal = read(path)
        attempt = folder / seal["attempt"]
        assert digest(attempt / "result.json") == seal["sha256"]
        return verify(attempt, expected)
    attempt = folder / f"attempt_{len(list(folder.glob('attempt_*'))):03d}"
    run(attempt, seed, parent(seed, technical), extra, logging)
    result = verify(attempt, expected)
    atomic_json(path, dict(attempt=attempt.name, sha256=digest(attempt / "result.json")))
    if not technical:
        print("EXTENDED", seed, round(result["seconds"], 2), flush=True)
    return result


def slot(i, root, seeds, extra, logging, technical):
    if sys.platform == "win32":
        runner.base.pin_thread(runner.CORES[i][0])
    return [job(root, seed, extra, logging, technical) for seed in seeds]


def launch(pool, root, seeds, extra, flags, technical):
    tasks = [pool.submit(slot, i, root, seeds[i::2], extra, flag, technical) for i, flag in enumerate(flags)]
    return [r for task in tasks for r in task.result()]


def calibrate(pool):
    root = OUT / "calibration"
    attempt = root / f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    launch(pool, attempt / "warm", TECH, 16, (True, False), True)
    samples = []
    for repeat in (0, 1):
        flags = (not repeat, bool(repeat))
        a = launch(pool, attempt / f"r{repeat}/a", TECH, TECH_EXTRA, flags, True)
        b = launch(pool, attempt / f"r{repeat}/b", TECH, TECH_EXTRA, flags[::-1], True)
        keys = ("seed", "config", "first_rollout", "last_rollout", "learner", "curve", "bridge_fingerprint")
        for x, y in zip(a, b, strict=True):
            on, off = (x, y) if x["logging"] else (y, x)
            samples.append(dict(seed=on["seed"], repeat=repeat, on=on["seconds"], off=off["seconds"],
                                bit_equal=all(x[k] == y[k] for k in keys)))
        atomic_json(attempt / "timing.json", samples)
        print("CAL", repeat, [round(100*(s["on"] / s["off"] - 1), 2) for s in samples[-2:]], flush=True)
    costs = [s["on"] / s["off"] - 1 for s in samples]
    passed = all(s["bit_equal"] for s in samples) and max(mean(costs), median(costs)) <= .05
    atomic_json(root / "summary.json", dict(identity=contract(), samples=samples, attempt=attempt.name,
                                         mean=mean(costs), median=median(costs), passed=passed))
    print("GATE", passed, flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "continue"))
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
            return
        gate = OUT / "calibration/summary.json"
        record = read(gate)
        costs = [s["on"] / s["off"] - 1 for s in record["samples"]]
        assert record["identity"] == contract() and record["passed"] and len(costs) == 4
        assert all(s["bit_equal"] for s in record["samples"]) and max(mean(costs), median(costs)) <= .05
        rows = launch(pool, OUT / "science", sources.SEEDS, EXTRA, (True, True), False)
    assert sorted(r["seed"] for r in rows) == list(sources.SEEDS)
    atomic_json(OUT / "summary.json", dict(identity=contract(), gate_sha256=digest(gate), sources=rows))


if __name__ == "__main__":
    main()
