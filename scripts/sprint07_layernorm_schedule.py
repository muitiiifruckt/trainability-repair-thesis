"""Replay the frozen switch schedules on CNN+LayerNorm sources."""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from time import perf_counter

import torch

from causal_trainability import hybrids
from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import code_revision, config_hash, record_artifact
from scripts import sprint07_goal_schedule as original
from scripts import sprint07_layernorm_sources as sources


runner, transfer, read = sources.runner, sources.transfer, sources.read
OUT = transfer.ROOT / "runs/causal-trainability/sprint07_layernorm_schedule_v1"
ARMS, SEEDS, TECH = original.ARMS, sources.SEEDS, sources.TECH


@lru_cache(maxsize=1)
def archives():
    ln = read(sources.OUT / "summary.json")
    gate_path = sources.OUT / "calibration/summary.json"
    gate = read(gate_path)
    assert gate["passed"] and original.passes(gate["samples"])
    assert digest(gate_path) == ln["gate_sha256"] and gate["identity"] == ln["identity"]
    assert ln["identity"]["files"] == sources.contract()["files"]
    cnn_path = original.OUT / "summary.json"
    exports = transfer.ROOT / "research/results/sprint07-goal-schedule"
    assert digest(cnn_path) == read(exports / "manifest.json")["raw_schedules_sha256"]
    cnn = read(cnn_path)
    assert cnn["identity"]["files"] == original.contract()["files"]
    return ln, cnn, gate


@lru_cache(maxsize=1)
def contract():
    ln, _, _ = archives()
    files = dict(script=__file__, protocol=sources.PROTOCOL, original=original.__file__,
                 source_script=sources.__file__, source_summary=sources.OUT / "summary.json",
                 cnn_summary=original.OUT / "summary.json")
    assert [r["seed"] for r in ln["sources"]] == list(SEEDS)
    return dict(files={k: digest(v) for k, v in files.items()}, revision=code_revision(),
                schedules=original.SCHEDULES, seeds=list(SEEDS), block=original.BLOCK, technical=original.TECH_BLOCK)


def source(seed, technical):
    ln, _, gate = archives()
    root = sources.OUT / "science"
    steps = sources.STEPS
    if technical:
        first = "first" if seed == TECH[0] else "second"
        root = sources.OUT / "calibration" / gate["attempt"] / "r0" / first
        steps = sources.CAL_STEPS
    expected = dict(seed=seed, steps=steps, config=sources.source_cfg(seed, steps), logging=True, technical=technical)
    folder, row = sources.verifier.sealed(root / f"s{seed}", expected, ln["identity"])
    if not technical:
        assert row == ln["sources"][SEEDS.index(seed)]
    weights = torch.load(folder / "final.pt", weights_only=True, map_location="cpu")
    assert weights["optimizer"]["state"] and "conv_norm.weight" in weights["model"]
    return weights, row


def run(folder, seed, arm, source_data, block, logging):
    weights, parent = source_data
    cfg = dict(parent["config"], total_steps=block*8, block_steps=block, schedule=original.SCHEDULES[arm],
               sticky_action_prob=.25, telemetry_every=2*block//original.BATCH,
               snapshot_fractions=[i/8 for i in range(9)], checkpoint_fractions=[0., 1.],
               run_name=arm, run_kind="s07_goal_schedule")
    folder.mkdir(parents=True, exist_ok=False)
    agent, seeds = original.initialize(folder, seed, weights, cfg)
    initial = fingerprint(transfer.state(agent))
    rng = torch.get_rng_state().clone()
    torch.save(dict(theta0=agent.theta0), folder / "theta0.pt")
    record_artifact(folder, folder / "theta0.pt", "theta0")
    started = perf_counter()
    original.train_schedule(agent, logging)
    seconds = perf_counter() - started
    assert agent.global_step == cfg["total_steps"] and torch.equal(rng, torch.get_rng_state())
    raw = torch.stack(agent.curves)
    torch.save(raw, folder / "raw.pt")
    record_artifact(folder, folder / "raw.pt", "native_left_and_selected_rewards")
    final = transfer.state(agent)
    torch.save(dict(**final, theta0=agent.theta0), folder / "final.pt")
    record_artifact(folder, folder / "final.pt", "final_state")
    if logging:
        record_artifact(folder, folder / "runs_index.jsonl", "runs_index")
    first, last = (hybrids.load(folder, tag) for tag in ("age0.00", "age1.00"))
    assert all(fingerprint(first[k]) == fingerprint(weights[k]) for k in ("model", "optimizer"))
    assert torch.equal(last["rollout"]["raw_rewards"], raw[-1, :, 2].float())
    restored, _ = original.initialize(folder / "verify", seed, weights, cfg)
    assert fingerprint(transfer.replay_last(restored, last)) == fingerprint(final)
    atomic_json(folder / "result.json", dict(identity=contract(), seed=seed, arm=arm, config=cfg,
        config_sha256=config_hash(cfg), seeds=seeds, seconds=seconds, logging=logging, initial=initial,
        source_sha256=parent["final_sha256"], first_rollout=fingerprint(first["rollout"]),
        last_rollout=fingerprint(last["rollout"]), raw_sha256=fingerprint(raw),
        first_block=fingerprint(raw[:block//original.BATCH]), learner=fingerprint(final),
        final_sha256=digest(folder / "final.pt"), artifacts_sha256=digest(folder / "artifacts.jsonl"),
        checkpoints_sha256=digest(folder / "checkpoints.jsonl"), blocks=original.blocks(raw, cfg), replay_equal=True))


def work(i, root, tasks, logging, block, technical):
    if sys.platform == "win32":
        runner.base.pin_thread(runner.CORES[i][0])
    parents = {s: source(s, technical) for s in {seed for seed, _ in tasks}}
    rows = []
    for seed, arm in tasks:
        job = root / f"s{seed}" / arm
        path = job / "done.json"
        data = parents[seed]
        expected = dict(seed=seed, arm=arm, logging=logging, source_sha256=data[1]["final_sha256"])
        if path.exists():
            _, row = original.sealed(job, expected, contract())
        else:
            folder = job / f"attempt_{len(list(job.glob('attempt_*'))):03d}"
            run(folder, seed, arm, data, block, logging)
            row = original.check(folder, expected, contract())
            atomic_json(path, dict(attempt=folder.name, sha256=digest(folder / "result.json")))
        assert row["config"]["block_steps"] == block and row["config"]["arch"] == sources.ARCH
        rows.append(row)
        if not technical:
            print("LAYERNORM SCHEDULE", seed, arm, round(row["seconds"], 1), flush=True)
    return rows


def launch(pool, root, tasks, flags, block, technical):
    futures = [pool.submit(work, i, root, tasks[i::2], flag, block, technical) for i, flag in enumerate(flags)]
    return [row for job in futures for row in job.result()]


def calibrate(pool):
    root = OUT / "calibration"
    attempt = root / f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    launch(pool, attempt / "warm", list(zip(TECH, ARMS, strict=True)), (True, True), 1024, True)
    records = {}
    for arm in ARMS:
        def measure(path, flags):
            return launch(pool, path, [(s, arm) for s in TECH], flags, original.TECH_BLOCK, True)
        keys = ("seed", "config", "initial", "first_rollout", "last_rollout", "raw_sha256", "learner")
        records[arm] = sources.paired_calibration(attempt / arm, measure, keys)
    passed = all(original.passes(samples) for samples in records.values())
    atomic_json(root / "summary.json", dict(identity=contract(), samples=records, attempt=attempt.name, passed=passed))
    print("GATE", passed, flush=True)
    return passed


def science(pool):
    gate_file = OUT / "calibration/summary.json"
    gate = read(gate_file)
    assert gate["passed"] and gate["identity"] == contract() and all(original.passes(gate["samples"][a]) for a in ARMS)
    tasks = [(s, a) for s in SEEDS for a in (ARMS if s % 2 == 0 else ARMS[::-1])]
    root = OUT / "science"
    rows = launch(pool, root, tasks, (True, True), original.BLOCK, False)
    cnn = {(r["seed"], r["arm"]): r for r in archives()[1]["rows"]}
    index = {(r["seed"], r["arm"]): r for r in rows}
    assert len(rows) == len(index) == 12 and index.keys() == cnn.keys()
    for seed in SEEDS:
        a, b = (index[seed, arm] for arm in ARMS)
        assert all(a[k] == b[k] for k in ("initial", "seeds", "source_sha256", "first_rollout", "first_block"))
        states = []
        for arm in ARMS:
            row = index[seed, arm]
            prior = cnn[seed, arm]
            assert row["seeds"] == prior["seeds"] and row["config"] == dict(prior["config"], arch=sources.ARCH)
            folder, _ = original.sealed(root / f"s{seed}" / arm, dict(seed=seed, arm=arm, logging=True), contract())
            states.append(fingerprint(original.boundary_states(folder)[f"{arm}_u{original.BLOCK//original.BATCH}"]))
        assert states[0] == states[1]
    atomic_json(OUT / "summary.json", dict(identity=contract(), rows=rows, gate_sha256=digest(gate_file), matched_first_blocks=6))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("calibrate", "science"))
    args = p.parse_args()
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
