"""Train independent Space Invaders PPO histories with the existing source recipe."""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean, median
from time import perf_counter

import torch

from causal_trainability import hybrids
from causal_trainability.ppo_minatar import CONFIG, PPO, evaluate, resolve, seed_of
from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import Telemetry, code_revision, config_hash, record_artifact
from scripts import sprint07_actor_stream as runner
from scripts import sprint07_transfer as transfer


OUT = transfer.ROOT / "runs/causal-trainability/sprint07_invaders_sources_v1"
PROTOCOL = transfer.ROOT / "notes/sprint07_invaders_dodge.md"
GAME = "space_invaders"
SEEDS = tuple(range(400, 406))
TECH = (408, 409)
STEPS, TECH_STEPS = transfer.SOURCE_STEPS, 131072
read = transfer.read


@lru_cache(maxsize=1)
def contract():
    deps = dict(script=__file__, protocol=PROTOCOL, runner=runner.__file__, transfer=transfer.__file__)
    return dict(files={k: digest(v) for k, v in deps.items()}, revision=code_revision(), seeds=list(SEEDS),
                technical=list(TECH), config=resolve(dict(CONFIG, game=GAME)), steps=STEPS, tech_steps=TECH_STEPS)


def verify(folder, expected, identity):
    row = read(folder / "result.json")
    assert all(row[k] == v for k, v in expected.items()) and row["identity"] == identity and row["resume_bit_equal"]
    assert config_hash(row["config"]) == row["config_sha256"]
    assert digest(folder / "final.pt") == row["final_sha256"]
    index = folder / "artifacts.jsonl"
    assert digest(index) == row["artifacts_sha256"]
    files = {r["path"]: r["sha256"] for r in map(json.loads, index.read_text(encoding="utf-8").splitlines())}
    assert all(digest(folder / f) == sha for f, sha in files.items())
    assert "theta0.pt" in files and "final.pt" in files
    checkpoint_index = folder / "checkpoints.jsonl"
    assert digest(checkpoint_index) == row["checkpoint_sha256"]
    checkpoints = list(map(json.loads, checkpoint_index.read_text(encoding="utf-8").splitlines()))
    end = row["steps"] // 1024
    assert [(c["tag"], c["iteration"]) for c in checkpoints] == [("age0.00", 1), ("age1.00", end)]
    assert all(digest(folder / c["path"]) == c["sha256"] for c in checkpoints)
    if row["logging"]:
        assert {f"snapshots/source_u{u}.pt" for u in (0, end//2, end)} <= files.keys()
        for name, points in (("initial", [0]), ("source", sorted(set(range(64, end + 1, 64)) | {end}))):
            path = f"telemetry/{name}.jsonl"
            assert path in files
            trace = list(map(json.loads, (folder / path).read_text(encoding="utf-8").splitlines()))
            assert [r["update"] for r in trace] == points
            assert all(set(r["layers"]) == {"actor", "critic", "conv", "fc"} for r in trace)
            if name == "source":
                assert all("adam_step" in layer for r in trace for layer in r["layers"].values())
    return row


def run(folder, seed, steps, logging, technical):
    folder.mkdir(parents=True, exist_ok=False)
    cfg = resolve(dict(CONFIG, game=GAME, seed=seed, total_steps=steps, telemetry_every=64,
                       snapshot_fractions=[0., .5, 1.], checkpoint_fractions=[0., 1.],
                       run_name="source", run_kind="s07_invaders_source"))
    with torch.random.fork_rng(devices=[]):
        agent = PPO(cfg, folder)
    rng = torch.get_rng_state().clone()
    seeds = dict(init=seed_of("init", GAME, cfg["arch"], seed), ppo=seed_of("ppo", GAME, cfg["arch"], seed),
                 env=[seed_of("env", GAME, seed, i) for i in range(cfg["num_envs"])])
    torch.save(dict(theta0=agent.theta0), folder / "theta0.pt")
    record_artifact(folder, folder / "theta0.pt", "theta0")
    started = perf_counter()
    telemetry = Telemetry(folder, "initial", agent.model.layers(), agent.optimizer, every=64,
                          meta=dict(kind="s07_invaders_initial", config_hash=config_hash(cfg)), enabled=logging)
    telemetry.step(0, force=True)
    telemetry.close()
    agent.train(telemetry_enabled=logging)
    seconds = perf_counter() - started
    assert agent.global_step == steps
    state = transfer.state(agent)
    torch.save(dict(**state, theta0=agent.theta0), folder / "final.pt")
    record_artifact(folder, folder / "final.pt", "final_state")
    if logging:
        record_artifact(folder, folder / "runs_index.jsonl", "runs_index")
    with torch.random.fork_rng(devices=[]):
        restored = PPO(cfg, folder / "verify")
    assert fingerprint(transfer.replay_last(restored, hybrids.load(folder, "age1.00"))) == fingerprint(state)
    performance = {}
    if not technical:
        env_seeds = [seed_of("s07-invaders-source-eval", seed, i) for i in range(30)]
        policy_seed = seed_of("s07-invaders-source-eval-policy", seed)
        generator = torch.Generator().manual_seed(policy_seed)
        performance["trained"] = evaluate(agent.model, cfg, env_seeds, generator)
        performance["uniform"] = evaluate(None, cfg, env_seeds)
        performance["seeds"] = dict(environment=env_seeds, trained_policy=policy_seed, uniform_policy=env_seeds)
    assert torch.equal(rng, torch.get_rng_state())
    atomic_json(folder / "result.json", dict(identity=contract(), seed=seed, steps=steps, logging=logging,
        technical=technical, seconds=seconds, config=cfg, config_sha256=config_hash(cfg), seeds=seeds,
        performance=performance, final_sha256=digest(folder / "final.pt"), model=fingerprint(state),
        first_rollout=fingerprint(hybrids.load(folder, "age0.00")["rollout"]), last_rollout=fingerprint(agent.last_rollout),
        curve=agent.curve, resume_bit_equal=True, artifacts_sha256=digest(folder / "artifacts.jsonl"),
        checkpoint_sha256=digest(folder / "checkpoints.jsonl")))


def sealed(job, expected, identity):
    seal = read(job / "done.json")
    folder = job / seal["attempt"]
    assert digest(folder / "result.json") == seal["sha256"]
    return folder, verify(folder, expected, identity)


def group(job, seed, steps, logging, technical):
    expected = dict(seed=seed, steps=steps, logging=logging, technical=technical)
    path = job / "done.json"
    if not path.exists():
        folder = job / f"attempt_{len(list(job.glob('attempt_*'))):03d}"
        run(folder, seed, steps, logging, technical)
        row = verify(folder, expected, contract())
        atomic_json(path, dict(attempt=folder.name, sha256=digest(folder / "result.json")))
    else:
        _, row = sealed(job, expected, contract())
    if not technical:
        print("SOURCE", seed, round(row["seconds"], 1), row["performance"]["trained"], flush=True)
    return row


def slot(i, root, seeds, steps, logging, technical):
    if sys.platform == "win32":
        runner.base.pin_thread(runner.CORES[i][0])
    return [group(root / f"s{s}", s, steps, logging, technical) for s in seeds]


def launch(pool, root, seeds, steps, flags, technical):
    tasks = [pool.submit(slot, i, root, seeds[i::2], steps, f, technical) for i, f in enumerate(flags)]
    return [row for task in tasks for row in task.result()]


def calibrate(pool):
    root = OUT / "calibration"
    attempt = root / f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    launch(pool, attempt / "warm", TECH, 4096, (True, False), True)
    samples = []
    for rep in (0, 1):
        flags = (not rep, bool(rep))
        first = launch(pool, attempt / f"r{rep}/first", TECH, TECH_STEPS, flags, True)
        second = launch(pool, attempt / f"r{rep}/second", TECH, TECH_STEPS, flags[::-1], True)
        keys = ("seed", "config", "model", "first_rollout", "last_rollout", "curve")
        for x, y in zip(first, second, strict=True):
            on, off = (x, y) if x["logging"] else (y, x)
            samples.append(dict(seed=x["seed"], repeat=rep, on=on["seconds"], off=off["seconds"],
                                bit_equal=all(x[k] == y[k] for k in keys)))
        atomic_json(attempt / "timing.json", samples)
        print("CAL", rep, [round(100*(r["on"]/r["off"]-1), 2) for r in samples[-2:]], flush=True)
    cost = [r["on"]/r["off"]-1 for r in samples]
    passed = all(r["bit_equal"] for r in samples) and max(mean(cost), median(cost)) <= .05
    atomic_json(root / "summary.json", dict(identity=contract(), attempt=attempt.name, passed=passed, samples=samples,
                                           mean=mean(cost), median=median(cost)))
    print("GATE", passed, flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "train"))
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
        gate_path = OUT / "calibration/summary.json"
        gate = read(gate_path)
        costs = [r["on"]/r["off"]-1 for r in gate["samples"]]
        assert gate["identity"] == contract() and gate["passed"] and len(costs) == 4
        assert all(r["bit_equal"] for r in gate["samples"]) and max(mean(costs), median(costs)) <= .05
        rows = sorted(launch(pool, OUT / "science", SEEDS, STEPS, (True, True), False), key=lambda r: r["seed"])
    assert [r["seed"] for r in rows] == list(SEEDS) and len({r["final_sha256"] for r in rows}) == len(SEEDS)
    passed = sum(r["performance"]["trained"] > r["performance"]["uniform"] for r in rows) >= 5
    atomic_json(OUT / "summary.json", dict(identity=contract(), gate_sha256=digest(gate_path),
                                          quality_gate=passed, sources=rows))


if __name__ == "__main__":
    main()
