"""Train fresh CNN+LayerNorm sources paired by seed with the CNN cohort."""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean, median
from time import perf_counter

import torch

from causal_trainability import hybrids
from causal_trainability.ppo_minatar import CONFIG, PPO, resolve, seed_of
from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import Telemetry, code_revision, config_hash, record_artifact
from scripts import sprint07_goal_schedule as original
from scripts import sprint07_invaders_sources as verifier


runner, transfer, read = original.runner, original.transfer, original.read
SEEDS, TECH = original.SEEDS, (0, 1)
ARCH, GAME = "cnn_ln", "breakout"
OUT = transfer.ROOT / "runs/causal-trainability/sprint07_layernorm_sources_v1"
PROTOCOL = transfer.ROOT / "notes/sprint07_goal_schedule_layernorm.md"
STEPS, CAL_STEPS = transfer.SOURCE_STEPS, 131072


@lru_cache(maxsize=1)
def contract():
    files = dict(script=__file__, protocol=PROTOCOL, previous_schedule=original.__file__,
                 previous_sources=original.base.sources.OUT / "summary.json", verify=verifier.__file__)
    return dict(files={k: digest(v) for k, v in files.items()}, revision=code_revision(),
                seeds=list(SEEDS), technical=list(TECH), config=resolve(dict(CONFIG, game=GAME, arch=ARCH)),
                steps=STEPS, calibration_steps=CAL_STEPS)


def source_cfg(seed, steps):
    return resolve(dict(CONFIG, game=GAME, arch=ARCH, seed=seed, total_steps=steps, telemetry_every=64,
                        snapshot_fractions=[0., .5, 1.], checkpoint_fractions=[0., 1.],
                        run_name="source", run_kind="s07_layernorm_sources"))


def run(folder, seed, steps, logging, technical):
    folder.mkdir(parents=True, exist_ok=False)
    cfg = source_cfg(seed, steps)
    with torch.random.fork_rng(devices=[]):
        learner = PPO(cfg, folder)
    rng = torch.get_rng_state().clone()
    seeds = dict(init=seed_of("init", GAME, ARCH, seed), ppo=seed_of("ppo", GAME, ARCH, seed), env=seed)
    torch.save(dict(theta0=learner.theta0), folder / "theta0.pt")
    record_artifact(folder, folder / "theta0.pt", "theta0")
    started = perf_counter()
    trace = Telemetry(folder, "initial", learner.model.layers(), learner.optimizer, every=64,
                      meta=dict(kind="s07_layernorm_initial", config_hash=config_hash(cfg)), enabled=logging)
    trace.step(0, force=True)
    trace.close()
    learner.train(telemetry_enabled=logging)
    elapsed = perf_counter() - started
    assert learner.global_step == steps and torch.equal(rng, torch.get_rng_state())
    state = transfer.state(learner)
    torch.save(dict(**state, theta0=learner.theta0), folder / "final.pt")
    record_artifact(folder, folder / "final.pt", "final_state")
    if logging:
        record_artifact(folder, folder / "runs_index.jsonl", "runs_index")
    with torch.random.fork_rng(devices=[]):
        restored = PPO(cfg, folder / "verify")
    assert fingerprint(transfer.replay_last(restored, hybrids.load(folder, "age1.00"))) == fingerprint(state)
    assert torch.equal(rng, torch.get_rng_state())
    atomic_json(folder / "result.json", dict(identity=contract(), seed=seed, steps=steps, logging=logging,
        technical=technical, seconds=elapsed, config=cfg, config_sha256=config_hash(cfg), seeds=seeds,
        final_sha256=digest(folder / "final.pt"), model=fingerprint(state), curve=learner.curve, resume_bit_equal=True,
        first_rollout=fingerprint(hybrids.load(folder, "age0.00")["rollout"]), last_rollout=fingerprint(learner.last_rollout),
        artifacts_sha256=digest(folder / "artifacts.jsonl"), checkpoint_sha256=digest(folder / "checkpoints.jsonl")))


def group(job, seed, steps, logging, technical):
    expected = dict(seed=seed, steps=steps, config=source_cfg(seed, steps), logging=logging, technical=technical)
    path = job / "done.json"
    if path.exists():
        _, row = verifier.sealed(job, expected, contract())
    else:
        folder = job / f"attempt_{len(list(job.glob('attempt_*'))):03d}"
        run(folder, seed, steps, logging, technical)
        row = verifier.verify(folder, expected, contract())
        atomic_json(path, dict(attempt=folder.name, sha256=digest(folder / "result.json")))
    if not technical:
        print("LAYERNORM SOURCE", seed, round(row["seconds"], 1), flush=True)
    return row


def work(i, root, items, steps, logging, technical):
    if sys.platform == "win32":
        runner.base.pin_thread(runner.CORES[i][0])
    return [group(root / f"s{s}", s, steps, logging, technical) for s in items]


def launch(pool, root, items, steps, flags, technical):
    tasks = [pool.submit(work, i, root, items[i::2], steps, flag, technical) for i, flag in enumerate(flags)]
    return [row for job in tasks for row in job.result()]


def paired_calibration(root, measure, keys):
    samples = []
    for repeat in (0, 1):
        flags = (not repeat, bool(repeat))
        first = measure(root / f"r{repeat}/first", flags)
        second = measure(root / f"r{repeat}/second", flags[::-1])
        for a, b in zip(first, second, strict=True):
            on, off = (a, b) if a["logging"] else (b, a)
            assert on["logging"] and not off["logging"]
            samples.append(dict(seed=a["seed"], repeat=repeat, on=on["seconds"], off=off["seconds"],
                                bit_equal=all(a[k] == b[k] for k in keys)))
        atomic_json(root / "timing.json", samples)
        print("CAL", repeat, [round(100*(r["on"]/r["off"] - 1), 2) for r in samples[-2:]], flush=True)
    return samples


def calibrate(pool):
    root = OUT / "calibration"
    attempt = root / f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    launch(pool, attempt / "warm", TECH, 4096, (True, False), True)
    def measure(path, flags):
        return launch(pool, path, TECH, CAL_STEPS, flags, True)
    samples = paired_calibration(attempt, measure, ("seed", "config", "model", "first_rollout", "last_rollout", "curve"))
    passed = original.passes(samples)
    ratios = [r["on"]/r["off"] - 1 for r in samples]
    atomic_json(root / "summary.json", dict(identity=contract(), samples=samples, attempt=attempt.name, passed=passed,
                                           mean=mean(ratios), median=median(ratios)))
    print("GATE", passed, flush=True)
    return passed


def science(pool):
    gate_path = OUT / "calibration/summary.json"
    gate = read(gate_path)
    assert gate["identity"] == contract() and gate["passed"] and original.passes(gate["samples"])
    previous = original.base.source_manifest()["sources"]
    for row in previous:
        assert source_cfg(row["seed"], STEPS) == dict(row["config"], arch=ARCH, run_kind="s07_layernorm_sources")
    rows = sorted(launch(pool, OUT / "science", SEEDS, STEPS, (True, True), False), key=lambda r: r["seed"])
    assert [r["seed"] for r in rows] == list(SEEDS) and len({r["final_sha256"] for r in rows}) == len(SEEDS)
    atomic_json(OUT / "summary.json", dict(identity=contract(), gate_sha256=digest(gate_path), sources=rows))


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
