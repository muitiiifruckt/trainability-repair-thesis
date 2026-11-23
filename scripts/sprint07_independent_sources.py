"""Train and seal the new Breakout histories used by the independent diagnostic."""
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import torch

from causal_trainability.sprint03_live import atomic_json, digest
from scripts import sprint07_actor_stream as runner
from scripts import sprint07_transfer as transfer


OUT = transfer.ROOT / "runs/causal-trainability/sprint07_independent_sources_v1"
PROTOCOL = transfer.ROOT / "notes/sprint07_independent_reward.md"
SEEDS = tuple(range(300, 306))


@lru_cache(maxsize=1)
def contract():
    return dict(seeds=list(SEEDS), steps=transfer.SOURCE_STEPS, source=transfer.identity(),
                gate_sha256=transfer.gate(), protocol_sha256=digest(PROTOCOL), script_sha256=digest(__file__),
                runner_sha256=digest(runner.__file__), revision=transfer.code_revision())


def sealed(seed, identity):
    folder = OUT / f"s{seed}"
    seal = transfer.read(folder / "done.json")
    assert seal["identity"] == identity
    attempt = folder / seal["attempt"]
    assert seal["sha256"] == digest(attempt / "result.json")
    row = transfer.verify(attempt)
    assert (row["seed"], row["arm"], row["repeat"], row["steps"], row["logging"]) == (
        seed, "source", 0, transfer.SOURCE_STEPS, True)
    assert row["config"]["sticky_action_prob"] == .10 and not row["config"].get("shift")
    return attempt, row


def train_slot(slot, identity):
    assert contract() == identity
    if sys.platform == "win32":
        runner.base.pin_thread(runner.CORES[slot][0])
    results = []
    for seed in SEEDS[slot::len(runner.CORES)]:
        folder = OUT / f"s{seed}"
        if not (folder / "done.json").exists():
            attempt = folder / f"attempt_{len(list(folder.glob('attempt_*'))):03d}"
            transfer.run(attempt, seed, 0, "source", transfer.SOURCE_STEPS, scientific=True)
            transfer.verify(attempt)
            atomic_json(folder / "done.json", dict(attempt=attempt.name, identity=identity,
                                                  sha256=digest(attempt / "result.json")))
        attempt, row = sealed(seed, identity)
        print("SOURCE", seed, round(row["seconds"], 2), flush=True)
        results.append({**{key: row[key] for key in ("seed", "steps", "config", "config_sha256", "seeds",
                        "final_sha256", "learner_fingerprint", "artifacts_sha256", "checkpoint_index_sha256",
                        "resume_bit_equal", "seconds")}, "result_sha256": digest(attempt / "result.json")})
    return results


def main():
    runner.worker_init()
    path = OUT / "dependency_manifest.json"
    identity = contract()
    if path.exists():
        assert transfer.read(path) == identity
    else:
        atomic_json(path, identity)
    with ProcessPoolExecutor(max_workers=len(runner.CORES), initializer=runner.worker_init) as pool:
        jobs = [pool.submit(train_slot, slot, identity) for slot in range(len(runner.CORES))]
        rows = sorted([row for job in jobs for row in job.result()], key=lambda row: row["seed"])
    assert [row["seed"] for row in rows] == list(SEEDS)
    assert len({row["final_sha256"] for row in rows}) == len(SEEDS)
    for name in ("init", "ppo", "env"):
        assert len({row["seeds"][name] for row in rows}) == len(SEEDS)
    atomic_json(OUT / "summary.json", dict(identity=identity, sources=rows))


if __name__ == "__main__":
    main()
