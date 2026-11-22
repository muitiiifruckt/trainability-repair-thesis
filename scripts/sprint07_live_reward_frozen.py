"""Separate the changed initial policy from the gain enabled by PPO updates."""
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from statistics import mean, stdev

import torch

from causal_trainability import hybrids
from causal_trainability.ppo_minatar import ActorCritic
from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import ROOT, code_revision, record_artifact
from scripts import sprint07_live_reward as live
from scripts.sprint07_actor_stream import base, worker_init
from scripts.sprint07_transfer import read


OUT = ROOT / "runs/causal-trainability/sprint07_live_reward_frozen_v1"
ARMS = ("keep", "actor")


@torch.no_grad()
def branch(row, source, contract):
    key = (row["seed"], row["repeat"], row["arm"])
    s, r, arm = key
    job = live.OUT / "science" / f"s{s}/r{r}/{arm}"
    sealed = read(job / "done.json")
    folder = job / sealed["attempt"]
    assert digest(folder / "result.json") == sealed["sha256"] == row["result_sha256"]
    initial = hybrids.load(folder, "age0.00")
    assert fingerprint(initial["model"]) == row["initial"]["model"] and not initial["optimizer"]["state"]
    cfg, seeds = row["config"], row["seeds"]
    output = OUT / f"s{s}/r{r}/{arm}"
    if (output / "done.json").exists():
        pointer = read(output / "done.json")
        folder = output / pointer["attempt"]
        assert digest(folder / "result.json") == pointer["sha256"]
        saved = read(folder / "result.json")
        assert saved["contract"] == contract and saved["raw_sha256"] == digest(folder / "rewards.pt")
        assert saved["source_result_sha256"] == row["result_sha256"]
        return saved
    attempt = output / f"attempt_{len(list(output.glob('attempt_*'))):03d}"
    attempt.mkdir(parents=True, exist_ok=False)
    global_rng = torch.get_rng_state().clone()
    with torch.random.fork_rng(devices=[]):
        model = ActorCritic(cfg)
    model.load_state_dict(initial["model"])
    env = live.GoalVec(cfg, seeds["environment"])
    rng = torch.Generator().manual_seed(seeds["policy"])
    raw = []
    first_obs, first_actions = [], []
    batch_len = len(initial["rollout"]["actions"]) // cfg["num_envs"]
    for i in range(live.STEPS // cfg["num_envs"]):
        obs = torch.tensor(env.observations())
        logits, _ = model(obs)
        action = torch.multinomial(logits.softmax(-1), 1, generator=rng).flatten()
        reward, _, _ = env.step(action.numpy())
        raw.append(torch.tensor(reward, dtype=torch.uint8))
        if i < batch_len:
            first_obs.append(obs)
            first_actions.append(action)
        if i + 1 == batch_len:
            assert torch.equal(torch.cat(first_obs), initial["rollout"]["obs"])
            assert torch.equal(torch.cat(first_actions), initial["rollout"]["actions"])
            assert torch.equal(torch.cat(raw).float(), initial["rollout"]["raw_rewards"])
            assert torch.equal(rng.get_state(), initial["generator"])
    assert torch.equal(global_rng, torch.get_rng_state()) and fingerprint(model.state_dict()) == row["initial"]["model"]
    rewards = torch.cat(raw)
    raw_path = attempt / "rewards.pt"
    torch.save(rewards, raw_path)
    record_artifact(attempt, raw_path, "frozen_policy_rewards")
    result = dict(seed=s, repeat=r, arm=arm, source_result_sha256=row["result_sha256"], trained_auc=row["auc"],
                  initial_model_sha256=row["initial"]["model"], start_equal=True, source=source,
                  contract=contract, raw_sha256=digest(raw_path), artifact_path=raw_path.relative_to(OUT).as_posix(),
                  first_rollout=row["first_rollout"], final_rng=fingerprint(rng.get_state()),
                  episodes=len(env.finished), mean_episode_length=mean(x[1] for x in env.finished) if env.finished else None,
                  **live.density(rewards.tolist(), live.STEPS))
    atomic_json(attempt / "result.json", result)
    atomic_json(output / "done.json", dict(attempt=attempt.name, sha256=digest(attempt / "result.json")))
    print("FROZEN", s, r, arm, flush=True)
    return result


def worker(slot, rows, source, contract):
    if sys.platform == "win32":
        base.pin_thread((8, 10)[slot])
    return [branch(r, source, contract) for r in rows]


def summarize(rows):
    index = {(r["seed"], r["repeat"], r["arm"]): r for r in rows}
    assert len(index) == 24
    out = {}
    for name, calc in (("frozen", lambda a, b: a["auc"] - b["auc"]),
                       ("trained", lambda a, b: a["trained_auc"] - b["trained_auc"]),
                       ("updates_interaction", lambda a, b: (a["trained_auc"] - b["trained_auc"]) - (a["auc"] - b["auc"]))):
        values = [mean(calc(index[s, r, "actor"], index[s, r, "keep"]) for r in live.REPEATS) for s in live.SEEDS]
        m = mean(values)
        half = 2.570581835636314 * stdev(values) / math.sqrt(6)
        out[name] = dict(mean=m, ci95=[m-half, m+half], per_history=values)
    return out


def main():
    path = live.OUT / "summary.json"
    source = digest(path)
    prior = read(path)
    assert prior["gate_sha256"] == digest(live.OUT / "calibration/summary.json")
    assert prior["physical_sha256"] == digest(live.OUT / "physical_probe.json")
    contract = dict(revision=code_revision(), script_sha256=digest(__file__), live_script_sha256=digest(live.__file__),
                    source=source, arms=list(ARMS), steps=live.STEPS)
    manifest = OUT / "dependency_manifest.json"
    if manifest.exists():
        assert read(manifest) == contract
    else:
        atomic_json(manifest, contract)
    jobs = sorted((r for r in prior["rows"] if r["arm"] in ARMS), key=lambda r: (r["seed"], r["repeat"], r["arm"]))
    with ProcessPoolExecutor(max_workers=2, initializer=worker_init) as pool:
        pending = [pool.submit(worker, i, jobs[i::2], source, contract) for i in range(2)]
        rows = [r for task in pending for r in task.result()]
    effects = summarize(rows)
    atomic_json(OUT / "summary.json", dict(identity=contract, rows=rows, effects=effects))
    print(effects, flush=True)


if __name__ == "__main__":
    from scripts.sprint07_live_reward_frozen import main as run_main

    run_main()
