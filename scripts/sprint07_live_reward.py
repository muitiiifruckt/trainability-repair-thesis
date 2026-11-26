"""Matched on-policy PPO interventions under the left-paddle reward."""
import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from statistics import mean, median, stdev
from time import perf_counter

import torch

from causal_trainability import hybrids
from causal_trainability.ppo_minatar import PPO, VecMinAtar, seed_of
from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import ROOT, Telemetry, code_revision, config_hash, record_artifact
from scripts import sprint07_actor_stream as runner
from scripts.sprint07_actor_targets import relabel
from scripts.sprint07_start_policy_rule import SEEDS
from scripts.sprint07_transfer import read, replay_last, state


OUT = ROOT / "runs/causal-trainability/sprint07_live_reward_v2"
PROTOCOL = ROOT / "notes/sprint07_live_reward.md"
PRIOR = ROOT / "research/results/sprint07-actor-targets"
ARMS = ("keep", "actor", "body")
REPEATS = (0, 1)
STICKY = .25
STEPS = 65536
WINDOW = 16384
MARGIN = .01


class LeftReward:
    def __init__(self, native, cap):
        self.native = native
        self.cap = cap
        self.steps = 0

    def act(self, action):
        _, terminal = self.native.act(action)
        self.steps += 1
        rewarded = not terminal and self.steps < self.cap and self.native.env.pos <= 2
        return float(rewarded), terminal

    def reset(self):
        self.steps = 0
        return self.native.reset()

    def state(self):
        return self.native.state()


class GoalVec(VecMinAtar):
    def __init__(self, cfg, seed):
        assert cfg["game"] == "breakout" and not cfg.get("shift")
        super().__init__(cfg, seed)
        self.envs = [LeftReward(env, cfg["episode_cap"]) for env in self.envs]


class GoalPPO(PPO):
    def __init__(self, cfg, folder):
        super().__init__(cfg, folder)
        self.raw_curve = []

    def rollout(self):
        batch = super().rollout()
        raw = batch["raw_rewards"]
        rewards = raw.to(torch.uint8)
        assert torch.equal(raw, rewards.to(raw.dtype)) and int(rewards.max()) <= 1
        self.raw_curve.append(rewards)
        return batch


@lru_cache(maxsize=1)
def identity():
    manifest = read(PRIOR / "manifest.json")
    assert all(digest(PRIOR / file) == sha for file, sha in manifest["files"].items())
    return dict(script_sha256=digest(__file__), protocol_sha256=digest(PROTOCOL), runner_sha256=digest(runner.__file__),
                prior_sha256=digest(PRIOR / "manifest.json"), revision=code_revision(), seeds=list(SEEDS),
                steps=STEPS, arms=list(ARMS), repeats=list(REPEATS), sticky=STICKY)


def initial_learner(folder, seed, repeat, arm, weights, cfg, environment_class=GoalVec):
    with torch.random.fork_rng(devices=[]):
        agent = GoalPPO(cfg, folder)
    agent.model.load_state_dict(weights["theta0" if arm == "body" else "model"])
    agent.theta0 = weights["theta0"]
    with torch.no_grad():
        if arm in ("actor", "body"):
            for p in agent.model.actor.parameters():
                p.zero_()
        for p in agent.model.critic.parameters():
            p.zero_()
    seeds = {k: seed_of("s07-live-reward", seed, repeat, k) for k in ("environment", "policy", "eval_env", "eval_policy")}
    agent.envs = environment_class(agent.cfg, seeds["environment"])
    agent.obs = torch.tensor(agent.envs.observations())
    agent.generator.manual_seed(seeds["policy"])
    assert not agent.optimizer.state
    return agent, seeds


@torch.no_grad()
def evaluation(model, cfg, seeds):
    env = GoalVec(cfg, seeds["eval_env"])
    rng = torch.Generator().manual_seed(seeds["eval_policy"])
    total = 0
    for _ in range(8192 // cfg["num_envs"]):
        logits, _ = model(torch.tensor(env.observations()))
        action = torch.multinomial(logits.softmax(-1), 1, generator=rng).flatten().numpy()
        reward, _, _ = env.step(action)
        total += int(reward.sum())
    return dict(n=8192, total=total, rate=total / 8192, finished=[list(episode) for episode in env.finished])


def density(raw, steps):
    assert len(raw) == steps and all(0 <= x <= 1 for x in raw)
    bins = [raw[i:i+WINDOW] for i in range(0, steps, WINDOW)]
    windows = [dict(n=len(b), total=sum(b), mean=mean(b)) for b in bins]
    return dict(windows=windows, auc=mean(r["mean"] for r in windows))


def verify(folder, contract=None):
    row = read(folder / "result.json")
    assert row["identity"] == (identity() if contract is None else contract)
    assert row["config_sha256"] == config_hash(row["config"])
    files = {}
    for name, key in (("artifacts", "artifact_sha256"), ("checkpoints", "checkpoint_sha256")):
        path = folder / f"{name}.jsonl"
        assert digest(path) == row[key]
        files[name] = {r["path"]: r["sha256"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
        assert all(digest(folder / p) == h for p, h in files[name].items())
    assert {"theta0.pt", "final.pt", "raw_rewards.pt"} <= files["artifacts"].keys()
    assert row["final_sha256"] == files["artifacts"]["final.pt"]
    assert set(files["checkpoints"]) == {"checkpoints/age0.00.pt", "checkpoints/age1.00.pt"} and row["replay_equal"]
    raw = torch.load(folder / "raw_rewards.pt", weights_only=True)
    assert fingerprint(raw) == row["raw_sha256"]
    assert density(raw.flatten().tolist(), row["steps"]) == {k: row[k] for k in ("windows", "auc")}
    if row["steps"] == STEPS and row["logging"]:
        arm = row["arm"]
        assert {f"snapshots/{arm}_u{p}.pt" for p in (0, 32, 64)} <= files["artifacts"].keys()
        for name, points in (("initial", [0]), (arm, [32, 64])):
            path = f"telemetry/{name}.jsonl"
            assert path in files["artifacts"]
            trace = [json.loads(s) for s in (folder / path).read_text(encoding="utf-8").splitlines()]
            assert [r["update"] for r in trace] == points
            expected = set(row.get("layer_names", ("conv", "fc", "actor", "critic")))
            assert all(set(r["layers"]) == expected for r in trace)
            if name == arm:
                assert all(("adam_step" in layer) == (key != "anchors")
                           for r in trace for key, layer in r["layers"].items())
    return row


def run(folder, seed, repeat, sticky, source, arm, logging, calibration, steps, *,
        initializer=initial_learner, contract=None):
    weights, cfg, source_sha = source
    cfg = dict(cfg, sticky_action_prob=sticky, reward_goal="left_after_action_if_alive", total_steps=steps,
               run_kind="s07_live_reward", run_name=arm, telemetry_every=32)
    folder.mkdir(parents=True, exist_ok=False)
    agent, seeds = initializer(folder, seed, repeat, arm, weights, cfg)
    cfg = agent.cfg
    rng = torch.get_rng_state().clone()
    core = getattr(agent.model, "core", agent.model)
    initial = dict(model=fingerprint(agent.model.state_dict()), optimizer=fingerprint(agent.optimizer.state_dict()),
                   obs=fingerprint(agent.obs), rng=fingerprint(agent.generator.get_state()),
                   body=fingerprint({k: v for k, v in core.state_dict().items() if k.startswith(("conv.", "fc."))}))
    torch.save({"theta0": agent.theta0}, folder / "theta0.pt")
    record_artifact(folder, folder / "theta0.pt", "theta0")
    ev = {} if calibration else {"before": evaluation(agent.model, cfg, seeds)}
    revision = contract.get("revision") if contract is not None else None
    started = perf_counter()
    telemetry = Telemetry(folder, "initial", agent.model.layers(), agent.optimizer, every=32,
                          meta=dict(kind="s07_live_reward_initial", config_hash=config_hash(cfg)),
                          enabled=logging, revision=revision)
    telemetry.step(0, force=True)
    telemetry.close()
    agent.train(telemetry_enabled=logging, telemetry_revision=revision)
    if logging:
        record_artifact(folder, folder / "runs_index.jsonl", "runs_index")
    seconds = perf_counter() - started
    assert agent.global_step == steps
    raw = torch.stack(agent.raw_curve)
    torch.save(raw, folder / "raw_rewards.pt")
    record_artifact(folder, folder / "raw_rewards.pt", "raw_rewards_all_steps")
    final = dict(**state(agent), theta0=agent.theta0)
    torch.save(final, folder / "final.pt")
    record_artifact(folder, folder / "final.pt", "final_state")
    first = hybrids.load(folder, "age0.00")
    assert fingerprint(first["model"]) == initial["model"] and fingerprint(first["optimizer"]) == initial["optimizer"]
    last = hybrids.load(folder, "age1.00")
    copy, _ = initializer(folder / "resume", seed, repeat, arm, weights, cfg)
    assert fingerprint(replay_last(copy, last)) == fingerprint(state(agent))
    if not calibration:
        ev["after"] = evaluation(agent.model, cfg, seeds)
    assert torch.equal(rng, torch.get_rng_state())
    row = dict(identity=identity() if contract is None else contract, revision=code_revision(), seed=seed, repeat=repeat,
               arm=arm, config=cfg, layer_names=list(agent.model.layers()),
               config_sha256=config_hash(cfg), source_sha256=source_sha, steps=steps, logging=logging, seeds=seeds,
               initial=initial, first_rollout=fingerprint(first["rollout"]), first_rng=fingerprint(first["generator"]),
               last_rollout=fingerprint(last["rollout"]), evaluation=ev, learner=fingerprint(final),
               final_sha256=digest(folder / "final.pt"), raw_sha256=fingerprint(raw), artifact_sha256=digest(folder / "artifacts.jsonl"),
               checkpoint_sha256=digest(folder / "checkpoints.jsonl"), episode_curve=agent.curve,
               seconds=seconds, replay_equal=True, **density(raw.flatten().tolist(), steps))
    atomic_json(folder / "result.json", row)
    return verify(folder, contract)


def group(job, seed, repeat, sticky, source, logging, cal, sink, *, steps=STEPS):
    arm = job.name
    assert arm in ARMS
    if (job / "done.json").exists():
        seal = read(job / "done.json")
        folder = job / seal["attempt"]
        assert digest(folder / "result.json") == seal["sha256"]
        row = verify(folder)
    else:
        folder = job / f"attempt_{len(list(job.glob('attempt_*'))):03d}"
        row = run(folder, seed, repeat, sticky, source, arm, logging, cal, steps)
        atomic_json(job / "done.json", dict(attempt=folder.name, sha256=digest(folder / "result.json")))
        if not cal:
            print("DONE", seed, repeat, arm, flush=True)
    assert tuple(row[k] for k in ("seed", "repeat", "arm", "steps", "logging", "source_sha256")) == (
        seed, repeat, arm, steps, logging, source[2])
    return sink.submit(dict, row, result_sha256=digest(folder / "result.json"))


def technical_probe():
    weights, cfg, sha = runner.base.source_weights(100, True)
    rows = []
    for cap in (9, cfg["episode_cap"]):
        config = dict(cfg, sticky_action_prob=STICKY, episode_cap=cap, total_steps=4096)
        native, seeds = initial_learner(OUT / "physical_probe", 100, 0, "actor", weights, config, VecMinAtar)
        shifted, seeds2 = initial_learner(OUT / "physical_probe", 100, 0, "actor", weights, config)
        a, b = native.rollout(), shifted.rollout()
        fields = ("obs", "next_obs", "actions", "dones", "values", "timeouts", "logprobs", "shape")
        assert seeds == seeds2 and fingerprint(native.generator.get_state()) == fingerprint(shifted.generator.get_state())
        assert all(fingerprint(a[k]) == fingerprint(b[k]) for k in fields)
        remapped, support = relabel(a, config)
        assert all(fingerprint(remapped[k]) == fingerprint(b[k]) for k in ("raw_rewards", "advantages", "returns"))
        if not math.isfinite(support["advantage_correlation"]):
            assert (a["advantages"].var() == 0).item()
            support["advantage_correlation"] = None
        assert int(b["dones"].sum()) > 0
        if cap == 9:
            assert len(b["timeouts"]) > 0
        else:
            assert int(b["dones"].sum()) > len(b["timeouts"])
        rows.append(dict(config=config, seed=100, seeds=seeds, source_sha256=sha, transitions=len(b["actions"]),
                         ended=int(b["dones"].sum()), timeouts=len(b["timeouts"]), support=support,
                         native_rollout=fingerprint(a), relabeled_rollout=fingerprint(b)))
    atomic_json(OUT / "physical_probe.json", dict(identity=identity(), passed=True, rows=rows))


def calibration():
    path = OUT / "calibration"
    technical_probe()
    pairs = []
    with ProcessPoolExecutor(max_workers=2, initializer=runner.worker_init) as pool:
        root = path / "warm"
        warm = root / f"a{len(list(root.glob('a*')))}"
        runner.run_concurrent(pool, warm, [(warm / f"s{s}/actor", s, 9, STICKY) for s in (100, 101)],
                              (True, False), True, run_group=partial(group, steps=4096))
        for i, arm in enumerate(ARMS):
            root = path / arm
            seal = root / "timing.json"
            if seal.exists():
                pairs.append(read(seal))
                continue
            attempt = root / f"attempt_{len(list(root.glob('attempt_*'))):03d}"
            results = []
            for j, flags in enumerate(((True, False), (False, True)) if i % 2 == 0 else ((False, True), (True, False))):
                stage = attempt / f"pair{j}"
                specs = [(stage / f"slot{s}/{arm}", 100+i, 0, STICKY) for s in range(2)]
                results.append(runner.run_concurrent(pool, stage, specs, flags, True, run_group=group)["rows"])
            reference = results[0][0]
            keys = ("initial", "seeds", "first_rollout", "first_rng", "last_rollout", "learner", "raw_sha256", "episode_curve")
            equal = all(row[k] == reference[k] for batch in results for row in batch for k in keys)
            samples = []
            for slot in range(2):
                timed = {row[slot]["logging"]: row[slot]["seconds"] for row in results}
                samples.append(dict(slot=slot, on=timed[True], off=timed[False], overhead=timed[True] / timed[False] - 1))
            row = dict(arm=arm, seed=100+i, bit_equal=equal, samples=samples, attempt=attempt.name)
            pairs.append(row)
            atomic_json(seal, row)
            print("CAL", arm, [round(100*p["overhead"], 2) for p in samples], equal, flush=True)
    times = timing_values(pairs)
    passed = max(mean(times), median(times)) <= .05 and all(r["bit_equal"] for r in pairs)
    atomic_json(path / "summary.json", dict(identity=identity(), passed=passed, pairs=pairs, mean=mean(times), median=median(times)))
    print("GATE", passed, flush=True)
    return passed


def timing_values(pairs):
    assert tuple(r["arm"] for r in pairs) == ARMS and all([v["slot"] for v in r["samples"]] == [0, 1] for r in pairs)
    return [p["on"] / p["off"] - 1 for arm in pairs for p in arm["samples"]]


def summarize(rows):
    entries = {(r["seed"], r["repeat"], r["arm"]): r for r in rows}
    assert len(entries) == len(SEEDS)*len(REPEATS)*len(ARMS)
    for s in SEEDS:
        for r in REPEATS:
            keep, actor, body = [entries[s, r, arm] for arm in ARMS]
            assert all(actor[k] == body[k] for k in ("first_rollout", "first_rng", "seeds", "source_sha256"))
            assert actor["evaluation"]["before"] == body["evaluation"]["before"]
            assert keep["initial"]["body"] == actor["initial"]["body"] != body["initial"]["body"]
            assert keep["seeds"] == actor["seeds"] and keep["source_sha256"] == actor["source_sha256"]
            for other in (actor, body):
                assert all(keep["initial"][k] == other["initial"][k] for k in ("optimizer", "obs", "rng"))
    effects = {}
    for a, b in (("actor", "keep"), ("body", "actor"), ("body", "keep")):
        means = [mean(entries[s, r, a]["auc"] - entries[s, r, b]["auc"] for r in REPEATS) for s in SEEDS]
        m = mean(means)
        half = 2.570581835636314*stdev(means)/math.sqrt(len(means))
        effects[f"{a}_minus_{b}"] = dict(mean=m, ci95=[m-half, m+half], per_history=means,
                                          practical_benefit=m-half > MARGIN, upper_below_margin=m+half < MARGIN)
    return effects


def compact_eval(row):
    episodes = row["finished"]
    return dict(n=row["n"], total=row["total"], rate=row["rate"], episodes=len(episodes),
                mean_episode_length=mean(e[1] for e in episodes) if episodes else None,
                mean_episode_reward=mean(e[0] for e in episodes) if episodes else None)


def science():
    gate_path = OUT / "calibration/summary.json"
    gate = read(gate_path)
    points = timing_values(gate["pairs"])
    assert gate["identity"] == identity() and gate["passed"] and max(mean(points), median(points)) <= .05
    assert all(x["bit_equal"] for x in gate["pairs"])
    physical_path = OUT / "physical_probe.json"
    probe = read(physical_path)
    assert probe["identity"] == identity() and probe["passed"]
    root = OUT / "science"
    barrier = root / f"queue_{len(list(root.glob('queue_*'))):03d}"
    tasks = [(root / f"s{s}/r{r}/{arm}", s, r, STICKY) for s in SEEDS for r in REPEATS for arm in ARMS]
    with ProcessPoolExecutor(max_workers=2, initializer=runner.worker_init) as pool:
        rows = runner.run_concurrent(pool, barrier, tasks, True, False, run_group=group)["rows"]
    effects = summarize(rows)
    fields = ("seed", "repeat", "arm", "auc", "windows", "source_sha256", "config", "seeds", "initial", "first_rollout",
              "first_rng", "final_sha256", "raw_sha256", "artifact_sha256", "checkpoint_sha256", "result_sha256", "seconds")
    compact = [{**{k: r[k] for k in fields}, "evaluation": {t: compact_eval(v) for t, v in r["evaluation"].items()}}
               for r in rows]
    atomic_json(OUT / "summary.json", dict(identity=identity(), gate_sha256=digest(gate_path),
                                           physical_sha256=digest(physical_path), rows=compact, effects=effects))
    print("RESULT", json.dumps(effects), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("probe", "calibrate", "science"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    path = OUT / "dependency_manifest.json"
    if path.exists():
        assert read(path) == identity()
    else:
        atomic_json(path, identity())
    if args.phase == "probe":
        technical_probe()
    elif args.phase == "calibrate":
        if not calibration():
            raise SystemExit(1)
    else:
        science()


if __name__ == "__main__":
    from scripts.sprint07_live_reward import main as run_main

    run_main()
