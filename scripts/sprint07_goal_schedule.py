"""Branch the same PPO history into equal-exposure reward curricula."""
import argparse
import copy
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean, median
from time import perf_counter

import torch

from causal_trainability import hybrids
from causal_trainability.ppo_minatar import PPO, VecMinAtar, seed_of
from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import Telemetry, TelemetryStore, code_revision, config_hash, record_artifact
from scripts import sprint07_independent_reward as base


sources, runner, read = base.sources, base.runner, base.read
transfer = sources.transfer
OUT = transfer.ROOT / "runs/causal-trainability/sprint07_goal_schedule_v3"
PROTOCOL = transfer.ROOT / "notes/sprint07_goal_schedule.md"
SCHEDULES = {"blocked": "AAAABBBB", "alternating": "ABABABAB"}
ARMS, SEEDS, TECH = tuple(SCHEDULES), sources.SEEDS, (100, 101)
BATCH, BLOCK, TECH_BLOCK = 1024, 16384, 8192


class RewardGame:
    def __init__(self, native, cap):
        self.native, self.cap = native, cap
        self.goal, self.steps = "A", 0

    def act(self, action):
        self.native_reward, terminal = self.native.act(action)
        self.steps += 1
        self.left_reward = int(not terminal and self.steps < self.cap and self.native.env.pos <= 2)
        return (self.native_reward if self.goal == "A" else self.left_reward), terminal

    def reset(self):
        self.steps = 0
        return self.native.reset()

    def state(self):
        return self.native.state()


class ScheduleVec(VecMinAtar):
    def __init__(self, cfg, seed):
        assert cfg["game"] == "breakout" and not cfg.get("shift")
        super().__init__(cfg, seed)
        self.envs = [RewardGame(e, cfg["episode_cap"]) for e in self.envs]
        self.rewards = []

    def step(self, actions):
        values, done, truncated = super().step(actions)
        self.rewards.append([[int(e.native_reward), e.left_reward] for e in self.envs])
        return values, done, truncated


class SchedulePPO(PPO):
    def __init__(self, cfg, folder):
        super().__init__(cfg, folder)
        self.curves = []

    def rollout(self):
        goal = self.cfg["schedule"][self.global_step // self.cfg["block_steps"]]
        for env in self.envs.envs:
            env.goal = goal
        self.envs.rewards.clear()
        batch = super().rollout()
        raw = torch.tensor(self.envs.rewards, dtype=torch.uint8).reshape(-1, 2)
        chosen = raw[:, int(goal == "B")]
        assert torch.equal(chosen.float(), batch["raw_rewards"])
        self.curves.append(torch.column_stack((raw, chosen)))
        return batch


@lru_cache(maxsize=1)
def contract():
    manifest = base.source_manifest()
    files = dict(script=__file__, protocol=PROTOCOL, base=base.__file__, runner=runner.__file__,
                 source_summary=sources.OUT / "summary.json")
    assert [r["seed"] for r in manifest["sources"]] == list(SEEDS)
    return dict(files={k: digest(v) for k, v in files.items()}, revision=code_revision(), schedules=SCHEDULES,
                seeds=list(SEEDS), block=BLOCK, technical=TECH_BLOCK)


def initialize(folder, seed, weights, cfg):
    with torch.random.fork_rng(devices=[]):
        agent = SchedulePPO(cfg, folder)
    agent.model.load_state_dict(weights["model"])
    agent.optimizer.load_state_dict(copy.deepcopy(weights["optimizer"]))
    agent.theta0 = weights["theta0"]
    seeds = {k: seed_of("s07-goal-schedule", seed, k) for k in ("environment", "policy")}
    agent.envs = ScheduleVec(agent.cfg, seeds["environment"])
    agent.obs = torch.tensor(agent.envs.observations())
    agent.generator.manual_seed(seeds["policy"])
    return agent, seeds


def blocks(raw, cfg):
    size = cfg["block_steps"]
    assert raw.shape == (cfg["total_steps"] // BATCH, BATCH, 3) and raw.dtype == torch.uint8
    flat = raw.reshape(-1, 3)
    result = []
    for goal, data in zip(cfg["schedule"], flat.split(size), strict=True):
        assert len(data) == size and torch.equal(data[:, 2], data[:, int(goal == "B")])
        result.append(dict(goal=goal, steps=len(data), native=int(data[:,0].sum()),
                           left=int(data[:,1].sum()), collected=int(data[:,2].sum())))
    return result


def load_input(seed, technical):
    weights, cfg, sha = base.weights_for(seed, technical)
    assert weights["optimizer"]["state"] and cfg["game"] == "breakout"
    return weights, cfg, sha


def train_schedule(agent, logging):
    cfg = agent.cfg
    arm = cfg["run_name"]
    store = TelemetryStore(agent.out, "curriculum") if logging else None
    every = cfg["telemetry_every"]
    telemetry = Telemetry(agent.out, arm, agent.model.layers(), agent.optimizer, every=every,
                          meta=dict(kind="s07_goal_schedule", config_hash=config_hash(cfg)),
                          enabled=logging, store=store)
    block_updates = cfg["block_steps"] // BATCH
    telemetry.step(0, force=True)
    telemetry.snapshot(0, agent.model, agent.optimizer)
    for agent.iteration in range(1, agent.iterations + 1):
        batch = agent.rollout()
        if agent.iteration in (1, agent.iterations):
            agent.checkpoint("age0.00" if agent.iteration == 1 else "age1.00")
        updates = agent.learn(batch)
        if logging and agent.iteration % every == 0:
            telemetry.step(agent.iteration, metrics=dict(updates, env_steps=agent.global_step))
        if logging and agent.iteration % block_updates == 0:
            telemetry.snapshot(agent.iteration, agent.model, agent.optimizer)
    if store is not None:
        store.close()


def boundary_states(folder):
    return torch.load(folder / "snapshots/curriculum.pt", weights_only=True, map_location="cpu")


def check(folder, expected, identity):
    row = read(folder / "result.json")
    assert row["identity"] == identity and all(row[k] == v for k, v in expected.items()) and row["replay_equal"]
    assert row["config_sha256"] == config_hash(row["config"])
    files = {}
    for kind in ("artifacts", "checkpoints"):
        index = folder / f"{kind}.jsonl"
        assert digest(index) == row[f"{kind}_sha256"]
        files[kind] = {r["path"]: r["sha256"] for r in map(json.loads, index.read_text(encoding="utf-8").splitlines())}
        assert all(digest(folder / name) == sha for name, sha in files[kind].items())
    assert set(files["checkpoints"]) == {"checkpoints/age0.00.pt", "checkpoints/age1.00.pt"}
    assert {"raw.pt", "theta0.pt", "final.pt"} <= files["artifacts"].keys()
    assert row["final_sha256"] == files["artifacts"]["final.pt"]
    raw = torch.load(folder / "raw.pt", weights_only=True)
    assert row["raw_sha256"] == fingerprint(raw) and row["blocks"] == blocks(raw, row["config"])
    if row["logging"]:
        arm = row["arm"]
        every = row["config"]["block_steps"] // BATCH
        points = list(range(every, row["config"]["total_steps"] // BATCH + 1, every))
        telemetry_path = "telemetry/curriculum.jsonl"
        assert {telemetry_path, "snapshots/curriculum.pt"} <= files["artifacts"].keys()
        assert set(boundary_states(folder)) == {f"{arm}_u{u}" for u in (0, *points)}
        telemetry_every = row["config"]["telemetry_every"]
        trace = list(map(json.loads, (folder / telemetry_path).read_text(encoding="utf-8").splitlines()))
        assert [r["update"] for r in trace] == [0, *(p for p in points if p % telemetry_every == 0)]
        assert all(set(r["layers"]) == {"conv", "fc", "actor", "critic"} for r in trace)
        assert all("adam_step" in layer for r in trace for layer in r["layers"].values())
    return row


def run(folder, seed, arm, source, block, logging):
    weights, src_cfg, sha = source
    cfg = dict(src_cfg, total_steps=block * 8, block_steps=block, schedule=SCHEDULES[arm], sticky_action_prob=.25,
               telemetry_every=2*block//BATCH, snapshot_fractions=[i/8 for i in range(9)],
               checkpoint_fractions=[0.,1.], run_name=arm, run_kind="s07_goal_schedule")
    folder.mkdir(parents=True, exist_ok=False)
    agent, seeds = initialize(folder, seed, weights, cfg)
    rng = torch.get_rng_state().clone()
    initial = fingerprint(transfer.state(agent))
    torch.save(dict(theta0=agent.theta0), folder / "theta0.pt")
    record_artifact(folder, folder / "theta0.pt", "theta0")
    started = perf_counter()
    train_schedule(agent, logging)
    seconds = perf_counter() - started
    assert torch.equal(rng, torch.get_rng_state()) and agent.global_step == cfg["total_steps"]
    raw = torch.stack(agent.curves)
    torch.save(raw, folder / "raw.pt")
    record_artifact(folder, folder / "raw.pt", "native_left_and_selected_rewards")
    final = transfer.state(agent)
    torch.save(dict(**final, theta0=agent.theta0), folder / "final.pt")
    record_artifact(folder, folder / "final.pt", "final_state")
    if logging:
        record_artifact(folder, folder / "runs_index.jsonl", "runs_index")
    first, last = (hybrids.load(folder, t) for t in ("age0.00", "age1.00"))
    for k in ("model", "optimizer"):
        assert fingerprint(first[k]) == fingerprint(weights[k])
    assert torch.equal(last["rollout"]["raw_rewards"], raw[-1,:,2].float())
    restore, _ = initialize(folder / "verify", seed, weights, cfg)
    assert fingerprint(transfer.replay_last(restore, last)) == fingerprint(final)
    atomic_json(folder / "result.json", dict(identity=contract(), seed=seed, arm=arm, config=cfg,
        config_sha256=config_hash(cfg), seeds=seeds, seconds=seconds, logging=logging, initial=initial, source_sha256=sha,
        first_rollout=fingerprint(first["rollout"]), last_rollout=fingerprint(last["rollout"]),
        raw_sha256=fingerprint(raw), first_block=fingerprint(raw[:block//BATCH]), learner=fingerprint(final),
        final_sha256=digest(folder/"final.pt"), artifacts_sha256=digest(folder/"artifacts.jsonl"),
        checkpoints_sha256=digest(folder/"checkpoints.jsonl"), blocks=blocks(raw,cfg), replay_equal=True))


def sealed(job, expected, identity):
    seal = read(job/"done.json")
    folder = job/seal["attempt"]
    assert digest(folder/"result.json") == seal["sha256"]
    return folder, check(folder, expected, identity)


def work(i, root, tasks, flags, block, technical):
    if sys.platform == "win32":
        runner.base.pin_thread(runner.CORES[i][0])
    weights = {s: load_input(s, technical) for s in {s for s, _ in tasks}}
    rows = []
    for seed, arm in tasks:
        job = root/f"s{seed}"/arm
        source = weights[seed]
        expected = dict(seed=seed, arm=arm, source_sha256=source[2], logging=flags[i])
        path = job/"done.json"
        if path.exists():
            _, r = sealed(job, expected, contract())
        else:
            folder = job/f"attempt_{len(list(job.glob('attempt_*'))):03d}"
            run(folder, seed, arm, source, block, flags[i])
            r = check(folder, expected, contract())
            atomic_json(path, dict(attempt=folder.name, sha256=digest(folder/"result.json")))
        assert r["config"]["block_steps"] == block
        if not technical:
            print("SCHEDULE", seed, arm, round(r["seconds"], 1), flush=True)
        rows.append(r)
    return rows


def launch(pool, root, tasks, flags, block, technical):
    jobs = [pool.submit(work, i, root, tasks[i::2], flags, block, technical) for i in range(2)]
    return [r for j in jobs for r in j.result()]


def passes(samples):
    times = [s["on"]/s["off"]-1 for s in samples]
    return len(times) == 4 and all(s["bit_equal"] for s in samples) and max(mean(times), median(times)) <= .05


def calibrate(pool):
    root = OUT/"calibration"
    attempt = root/f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    launch(pool, attempt/"warm", list(zip(TECH, ARMS, strict=True)), (True, True), 1024, True)
    records = {a: [] for a in ARMS}
    for arm in ARMS:
        for rep in (0,1):
            tasks = [(s, arm) for s in TECH]
            flags = (not rep, bool(rep))
            a = launch(pool, attempt/f"{arm}/r{rep}/first", tasks, flags, TECH_BLOCK, True)
            b = launch(pool, attempt/f"{arm}/r{rep}/second", tasks, flags[::-1], TECH_BLOCK, True)
            keys = ("config","seeds","initial","first_rollout","last_rollout","raw_sha256","learner")
            for x, y in zip(a,b,strict=True):
                on, off = (x,y) if x["logging"] else (y,x)
                records[arm].append(dict(seed=x["seed"], repeat=rep, on=on["seconds"], off=off["seconds"],
                                         bit_equal=all(x[k]==y[k] for k in keys)))
            atomic_json(attempt/"timing.json", records)
            print("CAL", arm, rep, [round(100*(v["on"]/v["off"]-1),2) for v in records[arm][-2:]], flush=True)
    passed = all(passes(records[a]) for a in ARMS)
    atomic_json(root/"summary.json",dict(identity=contract(),attempt=attempt.name,samples=records,passed=passed))
    print("GATE", passed, flush=True)
    return passed


def science(pool):
    gate_path = OUT/"calibration/summary.json"
    gate = read(gate_path)
    assert gate["passed"] and gate["identity"] == contract() and all(passes(gate["samples"][a]) for a in ARMS)
    tasks = [(s,a) for s in SEEDS for a in (ARMS if s % 2 == 0 else ARMS[::-1])]
    root = OUT/"science"
    rows = launch(pool, root, tasks, (True,True), BLOCK, False)
    index = {(r["seed"],r["arm"]):r for r in rows}
    assert len(index) == len(rows) == len(SEEDS)*2
    for seed in SEEDS:
        a,b = (index[seed,arm] for arm in ARMS)
        assert all(a[k] == b[k] for k in ("initial","seeds","source_sha256","first_rollout","first_block"))
        snapshots = []
        for arm in ARMS:
            folder,_ = sealed(root/f"s{seed}"/arm, dict(seed=seed,arm=arm,logging=True), contract())
            snapshots.append(fingerprint(boundary_states(folder)[f"{arm}_u{BLOCK//BATCH}"]))
        assert snapshots[0] == snapshots[1]
    atomic_json(OUT/"summary.json", dict(identity=contract(), rows=rows, gate_sha256=digest(gate_path), matched_first_blocks=6))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate","science"))
    args = parser.parse_args()
    runner.worker_init()
    manifest = OUT/"dependency_manifest.json"
    if manifest.exists():
        assert read(manifest) == contract()
    else:
        atomic_json(manifest,contract())
    with ProcessPoolExecutor(max_workers=2,initializer=runner.worker_init) as pool:
        if args.phase=="calibrate":
            if not calibrate(pool):
                raise SystemExit(1)
        else:
            science(pool)


if __name__ == "__main__":
    from scripts.sprint07_goal_schedule import main as run_main

    run_main()
