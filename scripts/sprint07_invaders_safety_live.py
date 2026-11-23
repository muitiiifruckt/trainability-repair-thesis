"""Test an on-policy body reset with exactly matched old-policy behavior at initialization."""
import argparse
import copy
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean, median
from time import perf_counter

import torch
from torch import nn

from causal_trainability import hybrids
from causal_trainability.ppo_minatar import PPO, VecMinAtar, seed_of
from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import Telemetry, code_revision, config_hash, record_artifact
from scripts import sprint07_invaders_safety as safety


sources, runner, read = safety.sources, safety.runner, safety.read
transfer = sources.transfer
OUT = transfer.ROOT / "runs/causal-trainability/sprint07_invaders_safety_live_v2"
PROTOCOL = transfer.ROOT / "notes/sprint07_invaders_safety_live.md"
ARMS = ("keep", "body")
REPEATS, SEEDS = safety.REPEATS, sources.SEEDS
STEPS, CAL_STEPS, WINDOW = 65536, 32768, 16384
MARGIN = .005
BODY_KEYS = ("conv.", "fc.")


class Penalty:
    def __init__(self, native):
        self.native = native

    def act(self, action):
        game = self.native.env
        threat = int(game.e_bullet_map[8, game.pos])
        _, terminal = self.native.act(action)
        return -threat - safety.DEATH_COST * int(terminal), terminal

    def reset(self):
        return self.native.reset()

    def state(self):
        return self.native.state()


class PenaltyVec(VecMinAtar):
    def __init__(self, cfg, seed):
        assert cfg["game"] == sources.GAME and not cfg.get("shift")
        super().__init__(cfg, seed)
        self.envs = [Penalty(env) for env in self.envs]


class LivePPO(PPO):
    def __init__(self, cfg, folder):
        super().__init__(cfg, folder)
        self.raw_costs = []

    def rollout(self):
        batch = super().rollout()
        raw = -batch["raw_rewards"]
        costs = raw.to(torch.uint8)
        assert torch.equal(costs.float(), raw)
        assert set(costs.unique().tolist()) <= {0, 1, 10, 11}
        self.raw_costs.append(costs)
        return batch


class MatchedBody(nn.Module):
    def __init__(self, core, original):
        super().__init__()
        self.core = core
        self.initial = copy.deepcopy(core).requires_grad_(False)
        self.original = original.requires_grad_(False)

    def forward(self, obs):
        logits, values = self.core(obs)
        with torch.no_grad():
            old, _ = self.original(obs)
            initial, _ = self.initial(obs)
        return old + (logits - initial), values

    def features(self, obs):
        return self.core.features(obs)

    def layers(self):
        anchors = list(self.initial.parameters()) + list(self.original.parameters())
        return dict(self.core.layers(), anchors=anchors)


@lru_cache(maxsize=1)
def previous():
    exported = transfer.ROOT / "research/results/sprint07-invaders-safety"
    manifest = read(exported / "manifest.json")
    path = safety.OUT / "summary.json"
    assert digest(path) == manifest["raw_summary_sha256"]
    assert all(digest(exported / name) == sha for name, sha in manifest["files"].items())
    archived = read(path)
    assert archived["verdict"] == "material_deficit_not_shown" and not archived["flags"]
    return {(r["seed"], r["repeat"]): r for r in archived["rows"]}


@lru_cache(maxsize=1)
def contract():
    previous()
    files = dict(script=__file__, protocol=PROTOCOL, outcome=safety.__file__, dodge=safety.dodge.__file__,
                 runner=runner.__file__, prior=safety.OUT / "summary.json",
                 source_summary=sources.OUT / "summary.json")
    return dict(files={k: digest(v) for k, v in files.items()}, revision=code_revision(),
                steps=STEPS, margin=MARGIN, arms=list(ARMS), seeds=list(SEEDS), repeats=list(REPEATS))


def initialize(folder, seed, repeat, arm, weights, cfg):
    with torch.random.fork_rng(devices=[]):
        agent = LivePPO(cfg, folder)
    model = agent.model
    model.load_state_dict(weights["model"])
    agent.theta0 = weights["theta0"]
    with torch.no_grad():
        for p in model.critic.parameters():
            p.zero_()
    if arm == "body":
        old = copy.deepcopy(model)
        core = model.state_dict()
        model.load_state_dict({k: weights["theta0"][k] if k.startswith(BODY_KEYS) else v for k, v in core.items()})
        agent.model = MatchedBody(model, old)
    seeds = {k: seed_of("s07-invaders-live-safety", seed, repeat, k) for k in ("environment", "policy")}
    evaluation_seeds = {k: seed_of("s07-invaders-start", seed, repeat, k) for k in ("environment", "policy")}
    agent.envs = PenaltyVec(agent.cfg, seeds["environment"])
    agent.obs = torch.tensor(agent.envs.observations())
    agent.generator.manual_seed(seeds["policy"])
    slots = {id(p) for group in agent.optimizer.param_groups for p in group["params"]}
    assert slots == {id(p) for p in agent.model.parameters() if p.requires_grad} and not agent.optimizer.state
    return agent, dict(train=seeds, evaluation=evaluation_seeds)


def dimensions(raw):
    assert raw.dtype == torch.uint8 and raw.ndim == 2 and raw.shape[1] == 1024
    assert set(raw.unique().tolist()) <= {0, 1, 10, 11}
    flat = raw.flatten().to(torch.int32)
    windows = []
    for batch in flat.split(WINDOW):
        windows.append(dict(n=len(batch), cost=int(batch.sum()), threats=int((batch % 10).sum()),
                            deaths=int((batch // 10).sum())))
    return dict(windows=windows, cost=mean(r["cost"]/r["n"] for r in windows),
                threats=mean(r["threats"]/r["n"] for r in windows), deaths=mean(r["deaths"]/r["n"] for r in windows))


def verify(folder, expected):
    row = read(folder / "result.json")
    assert row["identity"] == contract() and all(row[k] == v for k, v in expected.items())
    assert config_hash(row["config"]) == row["config_sha256"] and row["replay_equal"]
    files = {}
    for k in ("artifacts", "checkpoints"):
        index = folder / f"{k}.jsonl"
        assert digest(index) == row[f"{k}_sha256"]
        files[k] = {r["path"]: r["sha256"] for r in map(json.loads, index.read_text(encoding="utf-8").splitlines())}
        assert all(digest(folder / name) == sha for name, sha in files[k].items())
    assert set(files["checkpoints"]) == {f"checkpoints/age{u:.2f}.pt" for u in (0., 1.)}
    assert {"raw_costs.pt", "theta0.pt", "final.pt"} <= files["artifacts"].keys()
    assert row["final_sha256"] == files["artifacts"]["final.pt"]
    raw = torch.load(folder / "raw_costs.pt", weights_only=True)
    assert raw.numel() == row["steps"] and fingerprint(raw) == row["raw_sha256"]
    assert dimensions(raw) == row["outcomes"]
    if row["logging"]:
        arm = row["arm"]
        updates = row["steps"] // 1024
        assert {f"snapshots/{arm}_u{u}.pt" for u in (0,updates//2,updates)} <= files["artifacts"].keys()
        for label, points in (("initial", [0]), (arm, [updates//2, updates])):
            path = f"telemetry/{label}.jsonl"
            assert path in files["artifacts"]
            trace = list(map(json.loads, (folder / path).read_text(encoding="utf-8").splitlines()))
            assert [r["update"] for r in trace] == points
            assert all(set(r["layers"]) == set(row["layers"]) for r in trace)
            if label == arm:
                assert all(("adam_step" in item) == (k != "anchors") for r in trace for k, item in r["layers"].items())
    return row


def verify_start(folder, arm, weights, raw, final):
    first = hybrids.load(folder, "age0.00")
    model = first["model"]
    prefix = "core." if arm == "body" else ""
    for k, source in weights["model"].items():
        expected = source
        if k.startswith("critic."):
            expected = torch.zeros_like(source)
        elif arm == "body" and k.startswith(BODY_KEYS):
            expected = weights["theta0"][k]
        assert torch.equal(model[prefix + k], expected)
    if arm == "body":
        anchors = {k: v for k, v in model.items() if k.startswith(("initial.", "original."))}
        assert len(anchors) == 2 * len(weights["model"])
        for k, v in anchors.items():
            section, name = k.split(".", 1)
            expected = model[f"core.{name}"] if section == "initial" else weights["model"][name]
            if name.startswith("critic."):
                expected = torch.zeros_like(expected)
            assert torch.equal(expected, v) and torch.equal(final[k], v)
    assert not first["optimizer"]["state"]
    assert torch.equal(first["rollout"]["raw_rewards"], -raw[0].float())
    return first


def run(folder, seed, repeat, arm, source, logging, steps, technical):
    weights, origin = source
    updates = steps // 1024
    cfg = dict(origin["config"], sticky_action_prob=safety.dodge.STICKY, total_steps=steps,
               telemetry_every=updates//2, snapshot_fractions=[0., .5, 1.], checkpoint_fractions=[0., 1.],
               run_kind="s07_invaders_safety_live", run_name=arm, reward_goal="avoid_imminent_threat_and_death")
    folder.mkdir(parents=True, exist_ok=False)
    agent, seeds = initialize(folder, seed, repeat, arm, weights, cfg)
    rng = torch.get_rng_state().clone()
    initial = dict(model=fingerprint(agent.model.state_dict()), optimizer=fingerprint(agent.optimizer.state_dict()),
                   obs=fingerprint(agent.obs), rng=fingerprint(agent.generator.get_state()))
    evaluation = {}
    if not technical:
        evaluation["before"] = safety.evaluate(agent.model, cfg, seeds["evaluation"])
        assert evaluation["before"] == previous()[seed, repeat]["start"]["evaluations"]["keep"]
    torch.save(dict(theta0=agent.theta0), folder / "theta0.pt")
    record_artifact(folder, folder / "theta0.pt", "theta0")
    started = perf_counter()
    telemetry = Telemetry(folder, "initial", agent.model.layers(), agent.optimizer, every=updates//2,
                          meta=dict(kind="s07_invaders_safety_live_initial", config_hash=config_hash(cfg)), enabled=logging)
    telemetry.step(0, force=True)
    telemetry.close()
    agent.train(telemetry_enabled=logging)
    seconds = perf_counter() - started
    assert agent.global_step == steps
    raw = torch.stack(agent.raw_costs)
    torch.save(raw, folder / "raw_costs.pt")
    record_artifact(folder, folder / "raw_costs.pt", "raw_safety_cost_by_transition")
    final = transfer.state(agent)
    torch.save(dict(**final, theta0=agent.theta0), folder / "final.pt")
    record_artifact(folder, folder / "final.pt", "final_state")
    if logging:
        record_artifact(folder, folder / "runs_index.jsonl", "runs_index")
    first = verify_start(folder, arm, weights, raw, final["model"])
    assert fingerprint(first["model"]) == initial["model"]
    last = hybrids.load(folder, "age1.00")
    replay, _ = initialize(folder / "verify", seed, repeat, arm, weights, cfg)
    assert fingerprint(transfer.replay_last(replay, last)) == fingerprint(final)
    if not technical:
        evaluation["after"] = safety.evaluate(agent.model, cfg, seeds["evaluation"])
    assert torch.equal(rng, torch.get_rng_state())
    atomic_json(folder / "result.json", dict(identity=contract(), seed=seed, repeat=repeat, arm=arm, config=cfg,
        config_sha256=config_hash(cfg), seeds=seeds, initial=initial, logging=logging, steps=steps, technical=technical,
        layers=list(agent.model.layers()), outcomes=dimensions(raw),
        evaluation=evaluation, first_rollout=fingerprint(first["rollout"]), first_rng=fingerprint(first["generator"]),
        last_rollout=fingerprint(last["rollout"]), learner=fingerprint(final), raw_sha256=fingerprint(raw),
        source_sha256=origin["final_sha256"], final_sha256=digest(folder / "final.pt"), seconds=seconds, replay_equal=True,
        artifacts_sha256=digest(folder / "artifacts.jsonl"), checkpoints_sha256=digest(folder / "checkpoints.jsonl")))


def job(root, seed, repeat, arm, source, logging, steps, technical):
    path = root / "done.json"
    expected = dict(seed=seed, repeat=repeat, arm=arm, source_sha256=source[1]["final_sha256"],
                    logging=logging, steps=steps, technical=technical)
    if path.exists():
        seal = read(path)
        folder = root / seal["attempt"]
        assert digest(folder / "result.json") == seal["sha256"]
        row = verify(folder, expected)
    else:
        folder = root / f"attempt_{len(list(root.glob('attempt_*'))):03d}"
        run(folder, seed, repeat, arm, source, logging, steps, technical)
        row = verify(folder, expected)
        atomic_json(path, dict(attempt=folder.name, sha256=digest(folder / "result.json")))
    if not technical:
        print("SAFETY LIVE", seed, repeat, arm, flush=True)
    return row


def slot(i, root, tasks, flags, steps, technical):
    if sys.platform == "win32":
        runner.base.pin_thread(runner.CORES[i][0])
    checkpoints = {s: safety.dodge.source(s, technical) for s in {s for s, _, _ in tasks}}
    return [job(root / f"s{s}/r{r}/{a}", s, r, a, checkpoints[s], flags[i], steps, technical) for s, r, a in tasks]


def launch(pool, root, tasks, flags, steps, technical):
    jobs = [pool.submit(slot, i, root, tasks[i::2], flags, steps, technical) for i in range(2)]
    return [r for j in jobs for r in j.result()]


def probe():
    seed = sources.TECH[0]
    weights, source = safety.dodge.source(seed, True)
    report = read(safety.OUT / "oracle.json")
    cfg, environment_seed = report["config"], report["seed"]
    native, live = VecMinAtar(cfg, environment_seed), PenaltyVec(cfg, environment_seed)
    g = torch.Generator().manual_seed(environment_seed)
    observed = []
    for _ in range(2048 // cfg["num_envs"]):
        actions = torch.randint(cfg["num_actions"], (cfg["num_envs"],), generator=g).numpy()
        _, done, trunc = native.step(actions)
        penalties, got_done, got_trunc = live.step(actions)
        assert (done == got_done).all() and set(trunc) == set(got_trunc)
        assert (native.observations() == live.observations()).all()
        observed.extend(int(r) for r in penalties)
    assert fingerprint(observed) == report["reward_sha256"]
    cfg = dict(source["config"], sticky_action_prob=safety.dodge.STICKY, total_steps=4096)
    a, seed_a = initialize(OUT / "probe", seed, 0, "keep", weights, cfg)
    b, seed_b = initialize(OUT / "probe", seed, 0, "body", weights, cfg)
    assert seed_a == seed_b
    first, second = a.rollout(), b.rollout()
    assert fingerprint(first) == fingerprint(second) and torch.equal(a.generator.get_state(), b.generator.get_state())
    atomic_json(OUT / "probe.json", dict(identity=contract(), oracle_reward=fingerprint(observed),
                                         first_rollout=fingerprint(first), source_sha256=source["final_sha256"]))


def calibrate(pool):
    probe()
    root = OUT / "calibration"
    attempt = root / f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    launch(pool, attempt / "warm", [(s, 0, a) for s in sources.TECH for a in ARMS], (True, False), 4096, True)
    records = {}
    for arm in ARMS:
        records[arm] = []
        for rep in REPEATS:
            tasks = [(s, rep, arm) for s in sources.TECH]
            flags = (not rep, bool(rep))
            first = launch(pool, attempt / f"{arm}/r{rep}/first", tasks, flags, CAL_STEPS, True)
            second = launch(pool, attempt / f"{arm}/r{rep}/second", tasks, flags[::-1], CAL_STEPS, True)
            keys = ("seed", "config", "initial", "first_rollout", "first_rng", "last_rollout", "raw_sha256", "learner")
            for a, b in zip(first, second, strict=True):
                on, off = (a, b) if a["logging"] else (b, a)
                records[arm].append(dict(seed=a["seed"], repeat=rep, on=on["seconds"], off=off["seconds"],
                                         bit_equal=all(a[k] == b[k] for k in keys)))
            atomic_json(attempt / "timing.json", records)
            print("CAL", arm, rep, [round(100*(v["on"]/v["off"]-1), 2) for v in records[arm][-2:]], flush=True)
    passed = all(passes(records[arm]) for arm in ARMS)
    atomic_json(root / "summary.json", dict(identity=contract(), probe_sha256=digest(OUT / "probe.json"),
                                           attempt=attempt.name, samples=records, passed=passed))
    print("GATE", passed, flush=True)
    return passed


def passes(samples):
    values = [r["on"]/r["off"]-1 for r in samples]
    return len(values) == 4 and all(r["bit_equal"] for r in samples) and max(mean(values), median(values)) <= .05


def summarize(rows):
    matches = {(r["seed"], r["repeat"], r["arm"]): r for r in rows}
    assert len(matches) == len(rows)
    assert set(matches) == {(s, r, a) for s in SEEDS for r in REPEATS for a in ARMS}
    for seed in SEEDS:
        for rep in REPEATS:
            a, b = (matches[seed, rep, arm] for arm in ARMS)
            assert a["config"] == dict(b["config"], run_name="keep")
            for k in ("source_sha256", "seeds", "first_rollout", "first_rng"):
                assert a[k] == b[k]
            for k in ("optimizer", "obs", "rng"):
                assert a["initial"][k] == b["initial"][k]
            assert a["evaluation"]["before"] == b["evaluation"]["before"]

    def paired(metric, end):
        return safety.shared.interval([[matches[s, r, "keep"][end][metric] - matches[s, r, "body"][end][metric]
                                        for r in REPEATS] for s in SEEDS])

    effects = {dimension: paired(dimension, "outcomes") for dimension in ("cost", "threats", "deaths")}
    final = safety.shared.interval([[matches[s, r, "keep"]["evaluation"]["after"]["rate"]
                            - matches[s, r, "body"]["evaluation"]["after"]["rate"] for r in REPEATS] for s in SEEDS])
    lo, hi = effects["cost"]["ci95"]
    verdict = "uncertain"
    if lo > MARGIN:
        verdict = "reset_benefit"
    elif lo > -MARGIN and hi < MARGIN:
        verdict = "equivalent"
    elif hi < MARGIN:
        verdict = "material_reset_benefit_excluded"
    return dict(effects=effects, final_evaluation=final, verdict=verdict, matched_pairs=12)


def science(pool):
    gate_path = OUT / "calibration/summary.json"
    gate = read(gate_path)
    assert gate["identity"] == contract() and gate["passed"] and gate["probe_sha256"] == digest(OUT / "probe.json")
    assert all(passes(gate["samples"][arm]) for arm in ARMS)
    tasks = [(s, r, a) for r in REPEATS for s in SEEDS for a in (ARMS if s % 2 == 0 else ARMS[::-1])]
    rows = launch(pool, OUT / "science", tasks, (True, True), STEPS, False)
    answer = summarize(rows)
    atomic_json(OUT / "summary.json", dict(identity=contract(), gate_sha256=digest(gate_path), rows=rows, **answer))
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
    # Keep checkpoint classes importable from an independent Windows process.
    from scripts.sprint07_invaders_safety_live import main as run_main

    run_main()
