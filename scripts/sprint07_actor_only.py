"""Measure actor-only policy gains on shared train and evaluation data."""
import argparse
import copy
import json
import math
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from statistics import mean, median, stdev
from time import perf_counter, time

import numpy as np
import torch

from causal_trainability.common_batch_v2 import zero_heads
from causal_trainability.ppo_minatar import PPO, VecMinAtar, seed_of
from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import ROOT, TelemetryStore, code_revision, config_hash, record_artifact
from scripts import sprint07_start_policy_rule as sources
from scripts import sprint07_transfer as transfer
from scripts.sprint07_transfer import read


OUT = ROOT / "runs/causal-trainability/sprint07_actor_only_v7"
PROTOCOL = ROOT / "notes/sprint07_actor_only.md"
MODES = ("fresh_full", "aged_full", "fresh_head_only", "aged_head_only")
DYNAMICS = (.10, .25)
REPEATS = (0, 1, 2)
CAL_SEEDS = (100, 101, 102, 103)
CAL_GROUPS = 4
UPDATES = 8
LOG_POINTS = (0, 4, UPDATES)
MARGIN = .001


def probe_cpus():
    return tuple(int(cpu) for cpu in os.environ.get("THESIS_ACTOR_PROBE_CPUS", "").split(",") if cpu)


def pin_thread(cpu):
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentThread.restype = wintypes.HANDLE
    kernel.SetThreadAffinityMask.argtypes = (wintypes.HANDLE, ctypes.c_size_t)
    kernel.SetThreadAffinityMask.restype = ctypes.c_size_t
    if not kernel.SetThreadAffinityMask(kernel.GetCurrentThread(), 1 << cpu):
        raise ctypes.WinError(ctypes.get_last_error())


def background_executor():
    cpus = probe_cpus()
    if cpus:
        return ThreadPoolExecutor(max_workers=1, initializer=pin_thread, initargs=(cpus[1],))
    return ThreadPoolExecutor(max_workers=1)


def identity():
    return dict(revision=code_revision(), script_sha256=digest(__file__), protocol_sha256=digest(PROTOCOL),
                modes=list(MODES), dynamics=list(DYNAMICS), repeats=list(REPEATS), seeds=list(sources.SEEDS),
                log_points=list(LOG_POINTS), calibration_groups=CAL_GROUPS, cpus=list(probe_cpus()))


def source_weights(seed, calibration):
    out, row = (transfer.sealed(seed, "source", 0) if calibration else
                sources.sealed(seed, "source", "source", 0))
    assert row["config"]["sticky_action_prob"] == .10 and not row["config"].get("shift")
    weights = torch.load(out / "final.pt", weights_only=True, map_location="cpu")
    return weights, row["config"], row["final_sha256"]


def learner(cfg, folder, weights):
    with torch.random.fork_rng(devices=[]):
        agent = PPO(cfg, folder)
    agent.model.load_state_dict(weights)
    zero_heads(agent.model)
    return agent


def collect(cfg, folder, initial, seeds):
    agent = learner(cfg, folder, initial)
    agent.envs = VecMinAtar(cfg, seeds["environment"])
    agent.obs = torch.tensor(agent.envs.observations())
    agent.generator.manual_seed(seeds["policy"])
    batch = agent.rollout()
    assert not batch["values"].any() and batch["logprobs"].unique().numel() == 1
    assert batch["advantages"].var() > 1e-8
    return batch


def measure(model, batch, cfg):
    advantages = batch["advantages"]
    adv = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    device_log_ratios = []
    with torch.no_grad():
        for start in range(0, len(adv), 1024):
            sl = slice(start, start + 1024)
            logits, critic = model(batch["obs"][sl])
            assert not critic.any()
            log_selected = logits.log_softmax(-1).gather(1, batch["actions"][sl, None]).squeeze(1)
            device_log_ratios.append(log_selected - batch["logprobs"][sl])
    ratio = torch.cat(device_log_ratios).exp()
    loss = torch.maximum(-adv * ratio, -adv * ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"]))
    return dict(loss=float(loss.mean()), clip_fraction=float(((ratio - 1).abs() > cfg["clip"]).float().mean()))


def pack(tensors):
    return torch.cat([p.detach().reshape(-1) for p in tensors]).numpy() if tensors else np.empty(0)


def layer_state(keys, gradients, snapshot, adam_keys):
    adam = snapshot["optimizer"]["state"]
    states = [adam.get(adam_keys[key], {}) for key in keys]
    row = dict(weights=pack([snapshot["model"][key] for key in keys]), gradient=pack(gradients))
    if all("exp_avg" in s for s in states):
        row.update(m=pack([s["exp_avg"] for s in states]), v=pack([s["exp_avg_sq"] for s in states]),
                   step=float(states[0]["step"]))
    return row


def norm(x):
    return float(np.square(x, dtype=np.float64).sum() ** .5)


class Logger:
    def __init__(self, folder, cfg, points=LOG_POINTS):
        self.store = TelemetryStore(folder, "actor_probe")
        self.folder = folder
        self.cfg_hash = config_hash(cfg)
        self.adam_eps = cfg["adam_eps"]
        self.points = points
        self.threads = background_executor()
        self.jobs = []
        self.initial = {}
        self.previous = {}
        self.bundles = {}
        (self.folder / "snapshots").mkdir()

    def write(self, name, update, snapshot, parameter_groups, gradients, adam_keys):
        state = {key: layer_state(keys, gradients[key], snapshot, adam_keys) for key, keys in parameter_groups.items()}
        now = time()
        if update == 0:
            self.initial[name] = self.previous[name] = {key: v["weights"] for key, v in state.items()}
            meta = dict(run_id=name, started_at=now, telemetry=self.store.path, every=self.points[1],
                        layers={key: v["weights"].size for key, v in state.items()}, revision="revision.json",
                        kind="s07_actor_probe", config_hash=self.cfg_hash)
            with (self.folder / "runs_index.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(meta) + "\n")
        layers = {}
        for key, tensors in state.items():
            weights = tensors["weights"]
            weight_norm = norm(weights)
            row = dict(weight_norm=weight_norm, dist_init=norm(weights - self.initial[name][key]),
                       grad_norm=norm(tensors["gradient"]),
                       effective_step=norm(weights - self.previous[name][key]) / weight_norm if weight_norm else None)
            if "m" in tensors:
                sqrt_v = np.sqrt(tensors["v"])
                qs = np.quantile(sqrt_v.astype(np.float64), (.01, .5, .99))
                row.update(adam_m_norm=norm(tensors["m"]), adam_sqrt_v_q01=float(qs[0]),
                           adam_sqrt_v_q50=float(qs[1]), adam_sqrt_v_q99=float(qs[2]),
                           adam_step=tensors["step"], adam_frac_sqrt_v_below_10eps=float(np.mean(sqrt_v < 10 * self.adam_eps)))
            layers[key] = row
        self.previous[name] = {key: v["weights"] for key, v in state.items()}
        self.store.writer.items.put(dict(run_id=name, update=update, time=now, layers=layers, metrics={}))
        self.bundles.setdefault(name, {})[f"{name}_u{update}"] = snapshot
        if update == self.points[-1]:
            self.save_bundle(name, self.bundles.pop(name))

    def save_bundle(self, name, bundle):
        path = self.folder / "snapshots" / f"{name}.pt"
        torch.save(bundle, path)
        record_artifact(self.folder, path, "snapshot_bundle")

    def capture(self, name, update, agent):
        self.store.snapshot(name, update, agent.model, agent.optimizer)
        return self.store.snapshots.pop(f"{name}_u{update}")

    def log(self, name, update, agent):
        snapshot = self.capture(name, update, agent)
        names = {parameter: name for name, parameter in agent.model.named_parameters()}
        groups = agent.model.layers()
        parameter_groups = {key: [names[p] for p in params] for key, params in groups.items()}
        gradients = {key: [p.grad.detach().clone() for p in params if p.grad is not None]
                     for key, params in groups.items()}
        adam_keys = {names[param]: slot
                     for live, saved in zip(agent.optimizer.param_groups, snapshot["optimizer"]["param_groups"], strict=True)
                     for param, slot in zip(live["params"], saved["params"], strict=True)}
        self.jobs.append(self.threads.submit(self.write, name, update, snapshot, parameter_groups, gradients, adam_keys))

    def close(self):
        self.threads.shutdown()
        self.store.close()
        for job in self.jobs:
            job.result()
        assert not self.bundles
        for name in ("revision.json", "runs_index.jsonl"):
            record_artifact(self.folder, self.folder / name, "telemetry_index")


def cell(name, cfg, folder, weights, train, evaluation, order_seed, logger):
    body, scope = name.split("_", 1)
    agent = learner(cfg, folder, weights["model" if body == "aged" else "theta0"])
    for key, param in agent.model.named_parameters():
        param.requires_grad_(key.startswith("actor.") or (scope == "full" and not key.startswith("critic.")))
    assert not agent.optimizer.state
    agent.generator.manual_seed(order_seed)
    before = measure(agent.model, evaluation, cfg)
    assert before["clip_fraction"] == 0
    unchanged = {key: param.detach().clone() for key, param in agent.model.named_parameters() if not param.requires_grad}
    gradient_norms = []
    update = 0

    def on_step(*_):
        nonlocal update
        update += 1
        if update <= 2:
            gradient_norms.append({layer: math.sqrt(sum(float(p.grad.detach().square().sum())
                                  for p in group if p.grad is not None))
                                  for layer, group in agent.model.layers().items()})
        if logger is not None and update in LOG_POINTS:
            logger.log(name, update, agent)

    if logger is not None:
        logger.log(name, 0, agent)
    hook = agent.optimizer.register_step_post_hook(on_step)
    started = perf_counter()
    training = agent.learn(train)
    train_seconds = perf_counter() - started
    hook.remove()
    assert update == UPDATES and gradient_norms[0]["conv"] == gradient_norms[0]["fc"] == 0
    assert all(torch.equal(param, unchanged[key]) and param not in agent.optimizer.state
               for key, param in agent.model.named_parameters() if key in unchanged)
    after = measure(agent.model, evaluation, cfg)
    state = dict(model=agent.model.state_dict(), optimizer=agent.optimizer.state_dict())
    return dict(before=before, after=after, gain=before["loss"] - after["loss"], training=training,
                gradients=gradient_norms, state=fingerprint(state),
                generator=fingerprint(agent.generator.get_state())), train_seconds


def saved_group(job, expected):
    seal = read(job / "done.json")
    folder = job / seal["attempt"]
    assert digest(folder / "result.json") == seal["result_sha256"]
    saved = read_verified(folder)
    assert tuple(saved[k] for k in ("seed", "repeat", "sticky", "logging", "source_sha256")) == expected
    return saved


def finish_group(job, folder, logger, tensors, row, started):
    if logger is not None:
        logger.close()
    torch.save(tensors, folder / "inputs.pt")
    record_artifact(folder, folder / "inputs.pt", "fixed_batches_theta0")
    row.update(artifacts_sha256=digest(folder / "artifacts.jsonl"), latency_seconds=perf_counter() - started)
    atomic_json(folder / "result.json", row)
    verified = read_verified(folder)
    atomic_json(job / "done.json", dict(attempt=folder.name, result_sha256=digest(folder / "result.json")))
    return verified


def group(job, seed, repeat, sticky, source, logging, calibration, sink):
    if (job / "done.json").exists():
        return sink.submit(saved_group, job, (seed, repeat, sticky, logging, source[2]))
    folder = job / f"attempt_{len(list(job.glob('attempt_*'))):03d}"
    started = perf_counter()
    weights, source_cfg, source_sha = source
    namespace = "calibration" if calibration else "science"
    seeds = {split: {kind: seed_of("s07-actor-probe", namespace, seed, repeat, split, kind)
                    for kind in ("environment", "policy")} for split in ("train", "evaluation")}
    order_seed = seed_of("s07-actor-probe", namespace, seed, repeat, "order")
    cfg = dict(source_cfg, sticky_action_prob=sticky, num_steps=256, total_steps=2048,
               update_epochs=2, vf_coef=0., ent_coef=0.)
    evaluation_cfg = dict(cfg, num_steps=1024, total_steps=8192)
    global_rng = torch.get_rng_state().clone()
    train = collect(cfg, folder, weights["theta0"], seeds["train"])
    evaluation = collect(evaluation_cfg, folder, weights["theta0"], seeds["evaluation"])
    batch_hash = {"train": fingerprint(train), "evaluation": fingerprint(evaluation)}
    assert batch_hash["train"] != batch_hash["evaluation"]
    folder.mkdir(parents=True, exist_ok=True)
    logger = Logger(folder, cfg) if logging else None
    results, durations = {}, []
    try:
        for name in MODES:
            results[name], dt = cell(name, cfg, folder, weights, train, evaluation, order_seed, logger)
            durations.append(dt)
        assert len({r["before"]["loss"] for r in results.values()}) == 1
        assert len({r["generator"] for r in results.values()}) == 1
        assert all(math.isfinite(r["gain"]) for r in results.values())
        assert torch.equal(global_rng, torch.get_rng_state()) and batch_hash == {
            "train": fingerprint(train), "evaluation": fingerprint(evaluation)}
    except BaseException:
        if logger is not None:
            logger.close()
        raise
    row = dict(seed=seed, repeat=repeat, sticky=sticky, logging=logging, source_sha256=source_sha,
               config=cfg, evaluation_config=evaluation_cfg, config_sha256=config_hash(cfg),
               evaluation_config_sha256=config_hash(evaluation_cfg),
               seeds=seeds, order_seed=order_seed, batch_hash=batch_hash, cells=results,
               train_actions=fingerprint(train["actions"]), eval_actions=fingerprint(evaluation["actions"]),
               train_seconds=sum(durations))
    tensors = dict(train=train, evaluation=evaluation, theta0=weights["theta0"])
    return sink.submit(finish_group, job, folder, logger, tensors, row, started)


def run_pipeline(specs):
    pending = deque()
    results = []
    with background_executor() as sink:
        for spec in specs:
            if len(pending) == 2:
                results.append(pending.popleft().result())
            pending.append(group(*spec, sink=sink))
        results.extend(future.result() for future in pending)
    return results


def read_verified(folder):
    row = read(folder / "result.json")
    assert config_hash(row["config"]) == row["config_sha256"]
    assert config_hash(row["evaluation_config"]) == row["evaluation_config_sha256"]
    index = folder / "artifacts.jsonl"
    assert digest(index) == row["artifacts_sha256"]
    for line in index.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        assert digest(folder / entry["path"]) == entry["sha256"]
    if row["logging"]:
        logs = [json.loads(line) for line in (folder / "telemetry/actor_probe.jsonl").read_text().splitlines()]
        for name in MODES:
            snapshots = torch.load(folder / "snapshots" / f"{name}.pt", weights_only=True, map_location="cpu")
            metrics = [r for r in logs if r["run_id"] == name]
            assert [r["update"] for r in metrics] == list(LOG_POINTS)
            assert all(set(r["layers"]) == {"conv", "fc", "actor", "critic"} for r in metrics)
            assert set(snapshots) == {f"{name}_u{k}" for k in LOG_POINTS}
            final = snapshots[f"{name}_u{UPDATES}"]
            assert row["cells"][name]["state"] == fingerprint({k: final[k] for k in ("model", "optimizer")})
    return row


def timing_pair(job, seeds, repeat, sticky, source, logging_first):
    path = job / "timing.json"
    if path.exists():
        return read(path)
    attempt = job / f"timing_attempt_{len(list(job.glob('timing_attempt_*'))):03d}"
    outcomes = {}
    for on in (logging_first, not logging_first):
        root = attempt / str(int(on))
        specs = [(root / f"s{s}", s, repeat, sticky, source[s], on, True) for s in seeds]
        started = perf_counter()
        rows = run_pipeline(specs)
        outcomes[on] = dict(seconds=perf_counter() - started, rows=rows)
    on, off = outcomes[True], outcomes[False]
    compared = ("batch_hash", "cells", "config_sha256", "seeds")
    equal = all(a[k] == b[k] for a, b in zip(on["rows"], off["rows"], strict=True) for k in compared)
    row = dict(seeds=list(seeds), repeat=repeat, sticky=sticky, bit_equal=equal,
               logging_first=logging_first, attempt=attempt.name, on_seconds=on["seconds"], off_seconds=off["seconds"],
               overhead=on["seconds"] / off["seconds"] - 1,
               train_overhead=sum(r["train_seconds"] for r in on["rows"]) / sum(r["train_seconds"] for r in off["rows"]) - 1)
    atomic_json(path, row)
    return row


def calibrate(root):
    source = {seed: source_weights(seed, True) for seed in (*CAL_SEEDS, 104)}
    for sticky in DYNAMICS:
        run_pipeline([(root / f"p{sticky}/warmup/r{r}", 104, r, sticky, source[104], True, True)
                      for r in range(CAL_GROUPS)])
    pairs = {sticky: [] for sticky in DYNAMICS}
    for i, seed in enumerate(CAL_SEEDS):
        order = DYNAMICS if i % 2 == 0 else DYNAMICS[::-1]
        for sticky in order:
            logging_first = (i // 2 + DYNAMICS.index(sticky)) % 2 == 0
            job = root / f"p{sticky}/pair_s{seed}"
            seeds = CAL_SEEDS[i:] + CAL_SEEDS[:i]
            row = timing_pair(job, seeds, i, sticky, source, logging_first)
            pairs[sticky].append(row)
            print("CAL", sticky, seed, round(row["overhead"] * 100, 2), row["bit_equal"], flush=True)
    cells = []
    for sticky, regime_pairs in pairs.items():
        overhead = [p["overhead"] for p in regime_pairs]
        cells.append(dict(sticky=sticky, pairs=regime_pairs, mean=mean(overhead), median=median(overhead),
                          passed=all(p["bit_equal"] for p in regime_pairs)
                          and max(mean(overhead), median(overhead)) <= .05))
    result = dict(identity=identity(), passed=all(r["passed"] for r in cells), cells=cells)
    atomic_json(root / "summary.json", result)
    print("GATE", result["passed"], flush=True)


def summarize(rows):
    def effects(row):
        g = {k: v["gain"] for k, v in row["cells"].items()}
        full = g["fresh_full"] - g["aged_full"]
        head = g["fresh_head_only"] - g["aged_head_only"]
        return full, head, full - head

    index = {(r["seed"], r["repeat"], r["sticky"]): r for r in rows}
    out = {}
    for tag, (slot, probabilities) in {
            "changed_full": (0, (.25,)), "original_full": (0, (.10,)), "shift_interaction": (0, (.25, .10)),
            "changed_head": (1, (.25,)), "changed_body_increment": (2, (.25,))}.items():
        nested = [[sum((-1) ** i * effects(index[seed, repeat, p])[slot] for i, p in enumerate(probabilities))
                   for repeat in REPEATS] for seed in sources.SEEDS]
        values = [mean(v) for v in nested]
        m = mean(values)
        half = 2.570581835636314 * stdev(values) / math.sqrt(len(values))
        out[tag] = dict(mean=m, ci95=[m - half, m + half], per_history=values,
                        rms_repeat_sd=math.sqrt(mean(stdev(v) ** 2 for v in nested)), positive=sum(v > 0 for v in values))
    main = out["changed_full"]
    low, high = main["ci95"]
    verdict = ("deficit" if low > MARGIN and main["positive"] >= 5 and main["mean"] > main["rms_repeat_sd"] else
               "material_deficit_not_shown" if high < MARGIN else "uncertain")
    return dict(contrasts=out, verdict=verdict)


def science():
    gate = read(OUT / "calibration/summary.json")
    assert gate["identity"] == identity() and gate["passed"], "Actor-probe telemetry calibration is required"
    weights = {seed: source_weights(seed, False) for seed in sources.SEEDS}
    paired = []
    for sticky in DYNAMICS:
        specs = [(OUT / "science" / f"s{s}/r{r}/p{sticky}", s, r, sticky, weights[s], True, False)
                 for s in sources.SEEDS for r in REPEATS]
        paired.append(run_pipeline(specs))
        print("SCIENCE", sticky, len(paired[-1]), flush=True)
    for a, b in zip(*paired, strict=True):
        assert all(a[k] == b[k] for k in ("train_actions", "eval_actions", "seeds", "order_seed", "seed", "repeat"))
    rows = [r for group in paired for r in group]
    result = summarize(rows)
    atomic_json(OUT / "summary.json", dict(identity=identity(), gate_sha256=digest(OUT / "calibration/summary.json"),
                                           rows=rows, **result))
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "science"))
    args = parser.parse_args()
    cpus = probe_cpus()
    if cpus:
        if os.name != "nt" or len(cpus) != 2 or len(set(cpus)) != 2 or any(cpu not in range(64) for cpu in cpus):
            parser.error("THESIS_ACTOR_PROBE_CPUS requires two distinct Windows CPU indices")
        pin_thread(cpus[0])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    manifest = OUT / "dependency_manifest.json"
    if manifest.exists():
        assert read(manifest) == identity()
    else:
        atomic_json(manifest, identity())
    if args.phase == "calibrate":
        calibrate(OUT / "calibration")
    else:
        science()


if __name__ == "__main__":
    main()
