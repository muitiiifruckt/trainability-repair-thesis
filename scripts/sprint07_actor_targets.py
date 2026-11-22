"""Cross policy learning and evaluation objectives on identical Breakout transitions."""
import argparse
import hashlib
import io
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean, median, stdev

import torch

from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import ROOT, code_revision, config_hash
from scripts import sprint07_actor_stream as runner
from scripts.sprint07_actor_first_step import value_model
from scripts.sprint07_start_policy_rule import SEEDS
from scripts.sprint07_transfer import read


OUT = ROOT / "runs/causal-trainability/sprint07_actor_targets_v4"
PROTOCOL = ROOT / "notes/sprint07_actor_targets.md"
ARCHIVE = ROOT / "runs/causal-trainability/sprint07_actor_stream_v2"
EXPORT = ROOT / "research/results/sprint07-actor-stream"
GOALS = ("native", "left")
STICKY = .25
REPEATS = (0, 1, 2)


@lru_cache(maxsize=1)
def archive_rows():
    manifest = read(EXPORT / "manifest.json")
    for filename in ("summary.json", "calibration_v2.json", "dependency_manifest.json"):
        assert digest(EXPORT / filename) == manifest["files"][filename]
    assert digest(ARCHIVE / "calibration/summary.json") == manifest["files"]["calibration_v2.json"]
    result = read(EXPORT / "summary.json")
    return {(r["seed"], r["repeat"]): r for r in result["rows"] if r["sticky"] == STICKY}


@lru_cache(maxsize=1)
def identity():
    assert len(archive_rows()) == 18
    return dict(script_sha256=digest(__file__), runner_sha256=digest(runner.__file__), protocol_sha256=digest(PROTOCOL),
                archive_manifest_sha256=digest(EXPORT / "manifest.json"), revision=code_revision(), sticky=STICKY,
                goals=list(GOALS), repeats=list(REPEATS), seeds=list(SEEDS))


def checked_file(path, expected):
    payload = path.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == expected
    return payload


def archive(seed, repeat, calibration):
    if calibration:
        root = ARCHIVE / "calibration" / f"p{STICKY}/r{repeat}"
        job = root / read(root / "timing.json")["attempt"] / "1" / f"s{seed}"
    else:
        job = ARCHIVE / "science" / f"p{STICKY}/s{seed}/r{repeat}"
    seal = read(job / "done.json")
    folder = job / seal["attempt"]
    row = json.loads(checked_file(folder / "result.json", seal["sha256"]))
    assert (row["seed"], row["repeat"], row["sticky"], row["logging"]) == (seed, repeat, STICKY, True)
    if not calibration:
        assert row == archive_rows()[seed, repeat]
    entries = {entry["path"]: entry["sha256"] for entry in map(json.loads,
                    checked_file(folder / "artifacts.jsonl", row["artifacts_sha256"]).splitlines())}
    data = checked_file(folder / "inputs.pt", entries["inputs.pt"])
    batches = torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")
    assert row["batch_hash"] == [fingerprint(b) for b in (*batches["train"], batches["evaluation"])]
    return folder, row, batches, entries


def zero_gae(rewards, dones, shape, cfg):
    rewards, dones = (x.reshape(shape) for x in (rewards, dones))
    out = torch.empty_like(rewards)
    future = torch.zeros_like(rewards[0])
    factor = cfg["gamma"] * cfg["gae_lambda"]
    for i in range(len(rewards) - 1, -1, -1):
        future = rewards[i] + factor * (1 - dones[i]) * future
        out[i] = future
    return out.flatten()


def relabel(batch, cfg):
    assert cfg["game"] == "breakout" and not batch["values"].any()
    shape = batch["shape"]
    paddle = batch["obs"][:, 0, 9].reshape((*shape, 10))
    tail = batch["next_obs"][:, 0, 9]
    assert (paddle.sum(-1) == 1).all() and (tail.sum(-1) == 1).all()
    after = torch.cat((paddle[1:], tail[None]), dim=0)
    left = after[..., :3].any(-1).flatten()
    alive = batch["dones"] == 0
    rewards = (left & alive).to(batch["raw_rewards"].dtype)
    native = zero_gae(batch["raw_rewards"], batch["dones"], shape, cfg)
    assert torch.equal(native, batch["advantages"])
    new = zero_gae(rewards, batch["dones"], shape, cfg)
    assert new.var() > 1e-8 and not torch.equal(new, native)
    entered = left & alive & ~paddle[..., :3].any(-1).flatten()
    exited = ~left & alive & paddle[..., :3].any(-1).flatten()
    stats = dict(transitions=len(rewards), native_rewards=float(batch["raw_rewards"].sum()),
                 left_rewards=int(rewards.sum()), entered=int(entered.sum()), exited=int(exited.sum()),
                 advantage_correlation=float(torch.corrcoef(torch.stack((native, new)))[0, 1]))
    return dict(batch, raw_rewards=rewards, rewards=rewards, advantages=new, returns=new), stats


def group(job, seed, repeat, sticky, source, logging, calibration, sink):
    weights, _, sha = source
    if (job / "done.json").exists():
        return sink.submit(runner.saved, job, (seed, repeat, sticky, sha, logging))
    folder = job / f"attempt_{len(list(job.glob('attempt_*'))):03d}"
    folder.mkdir(parents=True, exist_ok=False)
    _, prior, data, entries = archive(seed, repeat, calibration)
    assert prior["source_sha256"] == sha
    raw_batches = (*data["train"], data["evaluation"])
    cfg, ev_cfg = [dict(c, reward_goal="left_after_action_if_alive") for c in prior["configs"]]
    transformed = [relabel(b, ev_cfg if i == len(raw_batches) - 1 else cfg) for i, b in enumerate(raw_batches)]
    batches, support = zip(*transformed, strict=True)
    train, evaluation = batches[:-1], batches[-1]
    hashes = [fingerprint(b) for b in batches]
    rng = torch.get_rng_state().clone()
    logger = runner.PackedLogger(folder, cfg) if logging else None
    cells = {name: runner.cell(name, cfg, folder, weights, train, evaluation, prior["order_seed"], logger)
             for name in runner.base.MODES}
    assert len({r["scores"]["0"]["loss"] for r in cells.values()}) == 1
    assert all(cells[k]["generator"] == prior["cells"][k]["generator"] for k in cells)
    assert hashes == [fingerprint(b) for b in batches] and torch.equal(rng, torch.get_rng_state())
    assert prior["batch_hash"] == [fingerprint(b) for b in raw_batches]
    row = dict(seed=seed, repeat=repeat, sticky=sticky, source_sha256=sha, logging=logging, seeds=prior["seeds"],
               order_seed=prior["order_seed"], configs=[cfg, ev_cfg], config_sha256=[config_hash(cfg), config_hash(ev_cfg)],
               batch_hash=hashes, original_batch_hash=prior["batch_hash"], train_actions=prior["train_actions"],
               eval_actions=prior["eval_actions"], original_inputs_sha256=entries["inputs.pt"],
               target_hashes=[fingerprint(b["advantages"]) for b in batches], support=list(support), cells=cells)
    targets = [{k: b[k] for k in ("raw_rewards", "advantages")} for b in batches]
    return sink.submit(runner.finish, folder, job, logger, targets, row)


def calibrate():
    root = OUT / "calibration"
    pairs = []
    with ProcessPoolExecutor(max_workers=2, initializer=runner.worker_init) as pool:
        warmup = root / "warmup"
        warm_attempt = warmup / f"attempt_{len(list(warmup.glob('attempt_*'))):03d}"
        for flag in (True, False):
            stage = warm_attempt / str(int(flag))
            tasks = [(stage / f"s{s}", s, 0, STICKY) for s in (100, 101)]
            runner.run_concurrent(pool, stage, tasks, flag, True, run_group=group)
        for repeat in (0, 1):
            folder = root / f"r{repeat}"
            seal = folder / "timing.json"
            if seal.exists():
                pairs.append(read(seal))
                continue
            attempt = folder / f"attempt_{len(list(folder.glob('attempt_*'))):03d}"
            results = []
            orders = ((True, False), (False, True)) if repeat == 0 else ((False, True), (True, False))
            for i, flags in enumerate(orders):
                stage = attempt / str(i)
                tasks = [(stage / f"s{s}", s, repeat, STICKY) for s in (100, 101, 102, 103)]
                results.append(runner.run_concurrent(pool, stage, tasks, flags, True, run_group=group))
            a, b = results
            fields = (*runner.BITWISE_KEYS, "target_hashes", "support", "original_inputs_sha256")
            equal = all(x[k] == y[k] for x, y in zip(a["rows"], b["rows"], strict=True) for k in fields)
            samples = []
            for i, flag in enumerate(orders[0]):
                on, off = (a, b) if flag else (b, a)
                t_on, t_off = (outcome["worker_seconds"][i] for outcome in (on, off))
                samples.append(dict(slot=i, on=t_on, off=t_off, overhead=t_on / t_off - 1))
            row = dict(attempt=attempt.name, bit_equal=equal, samples=samples, first_flags=list(orders[0]),
                       round_wall=[x["seconds"] for x in results])
            pairs.append(row)
            atomic_json(seal, row)
            print("CAL", repeat, [round(100 * x["overhead"], 2) for x in samples], equal, flush=True)
    times = timing_values(pairs)
    passed = all(x["bit_equal"] for x in pairs) and max(mean(times), median(times)) <= .05
    atomic_json(root / "summary.json", dict(identity=identity(), pairs=pairs, passed=passed, mean=mean(times), median=median(times)))
    print("GATE", passed, flush=True)
    return passed


def timing_values(pairs):
    assert len(pairs) == 2 and all([r["slot"] for r in p["samples"]] == [0, 1] for p in pairs)
    return [x["on"] / x["off"] - 1 for p in pairs for x in p["samples"]]


def crossed(row):
    seed, repeat = row["seed"], row["repeat"]
    folder, prior, inputs, entries = archive(seed, repeat, False)
    cfg, ev_cfg = prior["configs"]
    original = inputs["evaluation"]
    altered, support = relabel(original, ev_cfg)
    assert row["support"][-1] == support
    assert fingerprint(altered["advantages"]) == row["target_hashes"][-1]
    job = OUT / "science" / f"s{seed}/r{repeat}"
    replacement = job / read(job / "done.json")["attempt"]
    assert runner.saved(job, (seed, repeat, STICKY, row["source_sha256"], True)) == row
    snapshots = {"native": checked_file(folder / runner.SNAPSHOTS, entries[runner.SNAPSHOTS]),
                 "left": (replacement / runner.SNAPSHOTS).read_bytes()}
    values = {}
    for train_goal, blob in snapshots.items():
        values[train_goal] = {}
        expected_cells = prior["cells"] if train_goal == "native" else row["cells"]
        for arm, bundles in runner.load_bundles(blob):
            scores = {}
            for point in (0, 32):
                model = value_model(cfg, bundles[f"{arm}_u{point}"]["model"])
                scores[str(point)] = {goal: runner.evaluate(model, b, ev_cfg)
                                      for goal, b in zip(GOALS, (original, altered), strict=True)}
                assert scores[str(point)][train_goal] == expected_cells[arm]["scores"][str(point)]
            values[train_goal][arm] = scores
    for arm in runner.base.MODES:
        assert values["native"][arm]["0"] == values["left"][arm]["0"]
    return dict(seed=seed, repeat=repeat, support=row["support"], outcomes=values,
                archive_inputs_sha256=row["original_inputs_sha256"], result_sha256=read(job / "done.json")["sha256"])


def summarize(rows):
    index = {(r["seed"], r["repeat"]): r for r in rows}
    assert len(index) == 18

    def gain(row, train, eval_goal, arm, metric):
        points = row["outcomes"][train][arm]
        return points["0"][eval_goal][metric] - points["32"][eval_goal][metric]

    def paired(fn):
        blocks = [[fn(index[s, r]) for r in REPEATS] for s in SEEDS]
        values = [mean(x) for x in blocks]
        center = mean(values)
        half = 2.570581835636314 * stdev(values) / math.sqrt(len(values))
        return dict(mean=center, ci95=[center - half, center + half], per_history=values,
                    positive=sum(x > 0 for x in values), rms_repeat_sd=math.sqrt(mean(stdev(x)**2 for x in blocks)))

    def differences(row, train, eval_goal, metric):
        g = {a: gain(row, train, eval_goal, a, metric) for a in runner.base.MODES}
        full = g["fresh_full"] - g["aged_full"]
        head = g["fresh_head_only"] - g["aged_head_only"]
        return full, head, full - head

    comparisons = {}
    for metric in ("loss", "unclipped_loss"):
        for train in GOALS:
            for eval_goal in GOALS:
                for i, tag in enumerate(("full", "head", "body_increment")):
                    comparisons[f"{metric}_{train}_{eval_goal}_{tag}"] = paired(
                        lambda r: differences(r, train, eval_goal, metric)[i])
        for i, tag in enumerate(("full", "head", "body_increment")):
            comparisons[f"{metric}_changed_minus_native_{tag}"] = paired(
                lambda r: differences(r, "left", "left", metric)[i] - differences(r, "native", "native", metric)[i])
    tradeoff = {f"{arm}_{eval_goal}": paired(lambda r:
                   gain(r, "left", eval_goal, arm, "loss") - gain(r, "native", eval_goal, arm, "loss"))
                for arm in ("fresh_full", "aged_full") for eval_goal in GOALS}
    primary = comparisons["loss_left_left_full"]
    lo, hi = primary["ci95"]
    verdict = ("deficit" if lo > runner.MARGIN and primary["positive"] >= 5 and primary["mean"] > primary["rms_repeat_sd"] else
               "material_deficit_not_shown" if hi < runner.MARGIN else "uncertain")
    return dict(contrasts=comparisons, tradeoff=tradeoff, verdict=verdict)


def science():
    path = OUT / "calibration/summary.json"
    gate = read(path)
    assert gate["identity"] == identity() and gate["passed"]
    ratios = timing_values(gate["pairs"])
    assert all(p["bit_equal"] for p in gate["pairs"]) and max(mean(ratios), median(ratios)) <= .05
    root = OUT / "science"
    barrier = root / f"queue_{len(list(root.glob('queue_*'))):03d}"
    tasks = [(root / f"s{s}/r{r}", s, r, STICKY) for s in SEEDS for r in REPEATS]
    with ProcessPoolExecutor(max_workers=2, initializer=runner.worker_init) as pool:
        rows = runner.run_concurrent(pool, barrier, tasks, True, False, run_group=group)["rows"]
    print("SCIENCE", len(rows), "blocks; rescoring both goals", flush=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rescored = [crossed(r) for r in rows]
    result = summarize(rescored)
    atomic_json(OUT / "summary.json", dict(identity=identity(), gate_sha256=digest(path), rows=rescored, **result))
    print("RESULT", result["verdict"], result["contrasts"]["loss_left_left_full"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "science"))
    args = parser.parse_args()
    path = OUT / "dependency_manifest.json"
    if path.exists():
        assert read(path) == identity()
    else:
        atomic_json(path, identity())
    if args.phase == "calibrate":
        if not calibrate():
            raise SystemExit(1)
    else:
        science()


if __name__ == "__main__":
    main()
