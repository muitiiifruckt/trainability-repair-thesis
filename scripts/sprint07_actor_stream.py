"""Isolate actor trainability on a sequence of common train batches."""
import argparse
import hashlib
import io
import json
import math
import os
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean, median, stdev
from time import perf_counter, sleep, time

import torch

from causal_trainability.ppo_minatar import seed_of
from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import ROOT, code_revision, config_hash, record_artifact
from scripts import sprint07_actor_only as base
from scripts.sprint07_start_policy_rule import SEEDS
from scripts.sprint07_transfer import read


OUT = ROOT / "runs/causal-trainability/sprint07_actor_stream_v2"
PROTOCOL = ROOT / "notes/sprint07_actor_stream.md"
POINTS = (0, 8, 16, 32)
BLOCKS = 4
CORES = ((8, 6), (10, 4))
MARGIN = .001
BITWISE_KEYS = ("batch_hash", "train_actions", "eval_actions", "cells", "seeds", "order_seed", "source_sha256")
SNAPSHOTS = "snapshots/actor_states.bin"


@lru_cache(maxsize=1)
def identity():
    return dict(script_sha256=digest(__file__), protocol_sha256=digest(PROTOCOL), shared_sha256=digest(base.__file__),
                revision=code_revision(), points=list(POINTS), blocks=BLOCKS, cores=[list(c) for c in CORES],
                seeds=list(SEEDS), modes=list(base.MODES), dynamics=list(base.DYNAMICS), repeats=list(base.REPEATS))


@torch.no_grad()
def evaluate(model, batch, cfg):
    adv = batch["advantages"]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    logits = torch.cat([model(obs)[0] for obs in batch["obs"].split(1024)])
    log_probs = logits.log_softmax(-1)
    along_actions = log_probs.gather(1, batch["actions"][:, None]).squeeze(1)
    ratio = (along_actions - batch["logprobs"]).exp()
    clip = cfg["clip"]
    loss = -adv * ratio
    clipped = -adv * ratio.clamp(1 - clip, 1 + clip)
    return dict(loss=float(torch.maximum(loss, clipped).mean()), unclipped_loss=float(loss.mean()),
                kl_uniform=float((-math.log(cfg["num_actions"]) - log_probs.mean(-1)).mean()),
                clip_active=float((clipped > loss).float().mean()))


class PackedLogger(base.Logger):
    def __init__(self, folder, cfg):
        super().__init__(folder, cfg, points=POINTS)
        self.stream = (folder / SNAPSHOTS).open("wb")
        self.frozen = {}
        self.snapshot_sha256 = hashlib.sha256()
        self.snapshot_bytes = 0

    def capture(self, name, update, agent):
        snapshot = super().capture(name, update, agent)
        if update == 0:
            self.frozen[name] = {k: snapshot["model"][k] for k, p in agent.model.named_parameters() if not p.requires_grad}
        else:
            for k, tensor in self.frozen[name].items():
                assert torch.equal(tensor, snapshot["model"][k])
                snapshot["model"][k] = tensor
        return snapshot

    def save_bundle(self, name, bundle):
        buffer = io.BytesIO()
        torch.save(bundle, buffer)
        payload = buffer.getbuffer()
        frame = struct.pack("<Q", payload.nbytes)
        self.stream.write(frame)
        self.stream.write(payload)
        self.snapshot_sha256.update(frame)
        self.snapshot_sha256.update(payload)
        self.snapshot_bytes += len(frame) + payload.nbytes

    def close(self):
        try:
            super().close()
        finally:
            self.stream.close()
        assert (self.folder / SNAPSHOTS).stat().st_size == self.snapshot_bytes
        row = dict(path=SNAPSHOTS, kind="snapshot_bundle", bytes=self.snapshot_bytes,
                   sha256=self.snapshot_sha256.hexdigest(), time=time())
        with (self.folder / "artifacts.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")


def load_bundles(blob):
    offset = 0
    for name in base.MODES:
        size, = struct.unpack_from("<Q", blob, offset)
        offset += 8
        assert 0 < size <= len(blob) - offset
        with io.BytesIO(memoryview(blob)[offset:offset+size]) as stream:
            bundle = torch.load(stream, weights_only=True, map_location="cpu")
        yield name, bundle
        offset += size
    assert offset == len(blob)


def cell(name, cfg, folder, weights, train, heldout, order_seed, logger):
    body, mode = name.split("_", 1)
    agent = base.learner(cfg, folder, weights["model" if body == "aged" else "theta0"])
    assert not agent.optimizer.state and not agent.model.actor.weight.any() and not agent.model.actor.bias.any()
    for key, param in agent.model.named_parameters():
        param.requires_grad_(key.startswith("actor.") or (mode == "full" and not key.startswith("critic.")))
    frozen = {k: p.detach().clone() for k, p in agent.model.named_parameters() if not p.requires_grad}
    agent.generator.manual_seed(order_seed)
    scores = {0: evaluate(agent.model, heldout, cfg)}
    grads = []
    updates = 0

    def callback(*_):
        nonlocal updates
        updates += 1
        if updates <= 2:
            grads.append({k: math.sqrt(sum(float(p.grad.detach().square().sum()) for p in ps if p.grad is not None))
                          for k, ps in agent.model.layers().items()})
        if logger is not None and updates in POINTS:
            logger.log(name, updates, agent)

    if logger is not None:
        logger.log(name, 0, agent)
    hook = agent.optimizer.register_step_post_hook(callback)
    train_metrics = []
    for batch in train:
        train_metrics.append(agent.learn(batch))
        if updates in POINTS:
            scores[updates] = evaluate(agent.model, heldout, cfg)
    hook.remove()
    assert updates == POINTS[-1] and tuple(scores) == POINTS
    assert grads[0]["conv"] == grads[0]["fc"] == 0
    assert all(torch.equal(p, frozen[k]) and p not in agent.optimizer.state
               for k, p in agent.model.named_parameters() if k in frozen)
    assert all(math.isfinite(x) for point in scores.values() for x in point.values())
    state = dict(model=agent.model.state_dict(), optimizer=agent.optimizer.state_dict())
    return dict(scores={str(k): v for k, v in scores.items()}, first_gradients=grads, training=train_metrics,
                state=fingerprint(state), generator=fingerprint(agent.generator.get_state()))


def verify(folder):
    row = read(folder / "result.json")
    index = folder / "artifacts.jsonl"
    assert digest(index) == row["artifacts_sha256"]
    assert row["config_sha256"] == [config_hash(c) for c in row["configs"]]
    packed = None
    for line in index.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if entry["path"] == SNAPSHOTS:
            packed = (folder / SNAPSHOTS).read_bytes()
            assert hashlib.sha256(packed).hexdigest() == entry["sha256"]
        else:
            assert digest(folder / entry["path"]) == entry["sha256"]
    if row["logging"]:
        assert packed is not None
        log = (folder / "telemetry/actor_probe.jsonl").read_text(encoding="utf-8").splitlines()
        rows = [json.loads(s) for s in log]
        for name, snapshots in load_bundles(packed):
            kept = [r for r in rows if r["run_id"] == name]
            assert tuple(r["update"] for r in kept) == POINTS
            assert all(set(r["layers"]) == {"conv", "fc", "actor", "critic"} for r in kept)
            assert set(snapshots) == {f"{name}_u{k}" for k in POINTS}
            final = snapshots[f"{name}_u{POINTS[-1]}"]
            assert row["cells"][name]["state"] == fingerprint({k: final[k] for k in ("model", "optimizer")})
    return row


def finish(folder, job, logger, inputs, row):
    if logger is not None:
        logger.close()
    torch.save(inputs, folder / "inputs.pt")
    record_artifact(folder, folder / "inputs.pt", "common_stream_and_theta0")
    row["artifacts_sha256"] = digest(folder / "artifacts.jsonl")
    atomic_json(folder / "result.json", row)
    result = verify(folder)
    atomic_json(job / "done.json", dict(attempt=folder.name, sha256=digest(folder / "result.json")))
    return result


def saved(job, expected):
    seal = read(job / "done.json")
    folder = job / seal["attempt"]
    assert digest(folder / "result.json") == seal["sha256"]
    verified = verify(folder)
    assert tuple(verified[k] for k in ("seed", "repeat", "sticky", "source_sha256", "logging")) == expected
    return verified


def group(job, seed, repeat, sticky, source, logging, calibration, sink):
    if (job / "done.json").exists():
        return sink.submit(saved, job, (seed, repeat, sticky, source[2], logging))
    folder = job / f"attempt_{len(list(job.glob('attempt_*'))):03d}"
    folder.mkdir(parents=True, exist_ok=False)
    weights, source_cfg, sha = source
    cfg = dict(source_cfg, sticky_action_prob=sticky, num_steps=256, total_steps=2048,
               update_epochs=2, vf_coef=0., ent_coef=0.)
    evaluation_cfg = dict(cfg, num_steps=1024, total_steps=8192)
    namespace = ("s07-actor-stream", "calibration" if calibration else "science", seed, repeat)
    seeds = [{k: seed_of(*namespace, split, k) for k in ("environment", "policy")} for split in range(BLOCKS + 1)]
    assert all(len({s[k] for s in seeds}) == len(seeds) for k in ("environment", "policy"))
    order = seed_of(*namespace, "order")
    rng = torch.get_rng_state().clone()
    train = [base.collect(cfg, folder, weights["theta0"], s) for s in seeds[:-1]]
    heldout = base.collect(evaluation_cfg, folder, weights["theta0"], seeds[-1])
    hashes = [fingerprint(x) for x in (*train, heldout)]
    assert len(set(hashes)) == len(hashes)
    logger = PackedLogger(folder, cfg) if logging else None
    cells = {name: cell(name, cfg, folder, weights, train, heldout, order, logger) for name in base.MODES}
    assert len({r["scores"]["0"]["loss"] for r in cells.values()}) == len({r["generator"] for r in cells.values()}) == 1
    assert all(r["scores"]["0"]["clip_active"] == 0 for r in cells.values())
    assert hashes == [fingerprint(x) for x in (*train, heldout)] and torch.equal(rng, torch.get_rng_state())
    row = dict(seed=seed, repeat=repeat, sticky=sticky, source_sha256=sha, logging=logging, seeds=seeds, order_seed=order,
               configs=[cfg, evaluation_cfg], config_sha256=[config_hash(cfg), config_hash(evaluation_cfg)],
               batch_hash=hashes, train_actions=[fingerprint(b["actions"]) for b in train],
               eval_actions=fingerprint(heldout["actions"]), cells=cells)
    return sink.submit(finish, folder, job, logger, dict(train=train, evaluation=heldout, theta0=weights["theta0"]), row)


def worker_init():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def run_block(slot, barrier, tasks, logging, cal, run_group=group):
    if sys.platform == "win32":
        os.environ["THESIS_ACTOR_PROBE_CPUS"] = ",".join(map(str, CORES[slot]))
        base.pin_thread(CORES[slot][0])
    weights = {s: base.source_weights(s, cal) for s in sorted({t[1] for t in tasks})}
    def ready(i):
        return barrier / f"ready{i}.json"
    atomic_json(ready(slot), dict(slot=slot))
    deadline = perf_counter() + 90
    while not all(ready(i).exists() for i in range(len(CORES))):
        if perf_counter() > deadline:
            raise TimeoutError("The other worker did not reach the start barrier")
        sleep(.01)
    started = perf_counter()
    rows = []
    with base.background_executor() as sink:
        pending = None
        for folder, seed, repeat, sticky in tasks:
            handle = run_group(folder, seed, repeat, sticky, weights[seed], logging, cal, sink)
            if pending is not None:
                rows.append(pending.result())
            pending = handle
        if pending is not None:
            rows.append(pending.result())
    return dict(start=started, end=perf_counter(), rows=rows)


def run_concurrent(pool, root, tasks, logging, cal, run_group=group):
    flags = (logging,) * len(CORES) if isinstance(logging, bool) else logging
    jobs = [pool.submit(run_block, i, root, tasks[i::len(CORES)], flag, cal, run_group)
            for i, flag in enumerate(flags)]
    outcomes = [job.result() for job in jobs]
    return dict(seconds=max(x["end"] for x in outcomes) - min(x["start"] for x in outcomes),
                worker_seconds=[x["end"] - x["start"] for x in outcomes], rows=[r for x in outcomes for r in x["rows"]])


def calibrate(basepath):
    cells = {}
    with ProcessPoolExecutor(max_workers=2, initializer=worker_init) as pool:
        warm = basepath / "warm" / f"a{len(list((basepath / 'warm').glob('a*')))}"
        run_concurrent(pool, warm, [(warm / f"s{s}", s, 9, .10) for s in (100, 101)], True, True)
        for sticky in base.DYNAMICS:
            pairs = []
            for repeat in (0, 1):
                path = basepath / f"p{sticky}/r{repeat}"
                seal = path / "timing.json"
                if seal.exists():
                    pairs.append(read(seal))
                    continue
                attempt = path / f"attempt_{len(list(path.glob('attempt_*'))):03d}"
                results = {}
                for flag in ((True, False) if repeat == 0 else (False, True)):
                    root = attempt / str(int(flag))
                    tasks = [(root / f"s{s}", s, repeat, sticky) for s in (100, 101, 102, 103)]
                    results[flag] = run_concurrent(pool, root, tasks, flag, True)
                on, off = results[True], results[False]
                equal = all(a[k] == b[k] for a, b in zip(on["rows"], off["rows"], strict=True) for k in BITWISE_KEYS)
                row = dict(repeat=repeat, attempt=attempt.name, on=on["seconds"], off=off["seconds"], bit_equal=equal,
                           per_worker_on=on["worker_seconds"], per_worker_off=off["worker_seconds"],
                           overhead=on["seconds"] / off["seconds"] - 1)
                atomic_json(seal, row)
                pairs.append(row)
                print("CAL", sticky, repeat, round(100 * row["overhead"], 2), equal, flush=True)
            ratios = [x["overhead"] for x in pairs]
            cells[str(sticky)] = dict(pairs=pairs, mean=mean(ratios), median=median(ratios),
                                      passed=all(p["bit_equal"] for p in pairs) and max(mean(ratios), median(ratios)) <= .05)
    passed = all(c["passed"] for c in cells.values())
    atomic_json(basepath / "summary.json", dict(identity=identity(), cells=cells, passed=passed))
    print("GATE", passed, flush=True)
    return passed


def summarize(rows):
    index = {(r["seed"], r["repeat"], r["sticky"]): r for r in rows}
    assert len(index) == len(SEEDS) * len(base.REPEATS) * len(base.DYNAMICS)
    for s in SEEDS:
        for r in base.REPEATS:
            a, b = (index[s, r, p] for p in base.DYNAMICS)
            assert all(a[k] == b[k] for k in ("train_actions", "eval_actions", "seeds", "order_seed", "source_sha256"))

    def gain(row, arm, point, metric):
        scores = row["cells"][arm]["scores"]
        return scores["0"][metric] - scores[str(point)][metric]

    def contrasts(row, point, metric):
        d = {k: gain(row, k, point, metric) for k in base.MODES}
        full = d["fresh_full"] - d["aged_full"]
        head = d["fresh_head_only"] - d["aged_head_only"]
        return full, head, full - head

    results = {}
    for metric in ("loss", "unclipped_loss"):
        for point in POINTS[1:]:
            for mode, probabilities in (("changed", (.25,)), ("original", (.10,)), ("difference", (.25, .10))):
                for slot, partition in enumerate(("full", "head", "body_increment")):
                    rows_by_seed = [[sum((-1)**i * contrasts(index[s, r, p], point, metric)[slot]
                                         for i, p in enumerate(probabilities)) for r in base.REPEATS] for s in SEEDS]
                    per_history = [mean(v) for v in rows_by_seed]
                    m = mean(per_history)
                    half = 2.570581835636314 * stdev(per_history) / math.sqrt(len(per_history))
                    results[f"{metric}_{point}_{mode}_{partition}"] = dict(mean=m, ci95=[m-half, m+half],
                        rms_repeat_sd=math.sqrt(mean(stdev(v)**2 for v in rows_by_seed)), per_history=per_history,
                        positive=sum(v > 0 for v in per_history))
    primary = results["loss_32_changed_full"]
    low, high = primary["ci95"]
    verdict = ("deficit" if low > MARGIN and primary["positive"] >= 5 and primary["mean"] > primary["rms_repeat_sd"] else
               "material_deficit_not_shown" if high < MARGIN else "uncertain")
    return dict(contrasts=results, verdict=verdict)


def science():
    path = OUT / "calibration/summary.json"
    gate = read(path)
    assert gate["passed"] and gate["identity"] == identity()
    for p in base.DYNAMICS:
        pairs = gate["cells"][str(p)]["pairs"]
        ratios = [x["on"] / x["off"] - 1 for x in pairs]
        assert len(pairs) == 2 and all(r["bit_equal"] for r in pairs) and max(mean(ratios), median(ratios)) <= .05
    rows = []
    with ProcessPoolExecutor(max_workers=2, initializer=worker_init) as pool:
        for p in base.DYNAMICS:
            root = OUT / "science" / f"p{p}"
            barrier = root / f"queue_{len(list(root.glob('queue_*'))):03d}"
            tasks = [(root / f"s{s}/r{r}", s, r, p) for s in SEEDS for r in base.REPEATS]
            rows.extend(run_concurrent(pool, barrier, tasks, True, False)["rows"])
            print("SCIENCE", p, len(rows), flush=True)
    result = summarize(rows)
    atomic_json(OUT / "summary.json", dict(identity=identity(), gate_sha256=digest(path), rows=rows, **result))
    print("RESULT", result["verdict"], result["contrasts"]["loss_32_changed_full"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "science"))
    args = parser.parse_args()
    manifest = OUT / "dependency_manifest.json"
    if manifest.exists():
        assert read(manifest) == identity()
    else:
        atomic_json(manifest, identity())
    if args.phase == "calibrate":
        if not calibrate(OUT / "calibration"):
            raise SystemExit(1)
    else:
        science()


if __name__ == "__main__":
    main()
