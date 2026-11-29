"""Cross both cue maps with both archived representation histories."""

import argparse
import io
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import torch

from causal_trainability.telemetry import code_revision, config_hash, record_artifact
from scripts import sprint07_cue_reversal_live as archive

age, cue, runner, reversal = archive.age, archive.cue, archive.runner, archive.reversal
read, digest, atomic_json, fingerprint = age.read, age.digest, age.atomic_json, age.fingerprint
OUT = age.ROOT / "runs/causal-trainability/sprint07_cue_history_cross_v1"
PROTOCOL = age.ROOT / "notes/sprint07_cue_history_cross.md"
GOALS, SEEDS, TECH, REPEATS = reversal.GOALS, reversal.SEEDS, reversal.TECH, reversal.REPEATS
HISTORIES = age.SOURCES


@lru_cache(maxsize=1)
def contract():
    deps = (PROTOCOL, __file__, archive.__file__, reversal.__file__, age.__file__, cue.__file__,
            cue.fixed.__file__, cue.targets.__file__, runner.__file__, archive.PUBLISHED / "manifest.json")
    return dict(files={Path(p).name: digest(p) for p in deps}, revision=code_revision(),
                histories=list(HISTORIES), maps=list(GOALS), seeds=list(SEEDS), repeats=list(REPEATS), margin=.02)


def archived(seed, repeat, technical):
    root = reversal.OUT
    if technical:
        gate_path = root / "calibration/summary.json"
        manifest = read(archive.PUBLISHED / "manifest.json")
        assert digest(gate_path) == manifest["files"]["calibration.json"]
        gate = read(gate_path)
        assert gate["passed"] and age.passes(gate["samples"])
        phase = "a" if TECH.index(seed) == repeat else "b"
        folder, row = age.source_path(root / "calibration" / gate["attempt"] / f"r{repeat}" / phase / f"s{seed}")
        assert row["identity"] == gate["identity"] and row["logging"]
    else:
        folder, row = age.source_path(root / "science" / f"s{seed}" / f"r{repeat}")
        assert row == archive.archive()[1][seed, repeat]
    path = folder / "inputs.pt"
    assert digest(path) == row["inputs_sha256"]
    return path, row


def verify(folder, row, heldout, theta0, head):
    assert row["identity"] == contract() and config_hash(row["config"]) == row["config_sha256"]
    if not row["logging"]:
        return
    cfg = row["config"]
    index = folder / "artifacts.jsonl"
    assert digest(index) == row["index_sha256"]
    files = {x["path"]: x["sha256"] for x in map(json.loads, index.read_text(encoding="utf-8").splitlines())}
    assert all(digest(folder / name) == sha for name, sha in files.items())
    assert {runner.SNAPSHOTS, "theta0.pt", "telemetry/actor_probe.jsonl"} <= files.keys()
    trace = list(map(json.loads, (folder / "telemetry/actor_probe.jsonl").read_text(encoding="utf-8").splitlines()))
    data = memoryview((folder / runner.SNAPSHOTS).read_bytes())
    agent = cue.fixed.initialize(folder, cfg, theta0, head, row["order"])
    for goal in GOALS:
        for history in HISTORIES:
            name = f"{goal}_{history}"
            length = int.from_bytes(data[:8], "little")
            assert 0 < length <= len(data) - 8
            snapshots = torch.load(io.BytesIO(data[8:8 + length]), weights_only=True, map_location="cpu")
            data = data[8 + length:]
            assert set(snapshots) == {f"{name}_u{point}" for point in cue.POINTS}
            items = [line for line in trace if line["run_id"] == name]
            assert tuple(line["update"] for line in items) == cue.POINTS
            assert all({k for k, layer in line["layers"].items() if "adam_step" in layer} == {"conv", "fc"}
                       for line in items[1:])
            cell = row["cells"][goal][history]
            for point in cue.POINTS:
                snap = snapshots[f"{name}_u{point}"]
                assert len(snap["optimizer"]["state"]) == (4 if point else 0)
                agent.model.load_state_dict(snap["model"])
                batch = heldout[goal]
                score = dict(cue.score(agent.model, batch["obs"], False), loss=runner.evaluate(agent.model, batch, cfg))
                assert reversal.orient(score, goal) == cell["scores"][str(point)]
            assert fingerprint({k: snap[k] for k in ("model", "optimizer")}) == cell["state"]
    assert not data and len(trace) == len(GOALS) * len(HISTORIES) * len(cue.POINTS)


def experiment(job, seed, repeat, logging, technical):
    source = {reversal.SOURCE_GOAL[g]: archive.source(seed, g, technical) for g in GOALS}
    path, prior = archived(seed, repeat, technical)
    shas = {h: source[h][1]["final_sha256"] for h in HISTORIES}
    assert shas == prior["source_sha256"]
    inputs = torch.load(path, weights_only=True, map_location="cpu")
    theta0 = inputs["theta0"]
    assert all(fingerprint(theta0) == fingerprint(source[h][0]["theta0"]) for h in HISTORIES)
    cfg, seeds, order = (prior[k] for k in ("config", "seeds", "order"))
    stream = {GOALS[0]: inputs["batches"], GOALS[1]: [reversal.reverse(b, cfg) for b in inputs["batches"]]}
    hashes = {g: [fingerprint(b) for b in stream[g]] for g in GOALS}
    assert hashes == prior["batch_hashes"]
    heldout = {g: stream[g][-1] for g in GOALS}
    head = cue.fixed.heads(theta0, seed)["initial"]
    expected = dict(seed=seed, repeat=repeat, logging=logging, technical=technical, source_sha256=shas,
                    inputs=str(path.relative_to(age.ROOT).as_posix()), inputs_sha256=prior["inputs_sha256"],
                    batch_hashes=hashes, order=order, seeds=seeds, config=cfg, config_sha256=config_hash(cfg))
    if (job / "done.json").exists():
        folder, row = age.source_path(job)
        assert all(row[k] == v for k, v in expected.items())
        verify(folder, row, heldout, theta0, head)
        return row

    folder = job / f"attempt_{len(list(job.glob('attempt_*'))):03d}"
    folder.mkdir(parents=True)
    rng = torch.get_rng_state().clone()
    start = perf_counter()
    log = cue.fixed.Logger(folder, cfg) if logging else None
    cells = {}
    for goal in GOALS:
        cells[goal] = {}
        for history in HISTORIES:
            cell = cue.cell("visible", folder, cfg, source[history][0]["model"], head, stream[goal], seeds, order,
                            age.NamedLogger(log, f"{goal}_{history}") if log else None)
            cell["scores"] = {p: reversal.orient(v, goal) for p, v in cell["scores"].items()}
            fresh = prior["cells"][goal]["fresh"]
            assert cell["generator"] == fresh["generator"] and cell["scores"]["0"] == fresh["scores"]["0"]
            if history == reversal.SOURCE_GOAL[goal]:
                assert cell == prior["cells"][goal]["aged"]
            cells[goal][history] = cell
    if log:
        torch.save(theta0, folder / "theta0.pt")
        record_artifact(folder, folder / "theta0.pt", "theta0")
        log.close()
    seconds = perf_counter() - start
    assert torch.equal(torch.get_rng_state(), rng)
    assert {g: [fingerprint(b) for b in stream[g]] for g in GOALS} == hashes
    row = dict(**expected, identity=contract(), cells=cells, seconds=seconds,
               fresh={g: prior["cells"][g]["fresh"]["scores"] for g in GOALS},
               index_sha256=digest(folder / "artifacts.jsonl") if logging else None)
    verify(folder, row, heldout, theta0, head)
    atomic_json(folder / "result.json", row)
    atomic_json(job / "done.json", dict(attempt=folder.name, sha256=digest(folder / "result.json")))
    print("CROSS", seed, repeat, technical, round(seconds, 2), flush=True)
    return row


def calibrate(pool):
    root = OUT / "calibration"
    trial = root / f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    age.launch(pool, [(trial / "warm" / f"s{s}", s, 0, b, True) for s, b in zip(TECH, (True, False), strict=True)], experiment)
    samples = []
    for r in REPEATS:
        flags = (not r, bool(r))
        a, b = (age.launch(pool, [(trial / f"r{r}" / phase / f"s{s}", s, r, on, True)
                                 for s, on in zip(TECH, mask, strict=True)], experiment)
                for phase, mask in (("a", flags), ("b", flags[::-1])))
        keys = ("seed", "repeat", "source_sha256", "batch_hashes", "cells", "fresh", "order")
        samples.extend(age.timing(x,y,keys) for x,y in zip(a,b,strict=True))
    passed = age.passes(samples)
    atomic_json(root / "summary.json", dict(identity=contract(), attempt=trial.name, samples=samples, passed=passed))
    print("GATE", passed, [round(100 * (r["on"] / r["off"] - 1), 2) for r in samples], flush=True)
    return passed


def summarize(rows):
    by = {(q["seed"], q["repeat"]): q for q in rows}
    assert len(rows) == len(by) == len(SEEDS) * len(REPEATS)

    def gain(case, goal, history):
        scores = case["fresh"][goal] if history == "fresh" else case["cells"][goal][history]["scores"]
        return scores["32"]["interaction"] - scores["0"]["interaction"]

    def effect(weights):
        samples = [[sum(w * gain(by[s, r],g,h) for w,g,h in weights) for r in REPEATS] for s in SEEDS]
        return cue.fixed.baseline.interval(samples)

    direct, reverse = [[(1,g,"useful"),(-1,g,"native")] for g in GOALS]
    return dict(history_effect={g: effect(w) for g,w in zip(GOALS,(direct,reverse),strict=True)},
                history_main=effect([(w/2,g,h) for w,g,h in direct+reverse]),
                history_by_map=effect(direct+[(-w,g,h) for w,g,h in reverse]),
                deficits={g:{h:effect([(1,g,"fresh"),(-1,g,h)]) for h in HISTORIES} for g in GOALS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "science"))
    args = parser.parse_args()
    runner.worker_init()
    manifest = OUT / "dependency_manifest.json"
    if not manifest.exists():
        atomic_json(manifest, contract())
    assert read(manifest) == contract()
    with ProcessPoolExecutor(max_workers=2, initializer=runner.worker_init) as pool:
        if args.phase == "calibrate":
            if not calibrate(pool):
                raise SystemExit(1)
            return
        gate_path = OUT / "calibration/summary.json"
        gate = read(gate_path)
        assert gate["identity"] == contract() and gate["passed"] and age.passes(gate["samples"])
        tasks = [(OUT / "science" / f"s{s}/r{r}", s, r, True, False) for r in REPEATS for s in SEEDS]
        rows = age.launch(pool, tasks, experiment)
        result = summarize(rows)
        atomic_json(OUT / "summary.json", dict(identity=contract(), gate_sha256=digest(gate_path), rows=rows, **result))
        print("RESULT", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
