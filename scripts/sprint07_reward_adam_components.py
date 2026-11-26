"""Cross body and critic Adam slots on sealed matched-start PPO rollouts."""
import argparse
import io
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean, median
from time import perf_counter

import torch

from scripts import sprint07_reward_adam_matched as matched

live, runner = matched.live, matched.runner
read, digest, atomic_json = matched.read, matched.digest, matched.atomic_json
fingerprint, config_hash = matched.fingerprint, matched.config_hash
OUT = live.ROOT / "runs/causal-trainability/sprint07_reward_adam_components_v1"
PROTOCOL = live.ROOT / "notes/sprint07_reward_adam_components.md"
PUBLISHED = live.ROOT / "research/results/sprint07-reward-adam-matched"
ARMS = {"actor": (), "actor_body": ("conv", "fc"), "actor_critic": ("critic",), "all": ("conv", "fc", "critic")}
COUNTS = {"actor": 6, "actor_body": 2, "actor_critic": 4, "all": 0}
POINTS, CAL_REPEATS = (0, 16, 32, 64), (0, 1, 2, 3)
MARGIN = 0.001
LAYERS = {"conv", "fc", "actor", "critic", "anchors"}


@lru_cache(maxsize=1)
def archive():
    manifest = read(PUBLISHED / "manifest.json")
    for name, expected in manifest["files"].items():
        assert digest(PUBLISHED / name) in {expected, manifest["git_lf_files"][name]}
    assert digest(matched.OUT / "summary.json") == manifest["raw_summary_sha256"]
    summary = read(matched.OUT / "summary.json")
    forecast_path = matched.OUT / "forecast.json"
    gate_path = matched.OUT / "calibration/summary.json"
    assert digest(forecast_path) == summary["forecast_sha256"]
    assert digest(gate_path) == summary["gate_sha256"]
    forecast, gate = read(forecast_path), read(gate_path)
    assert summary["identity"] == forecast["identity"] == gate["identity"] and gate["passed"]
    assert set(gate["samples"]) == set(matched.ARMS) and all(matched.passes(x) for x in gate["samples"].values())
    by_branch = {(r["seed"],r["repeat"],r["arm"]): r for r in summary["rows"]}
    by_probe = {(r["seed"], p["repeat"]): p for r in forecast["records"] for p in r["probes"]}
    return by_branch, by_probe, gate["attempt"], summary["identity"]


@lru_cache(maxsize=1)
def contract():
    paths = dict(script=__file__, protocol=PROTOCOL, matched=matched.__file__, stream=runner.__file__,
                 logger=runner.base.__file__, archive=PUBLISHED / "manifest.json")
    return dict(files={k: digest(p) for k,p in paths.items()}, revision=matched.code_revision(),
                seeds=list(matched.SEEDS), repeats=list(matched.REPEATS), arms=list(ARMS), points=list(POINTS),
                calibration_repeats=list(CAL_REPEATS), margin=MARGIN)


def branch_input(job, seed, repeat, arm, technical):
    branches, _, _, identity = archive()
    seal = read(job / "done.json")
    folder = job / seal["attempt"]
    path = folder / "result.json"
    assert digest(path) == seal["sha256"]
    row = read(path)
    assert (row["seed"], row["repeat"], row["arm"], row["identity"]) == (seed, repeat, arm, identity)
    if not technical:
        assert seal["sha256"] == branches[seed,repeat,arm]["result_sha256"]
    assert digest(folder / "checkpoints.jsonl") == row["checkpoint_sha256"]
    cp = matched.hybrids.load(folder, "age0.00")
    assert fingerprint(cp["rollout"]) == row["first_rollout"]
    assert fingerprint(cp["optimizer"]) == row["initial"]["optimizer"]
    return cp, row, matched.hybrids.checkpoint_row(folder, "age0.00")["sha256"]


def forecast_input(seed, repeat):
    _, probes, _, identity = archive()
    folder = matched.OUT / "diagnostics" / f"s{seed}/r{repeat}"
    seal = read(folder / "done.json")
    folder = folder / seal["attempt"]
    result = folder / "result.json"
    assert digest(result) == seal["sha256"] == probes[seed,repeat]["result_sha256"]
    row = read(result)
    assert (row["seed"], row["repeat"], row["identity"]) == (seed, repeat, identity)
    path = folder / "checkpoints/forecast.pt"
    assert digest(path) == row["snapshot_sha256"]
    cp = torch.load(path, map_location="cpu", weights_only=False)
    assert fingerprint(cp["rollout"]) == row["rollout"]
    return cp, row, row["snapshot_sha256"]


def inputs(seed, repeat, technical):
    if technical:
        root = matched.OUT / "calibration" / archive()[2]
        records = [branch_input(root / f"actor/r{r}/0/s{seed}/actor", seed, r, "actor", True)
                   for r in range(4)]
        warm = branch_input(root / f"warm/s{seed}/keep", seed, 9, "keep", True)
        first, fourth = (0, 2) if repeat % 2 == 0 else (1, 3)
        chosen = [records[first], records[1-first], warm, records[fourth], records[5-fourth]]
    else:
        root = matched.OUT / "science"
        chosen = [branch_input(root / f"s{seed}/r{r}/actor", seed, r, "actor", False)
                  for r in (repeat, 1-repeat)]
        chosen += [forecast_input(seed, r) for r in (11-repeat, 12, 10+repeat)]
    start = chosen[0][0]
    cfg = start["config"]
    model = fingerprint(start["model"])
    cfg_keys = ("num_envs", "num_steps", "num_minibatches", "update_epochs", "game", "arch", "gamma", "gae_lambda",
                "clip", "ent_coef", "vf_coef", "max_grad_norm", "sticky_action_prob")
    batches, metadata = [], []
    for cp, row, sha in chosen:
        assert fingerprint(cp["model"]) == model
        assert all(cp["config"][k] == cfg[k] for k in cfg_keys)
        batch = cp["rollout"]
        assert len(batch["actions"]) == cfg["num_envs"]*cfg["num_steps"]
        assert torch.allclose(batch["logprobs"], torch.full_like(batch["logprobs"], -math.log(cfg["num_actions"])))
        batches.append(batch)
        metadata.append(dict(checkpoint_sha256=sha, rollout=fingerprint(batch), seeds=row["seeds"], repeat=row["repeat"]))
    assert len({x["rollout"] for x in metadata}) == len({x["seeds"]["environment"] for x in metadata}) == 5
    return start, batches[:4], batches[4], metadata


class Logger(runner.PackedLogger):
    def __init__(self, folder, cfg):
        super().__init__(folder, cfg)
        self.points = POINTS

    def write(self, name, update, snapshot, parameter_groups, gradients, adam_keys):
        # The frozen anchors have no optimizer slots.
        frozen = dict.fromkeys(parameter_groups["anchors"], -1)
        super().write(name, update, snapshot, parameter_groups, gradients, frozen | adam_keys)


@torch.no_grad()
def evaluate(model, batch, cfg):
    policy = runner.evaluate(model, batch, cfg)
    _, value = model(batch["obs"])
    return dict(**policy, value_loss=float(0.5*(value - batch["returns"]).square().mean()))


def cell(folder, seed, repeat, arm, source, start, batches, heldout, logger):
    cfg = start["config"]
    agent, _ = matched.initialize(folder, seed, repeat, "actor", source[0], cfg)
    assert fingerprint(agent.model.state_dict()) == fingerprint(start["model"])
    assert fingerprint(agent.optimizer.state_dict()) == fingerprint(start["optimizer"])
    agent.generator.set_state(start["generator"])
    for layer in ARMS[arm]:
        for param in agent.model.layers()[layer]:
            agent.optimizer.state.pop(param)
    slots = len(agent.optimizer.state)
    assert slots == COUNTS[arm]
    initial = fingerprint(live.state(agent))
    frozen = fingerprint({k:v for k,v in agent.model.state_dict().items() if not k.startswith("core.")})
    scores, training = {}, []
    stride = cfg["num_minibatches"]*cfg["update_epochs"]
    for i, batch in enumerate([None, *batches]):
        point = i*stride
        if batch is not None:
            training.append(agent.learn(batch))
        if point in POINTS:
            scores[str(point)] = evaluate(agent.model, heldout, cfg)
            if logger is not None:
                logger.log(arm, point, agent)
    assert tuple(map(int,scores)) == POINTS
    assert all(math.isfinite(x) for h in scores.values() for x in h.values())
    assert fingerprint({k:v for k,v in agent.model.state_dict().items() if not k.startswith("core.")}) == frozen
    return dict(scores=scores, training=training, initial=initial, slots=slots,
                model_optimizer=fingerprint({k:v for k,v in live.state(agent).items() if k != "generator"}),
                generator=fingerprint(agent.generator.get_state()), anchors=frozen)


def verify(folder, logging):
    row = read(folder / "result.json")
    assert row["identity"] == contract() and row["logging"] == logging
    assert row["config_sha256"] == config_hash(row["config"])
    assert digest(folder / "theta0.pt") == row["theta0_sha256"]
    if not logging:
        return row
    index = folder / "artifacts.jsonl"
    assert digest(index) == row["index_sha256"]
    paths = {x["path"]:x["sha256"] for x in map(json.loads,index.read_text(encoding="utf-8").splitlines())}
    assert all(digest(folder / p) == sha for p,sha in paths.items())
    path = "telemetry/actor_probe.jsonl"
    assert {path, runner.SNAPSHOTS, "runs_index.jsonl", "revision.json"} <= paths.keys()
    trace = list(map(json.loads,(folder/path).read_text(encoding="utf-8").splitlines()))
    payload = memoryview((folder / runner.SNAPSHOTS).read_bytes())
    for a in ARMS:
        size = int.from_bytes(payload[:8], "little")
        assert 0 < size <= len(payload)-8
        snapshots = torch.load(io.BytesIO(payload[8:8+size]), weights_only=True, map_location="cpu")
        payload = payload[8+size:]
        assert set(snapshots) == {f"{a}_u{i}" for i in POINTS}
        assert len(snapshots[f"{a}_u0"]["optimizer"]["state"]) == COUNTS[a]
        assert fingerprint({k:v for k,v in snapshots[f"{a}_u64"].items() if k in ("model","optimizer")}) == row["cells"][a]["model_optimizer"]
        rows = [r for r in trace if r["run_id"] == a]
        assert tuple(r["update"] for r in rows) == POINTS and all(set(r["layers"]) == LAYERS for r in rows)
        assert all({k for k,x in r["layers"].items() if "adam_step" in x} == LAYERS-{"anchors"} for r in rows[1:])
    assert not payload and len(trace) == len(ARMS)*len(POINTS)
    return row


def finish(job, folder, row):
    if row["logging"]:
        row["index_sha256"] = digest(folder/"artifacts.jsonl")
    path = folder / "result.json"
    atomic_json(path, row)
    verify(folder, row["logging"])
    atomic_json(job / "done.json", dict(attempt=folder.name, sha256=digest(path)))
    return dict(row, result_sha256=digest(path))


def group(job, seed, repeat, sticky, source, logging, technical, sink):
    assert sticky == matched.STICKY
    expected = dict(seed=seed, repeat=repeat, logging=logging, technical=technical, source_sha256=source[2])
    done = job / "done.json"
    if done.exists():
        seal = read(done)
        folder = job / seal["attempt"]
        assert digest(folder/"result.json") == seal["sha256"]
        row = verify(folder, logging)
        assert all(row[k] == v for k,v in expected.items())
        return sink.submit(dict,row,result_sha256=seal["sha256"])
    started = perf_counter()
    folder = job / f"attempt_{len(list(job.glob('attempt_*'))):03d}"
    folder.mkdir(parents=True)
    start, batches, holdout, metadata = inputs(seed, repeat, technical)
    assert fingerprint(start["theta0"]) == fingerprint(source[0]["theta0"])
    cfg = start["config"]
    torch.save(start["theta0"], folder/"theta0.pt")
    rng = torch.get_rng_state().clone()
    logger = Logger(folder, cfg) if logging else None
    cells = {a:cell(folder,seed,repeat,a,source,start,batches,holdout,logger) for a in ARMS}
    if logger is not None:
        logger.close()
    assert torch.equal(rng, torch.get_rng_state())
    assert [fingerprint(b) for b in [*batches,holdout]] == [x["rollout"] for x in metadata]
    assert all(c["scores"]["0"] == cells["actor"]["scores"]["0"] and c["generator"] == cells["actor"]["generator"]
               for c in cells.values())
    row = dict(**expected, identity=contract(),config=cfg,config_sha256=config_hash(cfg),inputs=metadata,cells=cells,
               theta0_sha256=digest(folder/"theta0.pt"),seconds=perf_counter()-started)
    return sink.submit(finish,job,folder,row)


def launch(pool, root, tasks, flags, tech):
    specs = [(root/f"s{s}/r{r}",s,r,matched.STICKY) for s,r in tasks]
    return runner.run_concurrent(pool,root,specs,flags,tech,run_group=group)["rows"]


def passes(samples):
    keys = [(s,r) for r in CAL_REPEATS for s in matched.TECH]
    if [(x["seed"],x["repeat"]) for x in samples] != keys:
        return False
    effects = [x["on"]/x["off"]-1 for x in samples]
    return all(x["bit_equal"] for x in samples) and max(mean(effects),median(effects)) <= .05


def calibrate(pool):
    root = OUT / "calibration"
    attempt = root / f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    launch(pool, attempt/"warm", [(s,0) for s in matched.TECH], (True,False), True)
    samples = []
    for repeat in CAL_REPEATS:
        flags = (repeat%2 == 0, repeat%2 == 1)
        tasks = [(s,repeat) for s in matched.TECH]
        a = launch(pool,attempt/f"r{repeat}/first",tasks,flags,True)
        b = launch(pool,attempt/f"r{repeat}/second",tasks,flags[::-1],True)
        for one,two in zip(a,b,strict=True):
            on,off = (one,two) if one["logging"] else (two,one)
            keys = ("seed","repeat","source_sha256","config_sha256","inputs","cells")
            samples.append(dict(seed=on["seed"],repeat=repeat,on=on["seconds"],off=off["seconds"],
                                bit_equal=all(on[k] == off[k] for k in keys)))
        print("CAL",repeat,[round(100*(x["on"]/x["off"]-1),2) for x in samples[-2:]],flush=True)
    result = passes(samples)
    atomic_json(root/"summary.json",dict(identity=contract(),attempt=attempt.name,samples=samples,passed=result))
    print("GATE", result, flush=True)
    return result


def gain(row, arm, metric):
    scores = row["cells"][arm]["scores"]
    return scores["0"][metric] - scores["64"][metric]


def summarize(rows):
    index = {(r["seed"],r["repeat"]):r for r in rows}
    assert len(rows) == len(index) == len(matched.SEEDS)*len(matched.REPEATS)
    branches = archive()[0]
    effects, records = {}, []
    for metric in ("loss","value_loss"):
        values = {a:[] for a in (*list(ARMS)[1:],"all_minus_body","all_minus_critic","interaction")}
        for s in matched.SEEDS:
            rr = [index[s,r] for r in matched.REPEATS]
            avg = {a:mean(gain(row,a,metric) for row in rr) for a in ARMS}
            for a in list(ARMS)[1:]:
                values[a].append(avg[a]-avg["actor"])
            values["all_minus_body"].append(avg["all"]-avg["actor_body"])
            values["all_minus_critic"].append(avg["all"]-avg["actor_critic"])
            values["interaction"].append(avg["all"]-avg["actor_body"]-avg["actor_critic"]+avg["actor"])
        effects[metric] = {a:matched.paired.contrast(v) for a,v in values.items()}
    for s in matched.SEEDS:
        rr = [index[s,r] for r in matched.REPEATS]
        candidates = [a for a in ARMS if all(gain(row,a,"loss")-gain(row,b,"loss") > MARGIN
                    for b in ARMS if a != b for row in rr)]
        assert len(candidates) <= 1
        live_delta = [branches[s,r,"all"]["auc"]-branches[s,r,"actor"]["auc"] for r in matched.REPEATS]
        records.append(dict(seed=s, action=candidates[0] if candidates else "actor", live_all_minus_actor=live_delta,
                            gains={a:[gain(row,a,"loss") for row in rr] for a in ARMS}))
    disagree = sum(r["action"] != "actor" for r in records)
    positive_example = next(r for r in records if r["seed"] == 203)
    assert all(x > .1 for x in positive_example["live_all_minus_actor"])
    return dict(effects=effects,records=records,disagreements=disagree,
                live_rule_supported=disagree>=4 and positive_example["action"]=="all")


def science(pool):
    gate_path = OUT / "calibration/summary.json"
    gate = read(gate_path)
    assert gate["identity"] == contract() and gate["passed"] and passes(gate["samples"])
    root = OUT / "science"
    tasks = [(s,r) for r in matched.REPEATS for s in matched.SEEDS]
    rows = launch(pool,root,tasks,True,False)
    result = summarize(rows)
    atomic_json(OUT/"summary.json",dict(identity=contract(),gate_sha256=digest(gate_path),rows=rows,**result))
    print("RESULT",json.dumps(result),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("calibrate","science"))
    args = parser.parse_args()
    runner.worker_init()
    path = OUT / "dependency_manifest.json"
    if path.exists():
        assert read(path) == contract()
    else:
        atomic_json(path,contract())
    with ProcessPoolExecutor(max_workers=2,initializer=runner.worker_init) as pool:
        if args.phase == "science":
            science(pool)
        elif not calibrate(pool):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
