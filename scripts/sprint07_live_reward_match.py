"""Compare reward adaptation with matched initial logits and the original raw actor."""
import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from statistics import mean, median, stdev

import torch

from causal_trainability import hybrids
from causal_trainability.behavior_match import MatchedPolicy
from causal_trainability.ppo_minatar import ActorCritic
from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import ROOT, code_revision
from scripts import sprint07_actor_stream as runner
from scripts import sprint07_live_reward as live
from scripts.sprint07_transfer import read


OUT = ROOT / "runs/causal-trainability/sprint07_live_reward_match_v1"
PRIOR = ROOT / "research/results/sprint07-live-reward"
PROTOCOL = ROOT / "notes/sprint07_live_reward_match.md"
MARGIN = .01


@lru_cache(maxsize=1)
def prior_summary():
    manifest = read(PRIOR / "manifest.json")
    assert all(digest(PRIOR / k) == v for k, v in manifest["files"].items())
    assert digest(live.OUT / "summary.json") == manifest["files"]["summary.json"]
    return read(PRIOR / "summary.json")


@lru_cache(maxsize=1)
def contract():
    prior_summary()
    return dict(script_sha256=digest(__file__), protocol_sha256=digest(PROTOCOL), live_sha256=digest(live.__file__),
                archive_sha256=digest(PRIOR / "manifest.json"), runner_sha256=digest(runner.__file__),
                revision=code_revision(), seeds=list(live.SEEDS), repeats=list(live.REPEATS), steps=live.STEPS)


def wrapped(model):
    zero = {f"actor.{k}": torch.zeros_like(v) for k, v in model.actor.state_dict().items()}
    return MatchedPolicy(model, zero, "matched")


def initializer(folder, seed, repeat, arm, weights, cfg):
    assert arm == "matched"
    agent, seeds = live.initial_learner(folder, seed, repeat, "keep", weights, cfg)
    raw_actor = agent.model.actor.state_dict()
    assert all(torch.equal(v, weights["model"][f"actor.{k}"]) for k, v in raw_actor.items())
    agent.model = wrapped(agent.model)
    optimizer_slots = {id(p) for group in agent.optimizer.param_groups for p in group["params"]}
    assert optimizer_slots == {id(p) for p in agent.model.parameters() if p.requires_grad}
    return agent, seeds


def verify_anchors(folder, row):
    initial = hybrids.load(folder, "age0.00")
    end = torch.load(folder / "final.pt", weights_only=True, map_location="cpu")
    anchor = {k: v for k, v in initial["model"].items() if k.startswith(("anchor.", "reset_actor."))}
    assert anchor and all(torch.equal(v, end["model"][k]) for k, v in anchor.items())
    assert all(torch.equal(v, initial["model"]["core."+k.removeprefix("anchor.")])
               for k, v in anchor.items() if k.startswith("anchor."))
    assert all(not v.any() for k, v in anchor.items() if k.startswith("reset_actor."))
    assert len(end["optimizer"]["state"]) == len([k for k in initial["model"] if k.startswith("core.")])
    assert fingerprint(initial["rollout"]) == row["first_rollout"]
    return fingerprint(anchor)


def group(job, seed, repeat, sticky, source, logging, cal, sink, *, steps=live.STEPS):
    if (job / "done.json").exists():
        seal = read(job / "done.json")
        folder = job / seal["attempt"]
        assert digest(folder / "result.json") == seal["sha256"]
        row = live.verify(folder, contract())
        assert verify_anchors(folder, row) == seal["anchor"]
    else:
        folder = job / f"attempt_{len(list(job.glob('attempt_*'))):03d}"
        row = live.run(folder, seed, repeat, sticky, source, "matched", logging, cal, steps,
                       initializer=initializer, contract=contract())
        atomic_json(job / "done.json", dict(attempt=folder.name, sha256=digest(folder / "result.json"),
                                          anchor=verify_anchors(folder, row)))
        if not cal:
            print("MATCHED", seed, repeat, flush=True)
    assert tuple(row[k] for k in ("seed", "repeat", "steps", "logging", "source_sha256")) == (seed, repeat, steps, logging, source[2])
    return sink.submit(dict, row, result_sha256=digest(folder / "result.json"))


def probe():
    weights, cfg, sha = runner.base.source_weights(100, True)
    cfg = dict(cfg, sticky_action_prob=.25, total_steps=4096)
    reset, a = live.initial_learner(OUT / "first_probe", 100, 0, "actor", weights, cfg)
    matched, b = initializer(OUT / "first_probe", 100, 0, "matched", weights, cfg)
    assert a == b
    x, y = reset.rollout(), matched.rollout()
    assert fingerprint(x) == fingerprint(y)
    assert torch.equal(reset.generator.get_state(), matched.generator.get_state())
    atomic_json(OUT / "first_probe.json", dict(identity=contract(), passed=True, source_sha256=sha,
                                              rollout=fingerprint(x), seeds=a, transitions=len(x["actions"])))


def ratios(pairs):
    assert len(pairs) == 2 and all(tuple(v["slot"] for v in x["samples"]) == (0, 1) for x in pairs)
    return [r["on"]/r["off"] - 1 for x in pairs for r in x["samples"]]


def calibrate():
    probe()
    root = OUT / "calibration"
    pairs = []
    with ProcessPoolExecutor(max_workers=2, initializer=runner.worker_init) as pool:
        warm = root / "warm" / f"a{len(list((root/'warm').glob('a*')))}"
        specs = [(warm / f"s{s}", s, 9, .25) for s in (100, 101)]
        runner.run_concurrent(pool, warm, specs, (True, False), True, run_group=partial(group, steps=4096))
        for repeat in (0, 1):
            folder = root / f"p{repeat}"
            sealed = folder / "timing.json"
            if sealed.exists():
                pairs.append(read(sealed))
                continue
            attempt = folder / f"attempt_{len(list(folder.glob('attempt_*'))):03d}"
            results = []
            flags = ((True, False), (False, True)) if repeat == 0 else ((False, True), (True, False))
            for i, log in enumerate(flags):
                stage = attempt / f"block{i}"
                specs = [(stage / f"s{s}", s, repeat, .25) for s in (100, 101)]
                results.append(runner.run_concurrent(pool, stage, specs, log, True, run_group=group)["rows"])
            fields = ("initial", "seeds", "first_rollout", "first_rng", "last_rollout", "learner", "raw_sha256", "episode_curve")
            equal = all(a[k] == b[k] for a, b in zip(*results, strict=True) for k in fields)
            samples = []
            for slot in range(2):
                pairs_on_off = {outcome[slot]["logging"]: outcome[slot]["seconds"] for outcome in results}
                samples.append(dict(slot=slot, on=pairs_on_off[True], off=pairs_on_off[False],
                                    overhead=pairs_on_off[True] / pairs_on_off[False] - 1))
            row = dict(attempt=attempt.name, bit_equal=equal, samples=samples)
            pairs.append(row)
            atomic_json(sealed, row)
            print("CAL", repeat, [round(100*s["overhead"], 2) for s in samples], equal, flush=True)
    times = ratios(pairs)
    passed = all(r["bit_equal"] for r in pairs) and max(mean(times), median(times)) <= .05
    atomic_json(root / "summary.json", dict(identity=contract(), pairs=pairs, mean=mean(times), median=median(times), passed=passed))
    print("GATE", passed, flush=True)
    return passed


def gradients(checkpoint, matched):
    cfg = checkpoint["config"]
    with torch.random.fork_rng(devices=[]):
        core = ActorCritic(cfg)
    model = wrapped(core) if matched else core
    model.load_state_dict(checkpoint["model"])
    batch = checkpoint["rollout"]
    g = torch.Generator()
    g.set_state(checkpoint["generator"])
    n = len(batch["actions"]) // cfg["num_minibatches"]
    idx = torch.randperm(len(batch["actions"]), generator=g)[:n]
    logits, values = model(batch["obs"][idx])
    assert not logits.any() and not values.any()
    adv = batch["advantages"][idx]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    logp = logits.log_softmax(-1).gather(1, batch["actions"][idx, None]).flatten()
    ratio = (logp - batch["logprobs"][idx]).exp()
    assert torch.equal(ratio, torch.ones_like(ratio))
    loss = torch.maximum(-adv*ratio, -adv*ratio.clamp(1-cfg["clip"], 1+cfg["clip"])).mean()
    layers = {k: v for k, v in model.layers().items() if k in ("conv", "fc", "actor")}
    params = [p for layer in layers.values() for p in layer]
    diffs = dict(zip(params, torch.autograd.grad(loss, params), strict=True))
    norms = {name: math.sqrt(sum(float(diffs[p].square().sum()) for p in group)) for name, group in layers.items()}
    actor = fingerprint([diffs[p] for p in layers["actor"]])
    return dict(norms=norms, actor_sha256=actor, order_sha256=fingerprint(idx))


def start(folder, row):
    sealed = read(folder / "done.json")
    attempt = folder / sealed["attempt"]
    assert digest(attempt / "result.json") == sealed["sha256"] == row["result_sha256"]
    checkpoint = hybrids.load(attempt, "age0.00")
    assert row["first_rollout"] == fingerprint(checkpoint["rollout"])
    return checkpoint


def contrast(values):
    assert len(values) == len(live.SEEDS)
    center = mean(values)
    half = 2.570581835636314*stdev(values)/math.sqrt(len(values))
    return dict(mean=center, ci95=[center-half, center+half], per_history=values)


def summarize(rows):
    baselines = {(x["seed"], x["repeat"], x["arm"]): x for x in prior_summary()["rows"]}
    index = {(r["seed"], r["repeat"]): r for r in rows}
    assert len(index) == 12
    checks = []
    for s in live.SEEDS:
        for rep in live.REPEATS:
            key = (s, rep)
            actor, keep = (baselines[s, rep, arm] for arm in ("actor", "keep"))
            match = index[key]
            assert all(actor[k] == match[k] for k in ("seeds", "source_sha256", "first_rollout", "first_rng"))
            assert match["config"] == dict(actor["config"], run_name="matched")
            assert match["initial"]["body"] == actor["initial"]["body"] == keep["initial"]["body"]
            assert all(match["initial"][k] == actor["initial"][k] for k in ("optimizer", "obs", "rng"))
            assert live.compact_eval(match["evaluation"]["before"]) == actor["evaluation"]["before"]
            path = f"science/s{s}/r{rep}"
            m0 = start(OUT / path, match)
            r0 = start(live.OUT / path / "actor", actor)
            k0 = start(live.OUT / path / "keep", keep)
            assert all(torch.equal(v, m0["model"][f"core.{k}"]) for k, v in k0["model"].items())
            mr, ar = gradients(m0, True), gradients(r0, False)
            assert mr["order_sha256"] == ar["order_sha256"] and mr["actor_sha256"] == ar["actor_sha256"]
            assert ar["norms"]["conv"] == ar["norms"]["fc"] == 0
            checks.append(dict(seed=s, repeat=rep, same_first_rollout=True, actor=ar, matched=mr,
                               actor_result_sha256=actor["result_sha256"], keep_result_sha256=keep["result_sha256"],
                               matched_result_sha256=match["result_sha256"], anchor=read(OUT / path / "done.json")["anchor"],
                               auc={"keep": keep["auc"], "actor": actor["auc"], "matched": match["auc"]}))
    effects = {}
    for baseline in ("actor", "keep"):
        values = [mean(index[s, r]["auc"]-baselines[s, r, baseline]["auc"] for r in live.REPEATS) for s in live.SEEDS]
        effects[f"matched_minus_{baseline}"] = contrast(values)
    lo, hi = effects["matched_minus_actor"]["ci95"]
    verdict = "equivalent" if lo > -MARGIN and hi < MARGIN else "inferior" if hi < -MARGIN else "uncertain"
    return dict(effects=effects, equivalence=verdict, benefit_vs_keep=effects["matched_minus_keep"]["ci95"][0] > MARGIN,
                checks=checks)


def science():
    gate_path, probe_path = OUT / "calibration/summary.json", OUT / "first_probe.json"
    gate, first = read(gate_path), read(probe_path)
    assert gate["passed"] and gate["identity"] == first["identity"] == contract() and first["passed"]
    times = ratios(gate["pairs"])
    assert max(mean(times), median(times)) <= .05 and all(r["bit_equal"] for r in gate["pairs"])
    root = OUT / "science"
    queue = root / f"queue_{len(list(root.glob('queue_*'))):03d}"
    tasks = [(root / f"s{s}/r{r}", s, r, .25) for s in live.SEEDS for r in live.REPEATS]
    with ProcessPoolExecutor(max_workers=2, initializer=runner.worker_init) as pool:
        rows = runner.run_concurrent(pool, queue, tasks, True, False, run_group=group)["rows"]
    result = summarize(rows)
    fields = ("seed", "repeat", "auc", "windows", "source_sha256", "config", "seeds", "initial", "first_rollout",
              "first_rng", "final_sha256", "raw_sha256", "artifact_sha256", "checkpoint_sha256", "result_sha256", "seconds")
    compact = [{**{k: r[k] for k in fields}, "evaluation": {t: live.compact_eval(v) for t, v in r["evaluation"].items()}}
               for r in rows]
    atomic_json(OUT / "summary.json", dict(identity=contract(), gate_sha256=digest(gate_path), probe_sha256=digest(probe_path),
                                           rows=compact, **result))
    print("RESULT", json.dumps({k: result[k] for k in ("effects", "equivalence", "benefit_vs_keep")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "science"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    path = OUT / "dependency_manifest.json"
    if path.exists():
        assert read(path) == contract()
    else:
        atomic_json(path, contract())
    if args.phase == "calibrate":
        if not calibrate():
            raise SystemExit(1)
    else:
        science()


if __name__ == "__main__":
    main()
