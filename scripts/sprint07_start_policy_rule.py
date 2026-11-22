"""Evaluate a frozen actor-reset rule on six new PPO histories."""
import argparse
import json
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import torch

from causal_trainability.deficit import shift_spec
from causal_trainability.ppo_minatar import evaluate, seed_of
from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import ROOT, code_revision
from scripts import sprint07_shift_comparison as actions
from scripts import sprint07_transfer as sticky
from scripts.sprint07_transfer import ARMS, BRANCH_STEPS, SOURCE_STEPS, read

OUT = ROOT / "runs/causal-trainability/sprint07_start_policy_rule_v1"
PROTOCOL = ROOT / "notes/sprint07_start_policy_rule.md"
SEEDS = tuple(range(200, 206))
CONDITIONS = ("sticky", "actions")
STRATEGIES = ("rule", "always_keep", "always_reset", "shift_label")


@lru_cache(maxsize=1)
def identity():
    return dict(script_sha256=digest(Path(__file__)), protocol_sha256=digest(PROTOCOL),
                sticky=sticky.identity(), actions=actions.identity(), gates=[sticky.gate(), actions.gate()])


def select(before, after):
    if not all(math.isfinite(x) and x >= 0 for x in (before, after)):
        raise ValueError("Invalid probe returns for Breakout")
    return "reset" if after < .5 * before else "keep"


def job_folder(seed, condition, arm, repeat):
    root = OUT / "science" / f"s{seed}"
    return root / ("source" if condition == "source" else f"{condition}/{arm}_{repeat}")


def sealed(seed, condition, arm, repeat):
    folder = job_folder(seed, condition, arm, repeat)
    seal = read(folder / "done.json")
    assert seal["identity"] == identity()
    out = folder / seal["attempt"]
    assert digest(out / "result.json") == seal["result_sha256"]
    engine = actions if condition == "actions" else sticky
    row = engine.verify(out)
    assert (row["seed"], row["arm"], row["repeat"]) == (seed, arm, repeat)
    assert row["logging"] and row["steps"] == (SOURCE_STEPS if condition == "source" else BRANCH_STEPS)
    if condition != "source":
        assert "auc" in row and row["config"]["sticky_action_prob"] == (.25 if condition == "sticky" else .1)
    return out, row


def probe(seed):
    parent, source = sealed(seed, "source", "source", 0)
    path = OUT / "probes" / f"s{seed}.json"
    if path.exists():
        record = read(path)
        assert record["identity"] == identity() and record["source_sha256"] == source["final_sha256"]
        assert record["choices"] == {c: select(record["values"]["source"], record["values"][c]) for c in CONDITIONS}
        return record
    started = perf_counter()
    weights = torch.load(parent / "final.pt", weights_only=True, map_location="cpu")
    learner, _ = sticky.make_learner(parent, seed, 0, "keep", BRANCH_STEPS, weights)
    seeds = [seed_of("s07-policy-rule-probe-env", seed, i) for i in range(30)]
    policy_seed = seed_of("s07-policy-rule-probe-policy", seed)
    configs = dict(source=dict(learner.cfg, sticky_action_prob=.10), sticky=dict(learner.cfg),
                   actions=dict(learner.cfg, sticky_action_prob=.10, shift=shift_spec(learner.cfg, "actions", 1)))
    initial = fingerprint(sticky.state(learner))
    global_rng = torch.get_rng_state().clone()
    values = {name: evaluate(learner.model, cfg, seeds, torch.Generator().manual_seed(policy_seed))
              for name, cfg in configs.items()}
    assert fingerprint(sticky.state(learner)) == initial and torch.equal(global_rng, torch.get_rng_state())
    record = dict(identity=identity(), seed=seed, source_sha256=source["final_sha256"], values=values,
                  choices={c: select(values["source"], values[c]) for c in CONDITIONS},
                  environment_seeds=seeds, policy_seed=policy_seed, configs=configs,
                  seconds=perf_counter() - started, episodes=90)
    atomic_json(path, record)
    print("PROBE", seed, flush=True)
    return record


def registered_probe(seed):
    registry = read(OUT / "probe_manifest.json")
    assert registry["identity"] == identity()
    assert digest(OUT / "probes" / f"s{seed}.json") == registry["sha256"][str(seed)]
    return probe(seed)


def worker(seed, condition, arm, repeat):
    current = identity()
    assert seed in SEEDS and repeat in (0, 1)
    folder = job_folder(seed, condition, arm, repeat)
    if (folder / "done.json").exists():
        sealed(seed, condition, arm, repeat)
        return
    dest = folder / f"attempt_{len(list(folder.glob('attempt_*'))):03d}"
    if condition == "source":
        assert arm == "source" and repeat == 0
        sticky.run(dest, seed, repeat, arm, SOURCE_STEPS, scientific=True)
        sticky.verify(dest)
    else:
        assert arm in ARMS
        record = registered_probe(seed)
        parent, source = sealed(seed, "source", "source", 0)
        assert source["final_sha256"] == record["source_sha256"]
        weights = torch.load(parent / "final.pt", weights_only=True, map_location="cpu")
        engine = actions if condition == "actions" else sticky
        engine.run(dest, seed, repeat, arm, BRANCH_STEPS, source=weights, origin=source["final_sha256"], scientific=True)
        engine.verify(dest)
    atomic_json(folder / "done.json",
                dict(attempt=dest.name, result_sha256=digest(dest / "result.json"), identity=current))
    print("DONE", seed, condition, arm, repeat, flush=True)


def contrast(values):
    assert len(values) == len(SEEDS)
    m = mean(values)
    half = 2.570581835636314 * stdev(values) / math.sqrt(len(values))
    return dict(mean=m, ci95=[m - half, m + half], per_history=values)


def summarize():
    records, hypotheses, scores = [], [], {s: [] for s in STRATEGIES}
    for seed in SEEDS:
        record = registered_probe(seed)
        hypotheses.append(dict(seed=seed, source_sha256=record["source_sha256"], values=record["values"],
                               choices=record["choices"], seconds=record["seconds"], episodes=record["episodes"],
                               sha256=digest(OUT / "probes" / f"s{seed}.json")))
        results = {s: [] for s in STRATEGIES}
        for repeat in (0, 1):
            by_arm = {}
            for condition in CONDITIONS:
                rows = {}
                for arm in ARMS:
                    path, row = sealed(seed, condition, arm, repeat)
                    assert row["source_sha256"] == record["source_sha256"]
                    rows[arm] = {k: row[k] for k in ("auc", "windows", "initial", "seeds", "config", "evaluation")}
                    rows[arm]["result_sha256"] = digest(path / "result.json")
                    if arm in by_arm:
                        prior = by_arm[arm]
                        assert all(prior[k] == row[k] for k in ("initial", "seeds"))
                        assert row["config"] == dict(prior["config"], sticky_action_prob=.10,
                                                     shift=row["config"]["shift"])
                    else:
                        by_arm[arm] = row
                keep, reset = rows["keep"], rows["reset"]
                assert keep["seeds"] == reset["seeds"]
                for key in ("obs_sha256", "non_actor_sha256", "rng_sha256"):
                    assert keep["initial"][key] == reset["initial"][key]
                choices = dict(rule=record["choices"][condition], always_keep="keep", always_reset="reset",
                               shift_label="reset" if condition == "actions" else "keep")
                for strategy, arm in choices.items():
                    results[strategy].append(rows[arm]["auc"])
                records.append(dict(seed=seed, condition=condition, repeat=repeat, choices=choices, arms=rows))
        for strategy, vals in results.items():
            assert len(vals) == 4
            scores[strategy].append(mean(vals))
    effects = {s: contrast([a - b for a, b in zip(scores["rule"], scores[s])]) for s in STRATEGIES[1:]}
    constants = [effects[s]["ci95"] for s in ("always_keep", "always_reset")]
    verdict = ("beats_both_constant_rules" if all(low > .1 for low, _ in constants) else
               "joint_practical_advantage_not_shown" if any(high < .1 for _, high in constants) else "uncertain")
    disagreements = [(r["seed"], c) for r in hypotheses for c in CONDITIONS
                     if r["choices"][c] != ("reset" if c == "actions" else "keep")]
    summary = dict(identity=identity(), revision=code_revision(), probes=hypotheses, records=records,
                   means={s: mean(xs) for s, xs in scores.items()}, effects=effects,
                   shift_label_disagreements=disagreements, verdict=verdict)
    atomic_json(OUT / "summary.json", summary)
    print(json.dumps(dict(means=summary["means"], effects=effects, verdict=verdict,
                          shift_label_disagreements=disagreements)), flush=True)


def queue():
    manifest = OUT / "dependency_manifest.json"
    contract = dict(identity=identity(), seeds=list(SEEDS), repeats=[0, 1], conditions=list(CONDITIONS),
                    arms=list(ARMS), source_steps=SOURCE_STEPS, branch_steps=BRANCH_STEPS)
    if manifest.exists():
        assert read(manifest) == contract
    else:
        atomic_json(manifest, contract)

    def launch(spec):
        if (OUT / "STOP").exists():
            return
        seed, condition, arm, repeat = spec
        if (job_folder(seed, condition, arm, repeat) / "done.json").exists():
            sealed(seed, condition, arm, repeat)
            return
        print("START", seed, condition, arm, repeat, flush=True)
        subprocess.run([sys.executable, "-m", "scripts.sprint07_start_policy_rule", "worker",
                        "--seed", str(seed), "--condition", condition, "--arm", arm, "--repeat", str(repeat)],
                       cwd=ROOT, check=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(launch, [(seed, "source", "source", 0) for seed in SEEDS]))
        if not (OUT / "STOP").exists():
            probe_manifest = OUT / "probe_manifest.json"
            if probe_manifest.exists():
                for seed in SEEDS:
                    registered_probe(seed)
            else:
                for seed in SEEDS:
                    probe(seed)
                atomic_json(probe_manifest, dict(identity=identity(),
                    sha256={str(seed): digest(OUT / "probes" / f"s{seed}.json") for seed in SEEDS}))
            list(pool.map(launch, [(s, c, a, r) for s in SEEDS for c in CONDITIONS for r in (0, 1) for a in ARMS]))
    if not (OUT / "STOP").exists():
        summarize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("queue", "worker", "summarize"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--condition", choices=("source", *CONDITIONS))
    parser.add_argument("--arm", choices=("source", *ARMS))
    parser.add_argument("--repeat", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    assert not code_revision()["dirty_causal_trainability"]
    if args.mode == "worker":
        worker(args.seed, args.condition, args.arm, args.repeat)
    else:
        {"queue": queue, "summarize": summarize}[args.mode]()


if __name__ == "__main__":
    main()
