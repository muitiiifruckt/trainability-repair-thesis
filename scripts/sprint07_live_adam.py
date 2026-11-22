"""Matched on-policy actor interventions from the original PPO/Adam checkpoint."""
import argparse
import copy
import json
import math
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from statistics import mean, median, stdev
from time import perf_counter, sleep

import torch

from causal_trainability import hybrids
from causal_trainability.deficit import shift_spec
from causal_trainability.ppo_minatar import PPO, VecMinAtar, evaluate, seed_of
from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import ROOT, Telemetry, code_revision, config_hash, record_artifact
from scripts import sprint07_start_policy_rule as sources
from scripts import sprint07_transfer as transfer
from scripts.sprint07_actor_only import pin_thread
from scripts.sprint07_transfer import read, replay_last, state


OUT = ROOT / "runs/causal-trainability/sprint07_live_adam_v2"
PLAN = ROOT / "notes/sprint07_live_adam.md"
LIVE = ROOT / "research/results/sprint07-start-policy-rule"
AUDIT = ROOT / "research/results/sprint07-actor-mechanism/adam_audit.json"
ARMS = ("continue", "clear", "reset")
CONDITIONS = ("sticky", "actions")
REPEATS = (0, 1)
STEPS = 65536
WINDOW = STEPS // 4
POINTS = (0, 32, 64)
CPUS = (8, 10)
MARGIN = .1


@lru_cache(maxsize=1)
def identity():
    live = LIVE / "summary.json"
    assert digest(live) == read(LIVE / "manifest.json")["files"]["summary.json"]
    return dict(script_sha256=digest(__file__), protocol_sha256=digest(PLAN), archive_sha256=digest(live),
                audit_sha256=digest(AUDIT), transfer=transfer.identity(), seeds=list(sources.SEEDS),
                control_cpu=list(CPUS), cpu_timing_mode="simultaneous_reciprocal", steps=STEPS,
                arms=list(ARMS), conditions=list(CONDITIONS), repeats=list(REPEATS))


@lru_cache(maxsize=1)
def source(seed):
    if seed in sources.SEEDS:
        folder, row = sources.sealed(seed, "source", "source", 0)
    else:
        folder, row = transfer.sealed(seed, "source", 0)
    final = torch.load(folder / "final.pt", weights_only=True, map_location="cpu")
    return final, row["final_sha256"]


def register_choices():
    live = read(LIVE / "summary.json")
    diagnostic = read(AUDIT)
    rows = []
    for seed in sources.SEEDS:
        probe, = [p for p in live["probes"] if p["seed"] == seed]
        for condition in CONDITIONS:
            arm_rows = [x for x in live["records"] if x["seed"] == seed and x["condition"] == condition]
            maps = [x["arms"][arm]["config"].get("shift") for x in arm_rows for arm in ("keep", "reset")]
            assert len(maps) == 4 and all(maps[0] == m for m in maps)
            rows_audit = [r for r in diagnostic["rows"] if r["seed"] == seed and r["condition"] == condition]
            assert len(rows_audit) == 3 and all(r["source_sha256"] == probe["source_sha256"] for r in rows_audit)
            gain = mean(r["results"]["reset"]["gain"] - r["results"]["keep"]["gain"] for r in rows_audit)
            assert probe["values"]["source"] > 0 and math.isfinite(gain)
            retention = probe["values"][condition] / probe["values"]["source"]
            clear = "clear" if gain > 0 else "continue"
            rows.append(dict(seed=seed, condition=condition, shift=maps[0], source_sha256=probe["source_sha256"],
                             gain=gain, retention=retention, binary=clear,
                             three_way="reset" if retention < .5 else clear,
                             retention_only="reset" if retention < .5 else "continue",
                             label_binary="clear" if condition == "actions" else "continue",
                             label_three="reset" if condition == "actions" else "continue"))
    contract = dict(identity=identity(), rows=rows)
    path = OUT / "registered_choices.json"
    if path.exists():
        assert read(path) == contract
    else:
        atomic_json(path, contract)
    return {(r["seed"], r["condition"]): r for r in rows}


def optimizer_parts(ppo):
    return {layer: fingerprint([ppo.optimizer.state.get(p, {}) for p in params])
            for layer, params in ppo.model.layers().items()}


def learner(folder, seed, repeat, condition, arm, weights, steps, action_map):
    ppo, _ = transfer.make_learner(folder, seed, repeat, "reset" if arm == "reset" else "keep", steps, weights)
    ppo.cfg.update(run_name=arm, run_kind="s07_live_adam", telemetry_every=32)
    if condition == "actions":
        ppo.cfg.update(sticky_action_prob=.10, shift=action_map or shift_spec(ppo.cfg, "actions", 1))
    else:
        assert action_map is None and ppo.cfg["sticky_action_prob"] == .25
    seeds = {name: seed_of("s07-live-adam", name, seed, repeat) for name in ("environment", "policy", "eval_policy")}
    seeds["evaluation"] = [seed_of("s07-live-adam-eval", seed, repeat, i) for i in range(30)]
    ppo.envs = VecMinAtar(ppo.cfg, seeds["environment"])
    ppo.obs = torch.tensor(ppo.envs.observations())
    ppo.generator.manual_seed(seeds["policy"])
    ppo.optimizer.load_state_dict(copy.deepcopy(weights["optimizer"]))
    assert fingerprint(ppo.optimizer.state_dict()) == fingerprint(weights["optimizer"])
    original = optimizer_parts(ppo)
    if arm != "continue":
        for param in ppo.model.actor.parameters():
            del ppo.optimizer.state[param]
    parts = optimizer_parts(ppo)
    assert all(parts[layer] == original[layer] for layer in parts if layer != "actor")
    if arm != "continue":
        assert parts["actor"] == fingerprint([{}, {}]) != original["actor"]
    return ppo, seeds, parts


def score(curve, steps):
    assert [r["env_steps"] for r in curve] == list(range(1024, steps + 1, 1024))
    windows = []
    for start in range(0, steps, WINDOW):
        returns = [x for r in curve if start < r["env_steps"] <= start + WINDOW for x in r["returns"]]
        assert returns and all(math.isfinite(v) for v in returns)
        windows.append(dict(n=len(returns), total=sum(returns), mean=mean(returns)))
    return dict(windows=windows, auc=mean(w["mean"] for w in windows))


def run(folder, seed, repeat, condition, arm, logging, steps=STEPS, science=False, choice=None):
    folder.mkdir(parents=True, exist_ok=False)
    weights, source_sha = source(seed)
    if science:
        assert choice["source_sha256"] == source_sha
    ppo, seeds, parts = learner(folder, seed, repeat, condition, arm, weights, steps, choice["shift"] if science else None)
    cfg = ppo.cfg
    training_rng = torch.get_rng_state().clone()
    initial = dict(model=fingerprint(ppo.model.state_dict()), optimizer=fingerprint(ppo.optimizer.state_dict()),
                   optimizer_parts=parts, obs=fingerprint(ppo.obs), generator=fingerprint(ppo.generator.get_state()),
                   non_actor_model=fingerprint({k: v for k, v in ppo.model.state_dict().items() if not k.startswith("actor.")}))
    torch.save({"theta0": ppo.theta0}, folder / "theta0.pt")
    record_artifact(folder, folder / "theta0.pt", "theta0")

    def policy_eval():
        return evaluate(ppo.model, cfg, seeds["evaluation"], torch.Generator().manual_seed(seeds["eval_policy"]))

    evaluation = {"before": policy_eval()} if science else {}
    started = perf_counter()
    telemetry = Telemetry(folder, "initial", ppo.model.layers(), ppo.optimizer, every=32,
                          meta=dict(kind="s07_live_adam_initial", config_hash=config_hash(cfg)), enabled=logging)
    telemetry.step(0, force=True)
    telemetry.close()
    ppo.train(telemetry_enabled=logging)
    if logging:
        record_artifact(folder, folder / "runs_index.jsonl", "runs_index")
    elapsed = perf_counter() - started
    assert ppo.global_step == steps
    final = dict(**state(ppo), theta0=ppo.theta0)
    torch.save(final, folder / "final.pt")
    record_artifact(folder, folder / "final.pt", "final_state")
    first = hybrids.load(folder, "age0.00")
    assert fingerprint(first["model"]) == initial["model"] and fingerprint(first["optimizer"]) == initial["optimizer"]
    last = hybrids.load(folder, "age1.00")
    with torch.random.fork_rng(devices=[]):
        resumed = PPO(cfg, folder / "resume")
    assert fingerprint(replay_last(resumed, last)) == fingerprint(state(ppo))
    if science:
        evaluation["after"] = policy_eval()
    assert torch.equal(training_rng, torch.get_rng_state())
    row = dict(identity=identity(), revision=code_revision(), seed=seed, repeat=repeat, arm=arm, condition=condition,
               logging=logging, steps=steps, config=cfg, config_sha256=config_hash(cfg), seeds=seeds, initial=initial,
               source_sha256=source_sha, first_rollout=fingerprint(first["rollout"]), learner=fingerprint(final),
               last_rollout=fingerprint(ppo.last_rollout), final_sha256=digest(folder / "final.pt"),
               trace_sha256=digest(folder / "artifacts.jsonl"), checkpoints_sha256=digest(folder / "checkpoints.jsonl"),
               seconds=elapsed, curve=ppo.curve, evaluation=evaluation, replay_bit_equal=True)
    if steps == STEPS:
        row.update(score(ppo.curve, steps))
    atomic_json(folder / "result.json", row)
    return verify(folder)


def verify(folder):
    row = read(folder / "result.json")
    assert row["identity"] == identity() and row["replay_bit_equal"]
    assert row["config_sha256"] == config_hash(row["config"])
    assert row["final_sha256"] == digest(folder / "final.pt")
    names = {}
    for name, field in (("artifacts", "trace_sha256"), ("checkpoints", "checkpoints_sha256")):
        path = folder / f"{name}.jsonl"
        assert digest(path) == row[field]
        names[name] = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            assert digest(folder / item["path"]) == item["sha256"]
            names[name].add(item["path"])
    assert {"theta0.pt", "final.pt"} <= names["artifacts"]
    assert names["checkpoints"] == {"checkpoints/age0.00.pt", "checkpoints/age1.00.pt"}
    if row["steps"] == STEPS:
        assert score(row["curve"], row["steps"]) == {k: row[k] for k in ("windows", "auc")}
        if row["logging"]:
            arm = row["arm"]
            assert {f"snapshots/{arm}_u{x}.pt" for x in POINTS} <= names["artifacts"]
            for run_id, points in (("initial", [0]), (arm, [32, 64])):
                path = f"telemetry/{run_id}.jsonl"
                assert path in names["artifacts"]
                loaded = [json.loads(s) for s in (folder / path).read_text(encoding="utf-8").splitlines()]
                assert [p["update"] for p in loaded] == points
                assert all(set(p["layers"]) == {"conv", "fc", "actor", "critic"} for p in loaded)
                if run_id == arm:
                    assert all("adam_step" in v for p in loaded for v in p["layers"].values())
    return row


def sealed(folder, seed, repeat, condition, arm, logging, steps):
    seal = read(folder / "done.json")
    path = folder / seal["attempt"]
    assert digest(path / "result.json") == seal["sha256"]
    row = verify(path)
    assert tuple(row[k] for k in ("seed", "repeat", "condition", "arm", "logging", "steps")) == (
        seed, repeat, condition, arm, logging, steps)
    return row, seal["sha256"]


def measure(folder, seed, repeat, condition, arm, logging, steps=STEPS, choice=None):
    if not (folder / "done.json").exists():
        path = folder / f"attempt_{len(list(folder.glob('attempt_*'))):03d}"
        run(path, seed, repeat, condition, arm, logging, steps, science=choice is not None, choice=choice)
        atomic_json(folder / "done.json", dict(attempt=path.name, sha256=digest(path / "result.json")))
    return sealed(folder, seed, repeat, condition, arm, logging, steps)[0]


def init_calibration_worker():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def calibrate_branch(root, cpu, seed, condition, arm, logging, steps):
    if sys.platform == "win32":
        pin_thread(cpu)
    source(seed)
    ready = root / f"ready_{cpu}"
    atomic_json(ready, dict(cpu=cpu, logging=logging))
    until = perf_counter() + 60
    while not all((root / f"ready_{other}").is_file() for other in CPUS):
        if perf_counter() >= until:
            raise TimeoutError("The other calibration worker did not reach the start barrier")
        sleep(.01)
    return measure(root / f"cpu{cpu}", seed, 0, condition, arm, logging, steps=steps)


def timing_pair(pool, dest, seed, condition, arm, first_on_cpu8, steps=STEPS):
    record_path = dest / "timing.json"
    if record_path.exists():
        return read(record_path)
    attempt = dest / f"timing_attempt_{len(list(dest.glob('timing_attempt_*'))):03d}"
    rounds = []
    for turn, on_first in enumerate((first_on_cpu8, not first_on_cpu8)):
        futures = [pool.submit(calibrate_branch, attempt / f"r{turn}", cpu, seed, condition, arm, flag, steps)
                   for cpu, flag in zip(CPUS, (on_first, not on_first), strict=True)]
        rounds.append([job.result() for job in futures])
    fields = ("initial", "first_rollout", "last_rollout", "learner", "curve", "config_sha256", "seeds")
    baseline = rounds[0][0]
    bit_equal = all(row[k] == baseline[k] for group in rounds for row in group for k in fields)
    samples = []
    for i, cpu in enumerate(CPUS):
        by_logging = {group[i]["logging"]: group[i]["seconds"] for group in rounds}
        on, off = by_logging[True], by_logging[False]
        samples.append(dict(cpu=cpu, on=on, off=off, overhead=on / off - 1))
    result = dict(arm=arm, seed=seed, bit_equal=bit_equal, samples=samples, first_on_cpu8=first_on_cpu8,
                  learner=baseline["learner"], first_rollout=baseline["first_rollout"], attempt=attempt.name)
    atomic_json(record_path, result)
    return result


def calibration_times(rows):
    return [p["on"] / p["off"] - 1 for arm in rows for p in arm["samples"]]


def calibration():
    root = OUT / "calibration"
    pairs = {c: [] for c in CONDITIONS}
    with ProcessPoolExecutor(max_workers=2, initializer=init_calibration_worker) as pool:
        for condition in CONDITIONS:
            timing_pair(pool, root / condition / "warmup", 100, condition, "continue", True, steps=4096)
        for i, arm in enumerate(ARMS):
            for condition in CONDITIONS if i % 2 == 0 else CONDITIONS[::-1]:
                row = timing_pair(pool, root / condition / arm, 100 + i, condition, arm,
                                  first_on_cpu8=(i + CONDITIONS.index(condition)) % 2 == 0)
                pairs[condition].append(row)
                print("CAL", condition, arm, [round(100 * p["overhead"], 2) for p in row["samples"]], row["bit_equal"], flush=True)
    cells = {}
    for condition, rows in pairs.items():
        times = calibration_times(rows)
        cells[condition] = dict(pairs=rows, mean=mean(times), median=median(times),
                                passed=all(p["bit_equal"] for p in rows) and max(mean(times), median(times)) <= .05)
    passed = all(c["passed"] for c in cells.values())
    atomic_json(root / "summary.json", dict(identity=identity(), revision=code_revision(), cells=cells, passed=passed))
    print("GATE", passed, flush=True)
    return passed


@lru_cache(maxsize=1)
def gate():
    path = OUT / "calibration/summary.json"
    measured = read(path)
    assert measured["identity"] == identity() and measured["passed"]
    assert set(measured["cells"]) == set(CONDITIONS)
    for cell in measured["cells"].values():
        assert tuple(p["arm"] for p in cell["pairs"]) == ARMS
        assert all(p["bit_equal"] for p in cell["pairs"])
        assert all(tuple(p["cpu"] for p in arm["samples"]) == CPUS for arm in cell["pairs"])
        values = calibration_times(cell["pairs"])
        assert cell["mean"] == mean(values) <= .05 and cell["median"] == median(values) <= .05
    return digest(path)


def verify_pair(rows):
    continuation, clear, reset = (rows[arm] for arm in ARMS)
    for row in (clear, reset):
        base = continuation["initial"]
        start = row["initial"]
        assert all(start[k] == base[k] for k in ("obs", "generator", "non_actor_model"))
        assert all(start["optimizer_parts"][k] == base["optimizer_parts"][k] for k in ("conv", "fc", "critic"))
        assert row["seeds"] == continuation["seeds"] and row["source_sha256"] == continuation["source_sha256"]
        assert row["config"] == dict(continuation["config"], run_name=row["arm"])
    assert continuation["initial"]["model"] == clear["initial"]["model"] != reset["initial"]["model"]
    assert continuation["initial"]["optimizer"] != clear["initial"]["optimizer"] == reset["initial"]["optimizer"]
    assert continuation["first_rollout"] == clear["first_rollout"]
    assert continuation["evaluation"]["before"] == clear["evaluation"]["before"]


def contrast(values):
    assert len(values) == len(sources.SEEDS)
    center = mean(values)
    half = 2.570581835636314 * stdev(values) / math.sqrt(len(values))
    return dict(mean=center, ci95=[center - half, center + half], per_history=values)


def scientific_tasks():
    return [(seed, condition, repeat, arm) for seed in sources.SEEDS for repeat in REPEATS
            for condition in CONDITIONS for arm in ARMS]


def job_folder(seed, condition, repeat, arm):
    return OUT / "science" / f"s{seed}/{condition}/r{repeat}/{arm}"


def worker(slot):
    gate()
    choices = register_choices()
    for seed, condition, repeat, arm in scientific_tasks()[slot::len(CPUS)]:
        if (OUT / "STOP").exists():
            return
        folder = job_folder(seed, condition, repeat, arm)
        was_complete = (folder / "done.json").exists()
        measure(folder, seed, repeat, condition, arm, True, choice=choices[seed, condition])
        if not was_complete:
            print("DONE", seed, condition, repeat, arm, flush=True)


def summarize():
    choices = register_choices()
    records = []
    by_condition = {}
    for seed in sources.SEEDS:
        for condition in CONDITIONS:
            choice = choices[seed, condition]
            pair_auc = {arm: [] for arm in ARMS}
            for repeat in REPEATS:
                rows = {}
                result_shas = {}
                for arm in ARMS:
                    path = job_folder(seed, condition, repeat, arm)
                    rows[arm], result_shas[arm] = sealed(path, seed, repeat, condition, arm, True, STEPS)
                    assert rows[arm]["config"].get("shift") == choice["shift"]
                    pair_auc[arm].append(rows[arm]["auc"])
                verify_pair(rows)
                fields = ("auc", "windows", "evaluation", "initial", "source_sha256", "first_rollout", "final_sha256",
                          "last_rollout", "trace_sha256", "checkpoints_sha256", "config", "seeds", "seconds")
                records.append(dict(seed=seed, condition=condition, repeat=repeat,
                                    arms={arm: {k: r[k] for k in fields} | {"result_sha256": result_shas[arm]}
                                          for arm, r in rows.items()}))
            by_condition[seed, condition] = {arm: mean(v) for arm, v in pair_auc.items()}
    effects = {}
    for treatment, control in (("clear", "continue"), ("reset", "clear"), ("reset", "continue")):
        effects[f"{treatment}_minus_{control}"] = {
            condition: contrast([by_condition[seed, condition][treatment] - by_condition[seed, condition][control]
                                 for seed in sources.SEEDS]) for condition in CONDITIONS}
    strategy_comparisons = {"binary": ("continue", "clear", "label_binary"),
                            "three_way": ("continue", "clear", "reset", "label_three", "retention_only")}
    strategy_effects = {}
    discordant = {}
    for candidate, baselines in strategy_comparisons.items():
        strategy_effects[candidate] = {}
        discordant[candidate] = {}
        for baseline in baselines:
            paired = {key: (choice[candidate], baseline if baseline in ARMS else choice[baseline])
                      for key, choice in choices.items()}
            difference = {key: by_condition[key][a] - by_condition[key][b] for key, (a, b) in paired.items()}
            strategy_effects[candidate][baseline] = contrast([mean(difference[seed, condition] for condition in CONDITIONS)
                                                               for seed in sources.SEEDS])
            discordant[candidate][baseline] = [dict(seed=seed, condition=c, candidate=a, baseline=b,
                means={arm: by_condition[seed, c][arm] for arm in (a, b)})
                for (seed, c), (a, b) in paired.items() if a != b]
    tri = strategy_effects["three_way"]
    added_value = all(tri[k]["ci95"][0] > MARGIN for k in ("label_three", "retention_only"))
    row = dict(identity=identity(), revision=code_revision(), calibration_sha256=gate(),
               choices_sha256=digest(OUT / "registered_choices.json"), choices=list(choices.values()),
               records=records, effects=effects, strategy_effects=strategy_effects,
               strategy_disagreements=discordant, practical_added_value=added_value)
    atomic_json(OUT / "summary.json", row)
    print("RESULT", json.dumps(dict(effects=effects, strategy_effects=strategy_effects, added_value=added_value)), flush=True)


def queue():
    gate()
    if (OUT / "STOP").exists():
        return
    with ThreadPoolExecutor(max_workers=len(CPUS)) as pool:
        futures = [pool.submit(subprocess.run, [sys.executable, "-m", "scripts.sprint07_live_adam", "worker", "--slot", str(i)],
                               cwd=ROOT, check=True) for i in range(len(CPUS))]
        for future in futures:
            future.result()
    if not (OUT / "STOP").exists():
        summarize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "queue", "worker", "summarize"))
    parser.add_argument("--slot", choices=range(len(CPUS)), type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if sys.platform == "win32" and args.phase in ("calibrate", "worker"):
        pin_thread(CPUS[args.slot])
    manifest = OUT / "dependency_manifest.json"
    if manifest.exists():
        assert read(manifest) == identity()
    else:
        atomic_json(manifest, identity())
    register_choices()
    if args.phase == "calibrate":
        if not calibration():
            raise SystemExit(1)
    elif args.phase == "worker":
        worker(args.slot)
    elif args.phase == "queue":
        queue()
    else:
        summarize()


if __name__ == "__main__":
    main()
