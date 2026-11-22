"""Compare action remapping and sticky shifts from the same PPO histories."""
import argparse
import json
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter, process_time

import torch

from causal_trainability import hybrids
from causal_trainability.deficit import shift_spec
from causal_trainability.ppo_minatar import PPO, VecMinAtar, evaluate, reference_batch, seed_of
from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import ROOT, Telemetry, code_revision, config_hash, record_artifact
from scripts import sprint07_transfer as transfer
from scripts.sprint07_transfer import ARMS, BRANCH_STEPS, SEEDS, read, replay_last, score, state

OUT = ROOT / "runs/causal-trainability/sprint07_shift_comparison_v2"
CAL = OUT / "calibration"
PROTOCOL = ROOT / "notes/sprint07_shift_comparison.md"
STICKY_EXPORT = ROOT / "research/results/sprint07-transfer"
PAIR_ORDERS = ((True, False), (False, True), (False, True), (True, False))


@lru_cache(maxsize=1)
def identity():
    return dict(script=digest(Path(__file__)), protocol=digest(PROTOCOL),
                transfer=transfer.identity(), sticky_sha256=digest(STICKY_EXPORT / "summary.json"))


def run(out, seed, repeat, arm, steps, enabled=True, source=None, origin=None, scientific=False):
    out.mkdir(parents=True, exist_ok=False)
    ppo, seeds = transfer.make_learner(out, seed, repeat, arm, steps, source)
    ppo.cfg.update(sticky_action_prob=.10, shift=shift_spec(ppo.cfg, "actions", 1))
    ppo.envs = VecMinAtar(ppo.cfg, seeds["env"])
    ppo.obs = torch.tensor(ppo.envs.observations())
    assert ppo.envs.cfg == ppo.cfg and not ppo.optimizer.state
    cfg = ppo.cfg
    initial = dict(weights_sha256=fingerprint(state(ppo)), obs_sha256=fingerprint(ppo.obs),
                   non_actor_sha256=fingerprint({k: v for k, v in ppo.model.state_dict().items()
                                                if not k.startswith("actor.")}),
                   rng_sha256=fingerprint(ppo.generator.get_state()))
    rng = torch.get_rng_state().clone()
    torch.save({"theta0": ppo.theta0}, out / "theta0.pt")
    record_artifact(out, out / "theta0.pt", "theta0")
    evaluation = {}
    if scientific:
        seeds["eval_env"] = [seed_of("s07-transfer-eval", seed, i) for i in range(30)]
        seeds["eval_policy"] = seed_of("s07-transfer-eval-policy", seed, repeat)
        evaluation["before"] = evaluate(ppo.model, cfg, seeds["eval_env"],
                                        torch.Generator().manual_seed(seeds["eval_policy"]))
        with torch.no_grad():
            logp = ppo.model(reference_batch(cfg))[0].log_softmax(-1)
            evaluation["initial_entropy"] = float(-(logp.exp() * logp).sum(-1).mean())
    started, cpu_started = perf_counter(), process_time()
    telemetry = Telemetry(out, "initial", ppo.model.layers(), ppo.optimizer, every=64,
                          meta=dict(kind="s07_initial", config_hash=config_hash(cfg)), enabled=enabled)
    telemetry.step(0, force=True)
    telemetry.close()
    ppo.train(telemetry_enabled=enabled)
    if enabled:
        record_artifact(out, out / "runs_index.jsonl", "runs_index")
    elapsed, cpu_elapsed = perf_counter() - started, process_time() - cpu_started
    assert ppo.global_step == steps and torch.equal(rng, torch.get_rng_state())
    final = dict(**state(ppo), theta0=ppo.theta0)
    torch.save(final, out / "final.pt")
    record_artifact(out, out / "final.pt", "final_state")
    checkpoint = hybrids.load(out, "age1.00")
    with torch.random.fork_rng(devices=[]):
        resumed = PPO(cfg, out / "resume")
    assert fingerprint(replay_last(resumed, checkpoint)) == fingerprint(state(ppo))
    if scientific:
        evaluation["after"] = evaluate(ppo.model, cfg, seeds["eval_env"],
                                       torch.Generator().manual_seed(seeds["eval_policy"]))
    assert torch.equal(rng, torch.get_rng_state())
    row = dict(identity=transfer.identity(), comparison_identity=identity(), revision=code_revision(), arm=arm, seed=seed, repeat=repeat,
               config=cfg, config_sha256=config_hash(cfg), seeds=seeds, initial=initial, source_sha256=origin,
               steps=steps, resume_bit_equal=True, final_sha256=digest(out / "final.pt"),
               learner_fingerprint=fingerprint(final), rollout_fingerprint=fingerprint(ppo.last_rollout),
               seconds=elapsed, cpu_seconds=cpu_elapsed, logging=enabled, evaluation=evaluation, curve=ppo.curve,
               artifacts_sha256=digest(out / "artifacts.jsonl"),
               checkpoint_index_sha256=digest(out / "checkpoints.jsonl"))
    if scientific:
        row.update(score(ppo.curve))
    atomic_json(out / "result.json", row)
    return row


def verify(folder):
    result = transfer.verify(folder)
    assert result["comparison_identity"] == identity()
    cfg = result["config"]
    assert cfg["sticky_action_prob"] == .10 and cfg["shift"] == shift_spec(cfg, "actions", 1)
    return result


def calibrate():
    CAL.mkdir(parents=True, exist_ok=False)
    source, origin = transfer.archive()
    cells = {}
    for arm in ARMS:
        for logging in (False, True):
            dest = CAL / arm / f"warm_{logging}"
            run(dest, 0, 0, arm, 4096, logging, source, origin)
            verify(dest)
        pairs = []
        for i, order in enumerate(PAIR_ORDERS):
            measurements = {}
            for logging in order:
                dest = CAL / arm / f"pair{i}_{logging}"
                run(dest, 0, 0, arm, BRANCH_STEPS, logging, source, origin)
                measurements[logging] = verify(dest)
            on, off = measurements[True], measurements[False]
            for key in ("learner_fingerprint", "rollout_fingerprint", "curve", "initial"):
                assert on[key] == off[key]
            pairs.append(dict(on=on["seconds"], off=off["seconds"], bit_equal=True, order=list(order),
                              cpu_on=on["cpu_seconds"], cpu_off=off["cpu_seconds"],
                              overhead=on["seconds"] / off["seconds"] - 1))
            print("CAL", arm, i + 1, pairs[-1]["overhead"], flush=True)
        times = [p["overhead"] for p in pairs]
        cells[arm] = dict(pairs=pairs, mean=mean(times), median=median(times))
    passed = all(c["mean"] <= .05 and c["median"] <= .05 for c in cells.values())
    atomic_json(CAL / "summary.json", dict(passed=passed, cells=cells, identity=identity(),
                                           revision=code_revision()))
    print("PASS", passed, flush=True)
    if not passed:
        raise SystemExit("Calibration exceeded the wall-time limit")


def gate():
    result = read(CAL / "summary.json")
    assert result["passed"] and result["identity"] == identity()
    assert set(result["cells"]) == set(ARMS)
    for cell in result["cells"].values():
        pairs = cell["pairs"]
        assert [p["order"] for p in pairs] == [list(order) for order in PAIR_ORDERS]
        assert all(p["bit_equal"] for p in pairs)
        times = [p["on"] / p["off"] - 1 for p in pairs]
        assert cell["mean"] == mean(times) <= .05 and cell["median"] == median(times) <= .05
    return digest(CAL / "summary.json")


def folder_for(seed, arm, repeat):
    return OUT / "science" / f"s{seed}" / f"{arm}_{repeat}"


def sealed(seed, arm, repeat):
    folder = folder_for(seed, arm, repeat)
    seal = read(folder / "done.json")
    path = folder / seal["attempt"]
    assert digest(path / "result.json") == seal["sha256"]
    row = verify(path)
    assert (row["seed"], row["arm"], row["repeat"]) == (seed, arm, repeat)
    assert row["logging"] and row["steps"] == BRANCH_STEPS and "auc" in row
    return path, row


def worker(seed, arm, repeat):
    gate()
    assert seed in SEEDS and arm in ARMS and repeat in (0, 1)
    folder = folder_for(seed, arm, repeat)
    if (folder / "done.json").exists():
        sealed(seed, arm, repeat)
        return
    parent, source = transfer.sealed(seed, "source", 0)
    weights = torch.load(parent / "final.pt", weights_only=True, map_location="cpu")
    dest = folder / f"attempt_{len(list(folder.glob('attempt_*'))):03}"
    run(dest, seed, repeat, arm, BRANCH_STEPS, source=weights, origin=source["final_sha256"], scientific=True)
    verify(dest)
    atomic_json(folder / "done.json", dict(attempt=dest.name, sha256=digest(dest / "result.json")))
    print("DONE", seed, arm, repeat, flush=True)


def contrast(values):
    center = mean(values)
    spread = 2.570581835636314 * stdev(values) / math.sqrt(len(SEEDS))
    return dict(mean=center, ci95=[center - spread, center + spread], per_history=values)


def summarize():
    gate_sha = gate()
    manifest = read(STICKY_EXPORT / "manifest.json")
    assert manifest["summary.json"]["sha256"] == digest(STICKY_EXPORT / "summary.json")
    sticky = read(STICKY_EXPORT / "summary.json")
    records, per_history = [], {"actions": [], "sticky": [], "interaction": []}
    for seed in SEEDS:
        simple_effects = {"actions": [], "sticky": []}
        for repeat in (0, 1):
            archived, = [r for r in sticky["records"] if (r["seed"], r["repeat"]) == (seed, repeat)]
            rows = {}
            for arm in ARMS:
                path, row = sealed(seed, arm, repeat)
                before = archived[arm]
                stored, prior = transfer.sealed(seed, arm, repeat)
                assert digest(stored / "result.json") == before["result_sha256"]
                assert prior["auc"] == before["auc"]
                assert row["source_sha256"] == before["source_sha256"] == prior["source_sha256"]
                for key in ("seeds", "initial", "steps"):
                    assert row[key] == before[key] == prior[key]
                assert before["config"]["sticky_action_prob"] == .25 and not before["config"].get("shift")
                assert row["config"] == dict(before["config"], sticky_action_prob=.10, shift=row["config"]["shift"])
                rows[arm] = {k: v for k, v in row.items() if k not in ("curve", "revision", "identity", "comparison_identity")}
                rows[arm].update(result_sha256=digest(path / "result.json"), sticky_result_sha256=before["result_sha256"])
            simple_effects["actions"].append(rows["reset"]["auc"] - rows["keep"]["auc"])
            assert archived["difference"] == archived["reset"]["auc"] - archived["keep"]["auc"]
            simple_effects["sticky"].append(archived["difference"])
            records.append(dict(seed=seed, repeat=repeat, actions=rows, sticky_difference=archived["difference"]))
        for shift, values in simple_effects.items():
            per_history[shift].append(mean(values))
        per_history["interaction"].append(per_history["actions"][-1] - per_history["sticky"][-1])
    effects = {key: contrast(values) for key, values in per_history.items()}
    low, high = effects["interaction"]["ci95"]
    verdict = ("larger_after_actions" if low > .1 else
               "practical_increment_not_shown" if high < .1 else "uncertain")
    result = dict(identity=identity(), revision=code_revision(), gate_sha256=gate_sha, records=records,
                  effects=effects, verdict=verdict,
                  means={arm: mean(r["actions"][arm]["auc"] for r in records) for arm in ARMS})
    atomic_json(OUT / "summary.json", result)
    print(json.dumps(dict(effects=effects, verdict=verdict)), flush=True)


def queue():
    saved = dict(identity=identity(), gate_sha256=gate(), seeds=list(SEEDS), repeats=[0, 1], arms=list(ARMS))
    manifest = OUT / "dependency_manifest.json"
    if manifest.exists():
        assert read(manifest) == saved
    else:
        atomic_json(manifest, saved)

    def launch(spec):
        if (OUT / "STOP").exists():
            return
        seed, arm, repeat = spec
        if (folder_for(seed, arm, repeat) / "done.json").exists():
            sealed(seed, arm, repeat)
            return
        print("START", seed, arm, repeat, flush=True)
        subprocess.run([sys.executable, "-m", "scripts.sprint07_shift_comparison", "worker",
                        "--seed", str(seed), "--arm", arm, "--repeat", str(repeat)], cwd=ROOT, check=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(launch, [(s, a, r) for s in SEEDS for r in (0, 1) for a in ARMS]))
    if not (OUT / "STOP").exists():
        summarize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("calibrate", "queue", "worker", "summarize"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--repeat", type=int, choices=(0, 1), default=0)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    assert not code_revision()["dirty_causal_trainability"]
    assert read(STICKY_EXPORT / "manifest.json")["summary.json"]["sha256"] == identity()["sticky_sha256"]
    if args.mode == "worker":
        worker(args.seed, args.arm, args.repeat)
    else:
        {"calibrate": calibrate, "queue": queue, "summarize": summarize}[args.mode]()


if __name__ == "__main__":
    main()
