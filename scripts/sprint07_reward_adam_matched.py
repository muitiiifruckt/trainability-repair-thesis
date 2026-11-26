"""Cross Adam resets with an initially uniform policy, using the same PPO weights."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from statistics import mean, median

import torch

from causal_trainability import hybrids
from causal_trainability.behavior_match import MatchedPolicy
from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import code_revision, config_hash, record_artifact
from scripts import sprint07_reward_adam as adam


live, runner, paired, read = adam.live, adam.runner, adam.paired, adam.read
OUT = live.ROOT / "runs/causal-trainability/sprint07_reward_adam_matched_v3"
PROTOCOL = live.ROOT / "notes/sprint07_reward_adam_matched.md"
ARMS, SEEDS, TECH, REPEATS, STEPS, STICKY = adam.ARMS, adam.SEEDS, adam.TECH, adam.REPEATS, adam.STEPS, adam.STICKY
CAL_REPEATS = (0, 1, 2, 3)


class MatchedActor(MatchedPolicy):
    @property
    def actor(self):
        return self.core.actor


@lru_cache(maxsize=1)
def archive():
    published = live.ROOT / "research/results/sprint07-reward-adam"
    manifest = read(published / "manifest.json")
    assert all(digest(published / k) in {v, manifest["git_lf_files"][k]}
               for k, v in manifest["files"].items())
    prior = adam.OUT / "summary.json"
    assert digest(prior) == manifest["raw_summary_sha256"]
    assert digest(adam.OUT / "forecast.json") == manifest["files"]["forecast.json"]
    return read(prior)


@lru_cache(maxsize=1)
def contract():
    archive()
    deps = dict(script=__file__, protocol=PROTOCOL, adam=adam.__file__, live=live.__file__, runner=runner.__file__,
                matched_verifier=paired.__file__,
                prior=adam.OUT / "summary.json", prior_forecast=adam.OUT / "forecast.json")
    return dict(files={k: digest(v) for k, v in deps.items()}, revision=code_revision(), seeds=list(SEEDS),
                arms=list(ARMS), repeats=list(REPEATS), calibration_repeats=list(CAL_REPEATS),
                sticky=STICKY, steps=STEPS, margin=adam.MARGIN)


def initialize(folder, seed, repeat, arm, weights, cfg):
    agent, seeds = adam.initialize(folder, seed, repeat, arm, weights, cfg)
    core = agent.model
    zeros = {f"actor.{k}": torch.zeros_like(v) for k, v in core.actor.state_dict().items()}
    agent.model = MatchedActor(core, zeros, "matched")
    slots = {id(p) for group in agent.optimizer.param_groups for p in group["params"]}
    assert slots == {id(p) for p in agent.model.parameters() if p.requires_grad}
    return agent, seeds


def verify_initial(folder, row, weights):
    cp = hybrids.load(folder, "age0.00")
    assert fingerprint({k.removeprefix("core."): v for k, v in cp["model"].items() if k.startswith("core.")}) == fingerprint(weights["model"])
    assert fingerprint(cp["theta0"]) == fingerprint(weights["theta0"])
    assert cp["optimizer"]["param_groups"] == weights["optimizer"]["param_groups"]
    ids = dict(zip(weights["model"], cp["optimizer"]["param_groups"][0]["params"], strict=True))
    expected = {} if row["arm"] == "all" else {i: weights["optimizer"]["state"][i] for name, i in ids.items()
                                             if row["arm"] == "keep" or not name.startswith("actor.")}
    assert fingerprint(cp["optimizer"]["state"]) == fingerprint(expected)
    assert paired.verify_anchors(folder, row)
    batch = cp["rollout"]
    nenv = batch["shape"][1]
    after = torch.cat((batch["obs"][nenv:], batch["next_obs"]), dim=0)
    actual = after[:,0,9,:3].any(1) & ~batch["dones"].bool()
    assert torch.equal(actual.float(), batch["raw_rewards"])
    return len(expected)


def group(job, seed, repeat, sticky, source, logging, cal, sink, *, steps=STEPS):
    weights, _, sha = source
    seal = job / "done.json"
    if seal.exists():
        saved = read(seal)
        folder = job / saved["attempt"]
        assert digest(folder / "result.json") == saved["sha256"]
        row = live.verify(folder, contract())
    else:
        folder = job / f"attempt_{len(list(job.glob('attempt_*'))):03d}"
        row = live.run(folder, seed, repeat, sticky, source, job.name, logging, cal, steps,
                       initializer=initialize, contract=contract())
    fields = ("seed","repeat","arm","steps","logging","source_sha256")
    assert tuple(row[k] for k in fields) == (seed, repeat, job.name, steps, logging, sha)
    count = verify_initial(folder, row, weights)
    h = digest(folder / "result.json")
    if not seal.exists():
        atomic_json(seal, dict(attempt=folder.name, sha256=h, slots=count))
        if not cal:
            print("UNIFORM ADAM", seed, repeat, job.name, flush=True)
    return sink.submit(dict, row, result_sha256=h, slots=count)


def probe():
    w, cfg, sha = runner.base.source_weights(TECH[0], True)
    cfg = dict(cfg, total_steps=4096, sticky_action_prob=STICKY)
    matched, seed = initialize(OUT/"test", TECH[0], 0, "keep", w, cfg)
    zero, seed2 = adam.initialize(OUT/"test", TECH[0], 0, "keep", w, cfg)
    with torch.no_grad():
        for p in zero.model.actor.parameters():
            p.zero_()
    a, b = matched.rollout(), zero.rollout()
    assert seed == seed2 and fingerprint(a) == fingerprint(b)
    assert torch.equal(matched.generator.get_state(), zero.generator.get_state())
    atomic_json(OUT/"probe.json", dict(identity=contract(), source_sha256=sha,
                                      rollout=fingerprint(a), seeds=seed, passed=True))


def forecast():
    archive()
    prior = read(adam.OUT / "forecast.json")["records"]
    choices = []
    for seed, item in zip(SEEDS, prior, strict=True):
        assert item["seed"] == seed
        w, _, sha = runner.base.source_weights(seed, False)
        assert item["source_sha256"] == sha
        scores = []
        for sample in item["probes"]:
            repeat = sample["repeat"]
            original = adam.OUT / "diagnostics" / f"s{seed}/r{repeat}/result.json"
            assert digest(original) == sample["result_sha256"]
            record = read(original)
            job = OUT / "diagnostics" / f"s{seed}/r{repeat}"
            marker = job / "done.json"
            if marker.exists():
                seal = read(marker)
                folder = job/seal["attempt"]
                path = folder/"result.json"
                assert digest(path) == seal["sha256"]
                row = read(path)
                assert digest(folder/"checkpoints/forecast.pt") == row["snapshot_sha256"]
            else:
                folder = job / f"attempt_{len(list(job.glob('attempt_*'))):03d}"
                folder.mkdir(parents=True)
                agent, _ = initialize(folder, seed, repeat, "keep", w, record["config"])
                seeds = record["seeds"]
                agent.envs = live.GoalVec(agent.cfg, seeds["environment"])
                agent.obs = torch.tensor(agent.envs.observations())
                agent.generator.manual_seed(seeds["policy"])
                state = fingerprint(live.state(agent))
                batch = agent.rollout()
                before = fingerprint(live.state(agent))
                score = adam.actor_signal(agent, batch)
                assert before == fingerprint(live.state(agent)) and state != before
                agent.checkpoint("forecast")
                snapshot = folder/"checkpoints/forecast.pt"
                record_artifact(folder, snapshot, "forecast_after_rollout")
                layers = {name: dict(weight_norm=sum(float(p.detach().double().norm()**2) for p in params)**.5,
                                     adam_m_norm=sum(float(agent.optimizer.state[p]["exp_avg"].double().norm()**2)
                                                     for p in params)**.5)
                          for name, params in agent.model.core.layers().items()}
                row = dict(identity=contract(), seed=seed, repeat=repeat, seeds=seeds, config=agent.cfg,
                           config_sha256=config_hash(agent.cfg), source_sha256=sha, original_sha256=digest(original),
                           rollout=fingerprint(batch), snapshot_sha256=digest(snapshot), layers=layers, **score)
                path = folder/"result.json"
                atomic_json(path, row)
                atomic_json(marker, dict(attempt=folder.name, sha256=digest(path)))
            assert row["identity"] == contract() and row["original_sha256"] == sample["result_sha256"]
            scores.append(dict(repeat=repeat, cosine=row["cosine"], result_sha256=digest(path)))
        point = median(v["cosine"] for v in scores)
        choices.append(dict(seed=seed, source_sha256=sha, cosine=point, action="actor" if point < 0 else "keep",
                            old_action=item["action"], probes=scores))
    atomic_json(OUT/"forecast.json", dict(identity=contract(), records=choices))
    print("FORECAST", [(r["seed"], r["action"], round(r["cosine"],3)) for r in choices], flush=True)


def launch(pool, path, specs, flags, tech, steps=STEPS):
    return runner.run_concurrent(pool, path, specs, flags, tech, run_group=partial(group,steps=steps))["rows"]


def passes(samples):
    expected = [(s, r) for r in CAL_REPEATS for s in TECH]
    if [(x["seed"], x["repeat"]) for x in samples] != expected:
        return False
    overhead = [x["on"] / x["off"] - 1 for x in samples]
    return all(x["bit_equal"] for x in samples) and max(mean(overhead), median(overhead)) <= .05


def calibrate():
    probe()
    root = OUT / "calibration"
    attempt = root / f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    with ProcessPoolExecutor(max_workers=2, initializer=runner.worker_init) as pool:
        warm = attempt / "warm"
        launch(pool, warm, [(warm/f"s{s}/keep",s,9,STICKY) for s in TECH], (True,False), True, 4096)
        records = {}
        for arm in ARMS:
            values = []
            for repeat in CAL_REPEATS:
                flags = (repeat % 2 == 0, repeat % 2 == 1)
                rows = []
                for stage, modes in enumerate((flags, flags[::-1])):
                    path = attempt/arm/f"r{repeat}/{stage}"
                    tasks = [(path/f"s{s}"/arm,s,repeat,STICKY) for s in TECH]
                    rows.append(launch(pool,path,tasks,modes,True))
                keys = ("initial","seeds","first_rollout","first_rng","last_rollout","learner","raw_sha256")
                for a,b in zip(*rows,strict=True):
                    on,off = (a,b) if a["logging"] else (b,a)
                    values.append(dict(seed=a["seed"],repeat=repeat,on=on["seconds"],off=off["seconds"],
                                       bit_equal=all(a[k]==b[k] for k in keys)))
                print("CAL",arm,repeat,[round(100*(x["on"]/x["off"]-1),2) for x in values[-2:]],flush=True)
            records[arm]=values
            atomic_json(attempt/"timing.json",records)
    passed = all(passes(v) for v in records.values())
    atomic_json(root/"summary.json",dict(identity=contract(),samples=records,attempt=attempt.name,
                                         probe_sha256=digest(OUT/"probe.json"),passed=passed))
    print("GATE",passed,flush=True)
    return passed


def checked_forecast():
    path = OUT/"forecast.json"
    book = read(path)
    assert book["identity"] == contract() and [r["seed"] for r in book["records"]] == list(SEEDS)
    archived = read(adam.OUT / "forecast.json")["records"]
    for r, prior in zip(book["records"], archived, strict=True):
        assert (r["seed"], r["source_sha256"], r["old_action"]) == (prior["seed"], prior["source_sha256"], prior["action"])
        signs = []
        for entry, original in zip(r["probes"], prior["probes"], strict=True):
            assert entry["repeat"] == original["repeat"]
            job = OUT/"diagnostics"/f"s{r['seed']}/r{entry['repeat']}"
            seal = read(job/"done.json")
            folder = job/seal["attempt"]
            result = folder/"result.json"
            assert digest(result) == seal["sha256"] == entry["result_sha256"]
            row = read(result)
            assert (row["seed"], row["repeat"], row["original_sha256"]) == (r["seed"], entry["repeat"], original["result_sha256"])
            assert row["identity"] == contract() and row["config_sha256"] == config_hash(row["config"])
            assert row["cosine"] == entry["cosine"] and row["source_sha256"] == r["source_sha256"]
            assert digest(folder/"checkpoints/forecast.pt") == row["snapshot_sha256"]
            signs.append(row["cosine"])
        value = median(signs)
        assert value == r["cosine"] and r["action"] == ("actor" if value < 0 else "keep")
    return book["records"], digest(path)


def summarize(rows, forecasts):
    result = adam.summarize(rows, forecasts)
    if result["effects"]["actor_minus_keep"]["ci95"][1] < -adam.MARGIN:
        result["verdict"] = "harm"
    before = {(r["seed"],r["repeat"],r["arm"]):r for r in archive()["rows"]}
    current = {(r["seed"],r["repeat"],r["arm"]):r for r in rows}
    assert before.keys() == current.keys()
    for key, a in current.items():
        b = before[key]
        assert all(a[k] == b[k] for k in ("seeds","source_sha256","config"))
        assert all(a["initial"][k] == b["initial"][k] for k in ("optimizer","obs","rng","body"))
    def difference(arm):
        values=[]
        for seed in SEEDS:
            values.append(mean((current[seed,r,arm]["auc"] - current[seed,r,"keep"]["auc"])
                               - (before[seed,r,arm]["auc"] - before[seed,r,"keep"]["auc"]) for r in REPEATS))
        return paired.contrast(values)
    old = [dict(r, action=r["old_action"]) for r in forecasts]
    predictions = adam.summarize(rows, old)["effects"]
    return dict(**result, interaction={a:difference(a) for a in ("actor","all")},
                transported_rule={k:v for k,v in predictions.items() if k.startswith("rule_")})


def science():
    path = OUT/"calibration/summary.json"
    gate = read(path)
    assert gate["identity"] == contract() and gate["passed"] and gate["probe_sha256"] == digest(OUT/"probe.json")
    assert set(gate["samples"]) == set(ARMS) and all(passes(gate["samples"][a]) for a in ARMS)
    forecasts, sha = checked_forecast()
    root = OUT/"science"
    queue = root/f"queue_{len(list(root.glob('queue_*'))):03d}"
    specs = [(root/f"s{s}/r{r}"/a,s,r,STICKY) for r in REPEATS for s in SEEDS for a in ARMS]
    with ProcessPoolExecutor(max_workers=2, initializer=runner.worker_init) as pool:
        rows = launch(pool,queue,specs,True,False)
    result = summarize(rows,forecasts)
    atomic_json(OUT/"summary.json",dict(identity=contract(),rows=rows,forecast_sha256=sha,
                                       gate_sha256=digest(path),**result))
    print("RESULT",result,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("forecast","calibrate","science"))
    args = parser.parse_args()
    runner.worker_init()
    path = OUT/"dependency_manifest.json"
    if path.exists():
        assert read(path)==contract()
    else:
        atomic_json(path,contract())
    if args.phase=="forecast":
        forecast()
    elif args.phase=="calibrate":
        if not calibrate():
            raise SystemExit(1)
    else:
        science()


if __name__=="__main__":
    main()
