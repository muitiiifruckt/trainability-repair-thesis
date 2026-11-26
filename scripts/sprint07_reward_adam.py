"""Hold policy weights fixed and cross Adam history with a substantive reward change."""
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from statistics import mean, median

import torch

from causal_trainability import hybrids
from causal_trainability.ppo_minatar import seed_of
from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import code_revision, config_hash, record_artifact
from scripts import sprint07_live_reward as live
from scripts import sprint07_live_reward_match as paired


runner, read = live.runner, live.read
OUT = live.ROOT / "runs/causal-trainability/sprint07_reward_adam_v1"
PROTOCOL = live.ROOT / "notes/sprint07_reward_adam.md"
ARMS, REPEATS, TECH = ("keep", "actor", "all"), (0, 1), (100, 101)
SEEDS, STICKY, STEPS, MARGIN = tuple(live.SEEDS), .10, live.STEPS, .01


@lru_cache(maxsize=1)
def contract():
    files = dict(script=__file__, protocol=PROTOCOL, live=live.__file__, runner=runner.__file__,
                 collector=runner.base.__file__, prior=paired.__file__)
    return dict(files={k: digest(v) for k, v in files.items()}, revision=code_revision(),
                seeds=list(SEEDS), arms=list(ARMS), sticky=STICKY, repeats=list(REPEATS),
                lab_repeats=[10, 11, 12], steps=STEPS, margin=MARGIN)


def initialize(folder, seed, repeat, arm, weights, cfg):
    assert arm in ARMS
    agent, seeds = live.initial_learner(folder, seed, repeat, "keep", weights, cfg)
    agent.model.load_state_dict(weights["model"])
    assert agent.optimizer.state_dict()["param_groups"] == weights["optimizer"]["param_groups"]
    if arm != "all":
        agent.optimizer.load_state_dict(copy.deepcopy(weights["optimizer"]))
    if arm == "actor":
        for p in agent.model.actor.parameters():
            agent.optimizer.state.pop(p)
    return agent, seeds


def verify_initial(folder, row, weights):
    cp = hybrids.load(folder, "age0.00")
    assert fingerprint(cp["model"]) == fingerprint(weights["model"])
    assert fingerprint(cp["theta0"]) == fingerprint(weights["theta0"])
    assert cp["optimizer"]["param_groups"] == weights["optimizer"]["param_groups"]
    params = weights["optimizer"]["param_groups"][0]["params"]
    ids = dict(zip(weights["model"], params, strict=True))
    old = weights["optimizer"]["state"]
    assert set(old) == set(ids.values())
    slots = cp["optimizer"]["state"]
    expected = {} if row["arm"] == "all" else {
        i: old[i] for name, i in ids.items() if row["arm"] == "keep" or not name.startswith("actor.")
    }
    assert fingerprint(slots) == fingerprint(expected)
    batch = cp["rollout"]
    nenv = batch["shape"][1]
    obs = torch.cat((batch["obs"][nenv:], batch["next_obs"]), dim=0)
    reward = obs[:, 0, 9, :3].any(1) & ~batch["dones"].bool()
    assert torch.equal(reward.float(), batch["raw_rewards"])
    return len(slots)


def group(job, seed, repeat, sticky, source, logging, cal, sink, *, steps=STEPS):
    weights, _, sha = source
    path = job / "done.json"
    arm = job.name
    if path.exists():
        seal = read(path)
        folder = job / seal["attempt"]
        assert digest(folder / "result.json") == seal["sha256"]
        row = live.verify(folder, contract())
    else:
        folder = job / f"attempt_{len(list(job.glob('attempt_*'))):03d}"
        row = live.run(folder, seed, repeat, sticky, source, arm, logging, cal, steps,
                       initializer=initialize, contract=contract())
    expected = (seed, repeat, arm, steps, logging, sha)
    assert tuple(row[k] for k in ("seed", "repeat", "arm", "steps", "logging", "source_sha256")) == expected
    count = verify_initial(folder, row, weights)
    result_sha = digest(folder / "result.json")
    if not path.exists():
        atomic_json(path, dict(attempt=folder.name, sha256=result_sha, initial_adam_slots=count))
        if not cal:
            print("REWARD ADAM", seed, repeat, arm, flush=True)
    return sink.submit(dict, row, result_sha256=result_sha, initial_adam_slots=count)


def actor_signal(agent, batch):
    """Compute a signed momentum-alignment score without mutating the learner."""
    rng = torch.Generator()
    rng.set_state(agent.generator.get_state())
    cfg = agent.cfg
    width = len(batch["actions"]) // cfg["num_minibatches"]
    idx = torch.randperm(len(batch["actions"]), generator=rng)[:width]
    logits, _ = agent.model(batch["obs"][idx])
    all_logp = logits.log_softmax(-1)
    entropy = -(all_logp.exp() * all_logp).sum(-1).mean()
    logp = all_logp.gather(1, batch["actions"][idx, None]).flatten()
    ratio = (logp - batch["logprobs"][idx]).exp()
    assert torch.allclose(ratio, torch.ones_like(ratio), atol=1e-6, rtol=1e-6)
    adv = batch["advantages"][idx]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    policy_loss = torch.maximum(-adv * ratio, -adv * ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"])).mean()
    params = tuple(agent.model.actor.parameters())
    grads = torch.autograd.grad(policy_loss - cfg["ent_coef"] * entropy, params)
    beta1, beta2 = agent.optimizer.param_groups[0]["betas"]
    eps = agent.optimizer.param_groups[0]["eps"]
    momenta = []
    for p in params:
        state = agent.optimizer.state[p]
        step = int(state["step"])
        m = state["exp_avg"].double() / (1 - beta1**step)
        v = state["exp_avg_sq"].double() / (1 - beta2**step)
        momenta.append(m / (v.sqrt() + eps))
    a = torch.cat([g.flatten().double() for g in grads])
    b = torch.cat([m.flatten() for m in momenta])
    dot, grad_norm, momentum_norm = float(a.dot(b)), float(a.norm()), float(b.norm())
    divisor = grad_norm * momentum_norm
    score = dot / divisor if divisor else 0.
    return dict(cosine=score, dot=dot, grad_norm=grad_norm, momentum_norm=momentum_norm,
                order_sha256=fingerprint(idx), gradient_sha256=fingerprint(grads))


def forecast():
    root = OUT / "diagnostics"
    records = []
    for seed in SEEDS:
        weights, src_cfg, sha = runner.base.source_weights(seed, False)
        values = []
        for repeat in contract()["lab_repeats"]:
            folder = root / f"s{seed}/r{repeat}"
            path = folder / "result.json"
            if path.exists():
                r = read(path)
                assert r["identity"] == contract() and r["source_sha256"] == sha
                assert all(digest(folder / p) == h for p, h in r["files"].items())
            else:
                folder.mkdir(parents=True, exist_ok=True)
                cfg = dict(src_cfg, sticky_action_prob=STICKY, total_steps=4096, run_name="adam_forecast",
                           reward_goal="left_after_action_if_alive")
                agent, _ = initialize(folder, seed, repeat, "keep", weights, cfg)
                seeds = {k: seed_of("s07-reward-adam-forecast", seed, repeat, k) for k in ("environment", "policy")}
                agent.envs = live.GoalVec(agent.cfg, seeds["environment"])
                agent.obs = torch.tensor(agent.envs.observations())
                agent.generator.manual_seed(seeds["policy"])
                original = fingerprint(agent.model.state_dict()), fingerprint(agent.optimizer.state_dict())
                batch = agent.rollout()
                rng = agent.generator.get_state()
                score = actor_signal(agent, batch)
                assert (fingerprint(agent.model.state_dict()), fingerprint(agent.optimizer.state_dict())) == original
                assert torch.equal(rng, agent.generator.get_state())
                agent.checkpoint("forecast")
                groups = agent.model.layers()
                layers = {k: dict(weight_norm=sum(float(p.double().norm()**2) for p in layer)**.5,
                                  adam_m_norm=sum(float(agent.optimizer.state[p]["exp_avg"].double().norm()**2) for p in layer)**.5,
                                  adam_step=[int(agent.optimizer.state[p]["step"]) for p in layer])
                          for k, layer in groups.items()}
                file = folder / "checkpoints/forecast.pt"
                record_artifact(folder, file, "forecast_after_rollout")
                r = dict(identity=contract(), seed=seed, repeat=repeat, source_sha256=sha, seeds=seeds,
                         config=agent.cfg, config_sha256=config_hash(agent.cfg),
                         rollout=fingerprint(batch), layers=layers, files={"checkpoints/forecast.pt": digest(file)}, **score)
                atomic_json(path, r)
            values.append({k: r[k] for k in ("repeat", "cosine", "dot", "grad_norm", "momentum_norm", "rollout")}
                          | {"result_sha256": digest(path)})
        value = median(r["cosine"] for r in values)
        records.append(dict(seed=seed, source_sha256=sha, probes=values, cosine=value,
                            action="actor" if value < 0 else "keep"))
    atomic_json(OUT / "forecast.json", dict(identity=contract(), records=records))
    print("FORECAST", [(r["seed"], r["action"], round(r["cosine"], 3)) for r in records], flush=True)


def run_specs(pool, root, specs, flags, calibration, steps=STEPS):
    return runner.run_concurrent(pool, root, specs, flags, calibration,
                                 run_group=partial(group, steps=steps))["rows"]


def passes(samples):
    values = [x["on"]/x["off"] - 1 for x in samples]
    return len(values) == 4 and all(x["bit_equal"] for x in samples) and max(mean(values), median(values)) <= .05


def calibrate():
    root = OUT / "calibration"
    attempt = root / f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    with ProcessPoolExecutor(max_workers=2, initializer=runner.worker_init) as pool:
        warm = attempt / "warm"
        run_specs(pool, warm, [(warm / f"s{s}/keep", s, 9, STICKY) for s in TECH], (True, False), True, 4096)
        records = {}
        for arm in ARMS:
            samples = []
            for repeat in REPEATS:
                flags = (not repeat, bool(repeat))
                rows = []
                for stage, modes in enumerate((flags, flags[::-1])):
                    folder = attempt / arm / f"r{repeat}/{stage}"
                    specs = [(folder / f"s{s}" / arm, s, repeat, STICKY) for s in TECH]
                    rows.append(run_specs(pool, folder, specs, modes, True))
                keys = ("seed","initial","seeds","first_rollout","first_rng","last_rollout","learner","raw_sha256")
                for a, b in zip(*rows, strict=True):
                    on, off = (a,b) if a["logging"] else (b,a)
                    samples.append(dict(seed=a["seed"], repeat=repeat, on=on["seconds"], off=off["seconds"],
                                        bit_equal=all(a[k] == b[k] for k in keys)))
                print("CAL", arm, repeat, [round(100*(v["on"]/v["off"]-1), 2) for v in samples[-2:]], flush=True)
            records[arm] = samples
            atomic_json(attempt / "timings.json", records)
    passed = all(passes(x) for x in records.values())
    atomic_json(root / "summary.json", dict(identity=contract(), samples=records, attempt=attempt.name, passed=passed))
    print("GATE", passed, flush=True)
    return passed


def summarize(rows, predictions):
    index = {(r["seed"], r["repeat"], r["arm"]): r for r in rows}
    assert len(rows) == len(index) == len(SEEDS)*len(REPEATS)*len(ARMS)
    forecasts = {r["seed"]: r for r in predictions}
    assert forecasts.keys() == set(SEEDS)
    for s in SEEDS:
        for rep in REPEATS:
            base = index[s, rep, "keep"]
            assert base["source_sha256"] == forecasts[s]["source_sha256"]
            for a in ARMS[1:]:
                other = index[s, rep, a]
                assert all(base[k] == other[k] for k in ("seeds","first_rollout","first_rng","source_sha256"))
                assert all(base["initial"][k] == other["initial"][k] for k in ("model","body","rng","obs"))
                assert base["evaluation"]["before"] == other["evaluation"]["before"]
                assert base["config"] == dict(other["config"], run_name="keep")
    def compare(first, second, metric):
        values = []
        for s in SEEDS:
            x = forecasts[s]["action"] if first == "rule" else first
            values.append(mean(metric(index[s,r,x]) - metric(index[s,r,second]) for r in REPEATS))
        return paired.contrast(values)
    contrasts = (("actor","keep"),("all","keep"),("all","actor"),("rule","keep"),("rule","actor"))
    effects = {f"{a}_minus_{b}": compare(a,b,lambda row:row["auc"]) for a,b in contrasts}
    early = {f"{a}_minus_{b}": compare(a,b,lambda row:row["windows"][0]["mean"]) for a,b in contrasts[:3]}
    final = {f"{a}_minus_{b}": compare(a,b,lambda row:row["evaluation"]["after"]["rate"]) for a,b in contrasts[:3]}
    lo, hi = effects["actor_minus_keep"]["ci95"]
    verdict = "benefit" if lo > MARGIN else "equivalent" if -MARGIN < lo and hi < MARGIN else "uncertain"
    return dict(effects=effects, early=early, final=final, verdict=verdict, matched_pairs=12)


def science():
    gate_path = OUT / "calibration/summary.json"
    forecast_path = OUT / "forecast.json"
    gate, forecasts = read(gate_path), read(forecast_path)
    assert gate["identity"] == forecasts["identity"] == contract() and gate["passed"]
    assert set(gate["samples"]) == set(ARMS) and all(passes(x) for x in gate["samples"].values())
    for rec in forecasts["records"]:
        for sample in rec["probes"]:
            path = OUT / "diagnostics" / f"s{rec['seed']}/r{sample['repeat']}/result.json"
            assert digest(path) == sample["result_sha256"]
    root = OUT / "science"
    queue = root / f"queue_{len(list(root.glob('queue_*'))):03d}"
    specs = [(root / f"s{s}/r{r}" / a, s, r, STICKY) for r in REPEATS for s in SEEDS for a in ARMS]
    with ProcessPoolExecutor(max_workers=2, initializer=runner.worker_init) as pool:
        rows = run_specs(pool, queue, specs, True, False)
    output = summarize(rows, forecasts["records"])
    atomic_json(OUT / "summary.json", dict(identity=contract(), rows=rows, gate_sha256=digest(gate_path),
                                          forecast_sha256=digest(forecast_path), **output))
    print("RESULT", output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate","forecast","science"))
    args = parser.parse_args()
    runner.worker_init()
    path = OUT / "dependency_manifest.json"
    if path.exists():
        assert read(path) == contract()
    else:
        atomic_json(path, contract())
    if args.phase == "calibrate":
        if not calibrate():
            raise SystemExit(1)
    elif args.phase == "forecast":
        forecast()
    else:
        science()


if __name__ == "__main__":
    main()
