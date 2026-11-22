"""Compare the first functional actor update with preserved or reset Adam state."""
from statistics import mean, stdev

import torch
from torch.nn import functional as F

from causal_trainability.ppo_minatar import PPO, VecMinAtar, seed_of
from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import ROOT, code_revision, config_hash, record_artifact
from scripts import sprint07_start_policy_rule as sources
from scripts.sprint07_actor_first_step import normalize, value_model
from scripts.sprint07_actor_permutation_audit import LIVE
from scripts.sprint07_transfer import SOURCE_STEPS, read


OUT = ROOT / "runs/causal-trainability/sprint07_actor_adam_audit_v1"
PLAN = ROOT / "notes/sprint07_actor_adam_audit.md"
CASES = ("sticky", "actions")
REPEATS = (0, 1, 2)


def snapshot(seed):
    folder, result = sources.sealed(seed, "source", "source", 0)
    path = folder / f"snapshots/source_u{SOURCE_STEPS // 1024}.pt"
    saved = torch.load(path, weights_only=True, map_location="cpu")
    final = torch.load(folder / "final.pt", weights_only=True, map_location="cpu")
    assert fingerprint(saved["model"]) == fingerprint(final["model"])
    return saved, result["config"], result["final_sha256"], digest(path)


def collect(cfg, weights, seeds, folder):
    with torch.random.fork_rng(devices=[]):
        ppo = PPO(cfg, folder)
    ppo.model.load_state_dict(weights)
    ppo.envs = VecMinAtar(cfg, seeds["environment"])
    ppo.obs = torch.tensor(ppo.envs.observations())
    ppo.generator.manual_seed(seeds["policy"])
    return ppo.rollout()


def adam_direction(gradients, states, settings):
    beta1, beta2 = settings["betas"]
    direction = []
    for grad, state in zip(gradients, states, strict=True):
        if state:
            t = int(state["step"]) + 1
            m = state["exp_avg"].lerp(grad, 1 - beta1)
            v = state["exp_avg_sq"] * beta2 + grad.square() * (1 - beta2)
        else:
            t, m, v = 1, grad * (1 - beta1), grad.square() * (1 - beta2)
        step_size = settings["lr"] / (1 - beta1 ** t)
        denominator = v.sqrt() / (1 - beta2 ** t) ** .5 + settings["eps"]
        direction.append(-step_size * m / denominator)
    return direction


def surrogate(logits, batch, idx, advantages, clip):
    a = batch["actions"][idx, None]
    ratio = (logits.log_softmax(-1).gather(1, a).squeeze(1) - batch["logprobs"][idx]).exp()
    loss = torch.maximum(-advantages * ratio, -advantages * ratio.clamp(1 - clip, 1 + clip))
    return loss.mean(), ratio


def evaluate(model, train, heldout, states, cfg, settings, order):
    idx = order[:len(order) // cfg["num_minibatches"]]
    w, b = model.actor.weight, model.actor.bias
    with torch.no_grad():
        x = model.features(train["obs"][idx])[0]
        ev = torch.cat([model.features(obs)[0] for obs in heldout["obs"].split(1024)])
    before = (fingerprint(model.state_dict()), fingerprint(states))
    train_loss, ratio = surrogate(F.linear(x, w, b), train, idx, normalize(train["advantages"][idx]), cfg["clip"])
    torch.testing.assert_close(ratio, torch.ones_like(ratio), rtol=0., atol=1e-5)
    grads = torch.autograd.grad(train_loss, (w, b))
    flat = torch.cat([g.flatten() for g in grads])
    gradient_norm = float(flat.norm())
    grad_scale = min(1., cfg["max_grad_norm"] / (gradient_norm + 1e-6))
    clipped = [g * grad_scale for g in grads]
    directions = {name: adam_direction(clipped, buffers, settings)
                  for name, buffers in (("keep", states), ("reset", ({}, {})))}
    adv = normalize(heldout["advantages"])
    with torch.no_grad():
        base, ratio = surrogate(F.linear(ev, w, b), heldout, slice(None), adv, cfg["clip"])
        torch.testing.assert_close(ratio, torch.ones_like(ratio), rtol=0., atol=1e-5)
        results = {}
        for name, (dw, db) in directions.items():
            after, ratio = surrogate(F.linear(ev, w + dw, b + db), heldout, slice(None), adv, cfg["clip"])
            results[name] = dict(gain=float(base - after), norm=float(torch.cat((dw.flatten(), db)).norm()),
                                 clip_fraction=float(((ratio - 1).abs() > cfg["clip"]).float().mean()),
                                 step_sha256=fingerprint([dw, db]))
    stale_m = torch.cat([s["exp_avg"].flatten() for s in states])
    cosine = float(F.cosine_similarity(stale_m, flat, dim=0))
    assert before == (fingerprint(model.state_dict()), fingerprint(states))
    return results, directions, dict(gradient_norm=gradient_norm, momentum_cosine=cosine)


def case(job, seed, repeat, condition, source, shift, manifest_sha):
    saved, base, source_sha, snapshot_sha = source
    if (job / "result.json").exists():
        row = read(job / "result.json")
        assert (row["source_sha256"], row["snapshot_sha256"], row["manifest_sha256"]) == (source_sha, snapshot_sha, manifest_sha)
        assert row["inputs_sha256"] == digest(job / "inputs.pt")
        return row
    cfg = dict(base, sticky_action_prob=.25 if condition == "sticky" else .10, num_steps=256, total_steps=2048)
    if condition == "actions":
        cfg["shift"] = shift
    evaluation_cfg = dict(cfg, num_steps=1024, total_steps=8192)
    seeds = {split: {k: seed_of("s07-adam-audit", seed, repeat, split, k) for k in ("environment", "policy")}
             for split in ("train", "evaluation")}
    order_seed = seed_of("s07-adam-audit", seed, repeat, "order")
    before_rng = torch.get_rng_state().clone()
    train = collect(cfg, saved["model"], seeds["train"], job)
    evaluation = collect(evaluation_cfg, saved["model"], seeds["evaluation"], job)
    batches = [fingerprint(x) for x in (train, evaluation)]
    assert batches[0] != batches[1]
    model = value_model(cfg, saved["model"])
    names = tuple(dict(model.named_parameters()))
    settings, = saved["optimizer"]["param_groups"]
    assert settings["lr"] == cfg["lr"] and settings["eps"] == cfg["adam_eps"] and not settings["weight_decay"] and not settings["amsgrad"]
    slots = dict(zip(names, settings["params"], strict=True))
    states = [saved["optimizer"]["state"][slots[f"actor.{p}"]] for p in ("weight", "bias")]
    order = torch.randperm(len(train["obs"]), generator=torch.Generator().manual_seed(order_seed))
    results, directions, metrics = evaluate(model, train, evaluation, states, cfg, settings, order)
    assert torch.equal(before_rng, torch.get_rng_state()) and batches == [fingerprint(x) for x in (train, evaluation)]
    job.mkdir(parents=True, exist_ok=True)
    inputs = job / "inputs.pt"
    torch.save(dict(train=train, evaluation=evaluation, order=order, directions=directions), inputs)
    record_artifact(job, inputs, "saved_actor_adam_counterfactuals")
    row = dict(seed=seed, repeat=repeat, condition=condition, source_sha256=source_sha, snapshot_sha256=snapshot_sha,
               manifest_sha256=manifest_sha, inputs_sha256=digest(inputs), train_config=cfg,
               config_sha256=[config_hash(c) for c in (cfg, evaluation_cfg)], seeds=seeds, order_seed=order_seed,
               results=results, metrics=metrics, batches=batches, adam_steps=[int(s["step"]) for s in states])
    atomic_json(job / "result.json", row)
    return row


def summarize(rows):
    indexed = {(r["seed"], r["condition"], r["repeat"]): r["results"] for r in rows}
    per_history = {c: [mean(indexed[s, c, r]["reset"]["gain"] - indexed[s, c, r]["keep"]["gain"] for r in REPEATS)
                       for s in sources.SEEDS] for c in CASES}
    per_history["actions_minus_sticky"] = [a - b for a, b in zip(per_history["actions"], per_history["sticky"], strict=True)]
    scores = {}
    for key, values in per_history.items():
        m = mean(values)
        half = 2.570581835636314 * stdev(values) / len(values) ** .5
        scores[key] = dict(mean=m, ci95=[m - half, m + half], per_history=values)
    return scores


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    live_path = LIVE / "summary.json"
    assert digest(live_path) == read(LIVE / "manifest.json")["files"]["summary.json"]
    live = read(live_path)
    manifest = OUT / "dependency_manifest.json"
    contract = dict(revision=code_revision(), script_sha256=digest(__file__), plan_sha256=digest(PLAN),
                    live_sha256=digest(live_path), cases=list(CASES), seeds=list(sources.SEEDS), repeats=list(REPEATS))
    if manifest.exists():
        assert read(manifest) == contract
    else:
        atomic_json(manifest, contract)
    rows = []
    for seed in sources.SEEDS:
        source = snapshot(seed)
        maps = [x["arms"][arm]["config"]["shift"] for x in live["records"] if x["seed"] == seed and x["condition"] == "actions"
                for arm in ("keep", "reset")]
        assert len(maps) == 4 and all(maps[0] == shift for shift in maps)
        assert source[2] == next(p["source_sha256"] for p in live["probes"] if p["seed"] == seed)
        for condition in CASES:
            for repeat in REPEATS:
                rows.append(case(OUT / f"s{seed}/{condition}/r{repeat}", seed, repeat, condition, source, maps[0], digest(manifest)))
        print("ADAM", seed, flush=True)
    summary = dict(identity=contract, rows=rows, contrasts=summarize(rows), manifest_sha256=digest(manifest))
    atomic_json(OUT / "summary.json", summary)
    print(summary["contrasts"], flush=True)


if __name__ == "__main__":
    main()
