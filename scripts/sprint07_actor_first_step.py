"""Score the first PPO actor step analytically, without changing model weights."""
from statistics import mean, stdev

import torch
from torch.nn import functional as F

from causal_trainability.hybrids import targets
from causal_trainability.ppo_minatar import ActorCritic, seed_of
from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import ROOT, code_revision, config_hash, record_artifact
from scripts.sprint07_actor_only import DYNAMICS, REPEATS, collect, source_weights
from scripts.sprint07_start_policy_rule import SEEDS
from scripts.sprint07_transfer import read


OUT = ROOT / "runs/causal-trainability/sprint07_actor_first_step_v1"
PROTOCOL = ROOT / "notes/sprint07_actor_first_step.md"
TARGETS = ("zero", "trained")
BODIES = ("fresh", "aged")


def normalize(x):
    assert x.var() > 1e-8
    return (x - x.mean()) / (x.std() + 1e-8)


def value_model(cfg, weights):
    with torch.random.fork_rng(devices=[]):
        model = ActorCritic(cfg)
    model.load_state_dict(weights)
    return model


def first_step(features, actions, advantages, classes, cfg):
    # The log ratio is zero before learning, so clipping is locally inactive.
    weighted = (F.one_hot(actions, classes) - 1 / classes) * (-advantages[:, None] / len(actions))
    gw, gb = weighted.T @ features, weighted.sum(dim=0)
    weights = torch.zeros_like(gw, requires_grad=True)
    bias = torch.zeros_like(gb, requires_grad=True)
    logp = F.linear(features, weights, bias).log_softmax(-1)
    ratio = (logp.gather(1, actions[:, None]).squeeze(1) + logp.new_tensor(classes).log()).exp()
    objective = torch.maximum(-advantages * ratio, -advantages * ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"])).mean()
    reference = torch.autograd.grad(objective, (weights, bias))
    for observed, expected in zip((gw, gb), reference, strict=True):
        torch.testing.assert_close(observed, expected, rtol=1e-4, atol=1e-7)
    norm = float(torch.linalg.vector_norm(torch.cat((gw.flatten(), gb))))
    clip = min(1., cfg["max_grad_norm"] / (norm + 1e-6))
    step = [(-cfg["lr"] * g / (g.abs() + cfg["adam_eps"])) for g in (gw * clip, gb * clip)]
    return step, norm


def score(features, batch, advantages, step, cfg):
    logits = F.linear(features, *step)
    actions = batch["actions"][:, None]
    ratio = (logits.log_softmax(-1).gather(1, actions).squeeze(1) - batch["logprobs"]).exp()
    loss = torch.maximum(-advantages * ratio, -advantages * ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"]))
    gain = (-advantages).mean() - loss.mean()
    linear_gain = (advantages * (logits.gather(1, actions).squeeze(1) - logits.mean(dim=-1))).mean()
    return dict(gain=float(gain), linear_gain=float(linear_gain),
                clip_fraction=float(((ratio - 1).abs() > cfg["clip"]).float().mean()))


def group(path, seed, repeat, sticky, source, manifest_sha):
    weights, source_cfg, source_sha = source
    if (path / "result.json").exists():
        result = read(path / "result.json")
        assert result["manifest_sha256"] == manifest_sha and result["source_sha256"] == source_sha
        assert digest(path / "inputs.pt") == result["inputs_sha256"]
        return result
    cfg = dict(source_cfg, sticky_action_prob=sticky, num_steps=256, total_steps=2048,
               update_epochs=2, vf_coef=0., ent_coef=0.)
    evaluation_cfg = dict(cfg, num_steps=1024, total_steps=8192)
    seeds = {split: {kind: seed_of("s07-actor-probe", "science", seed, repeat, split, kind)
                    for kind in ("environment", "policy")} for split in ("train", "evaluation")}
    order_seed = seed_of("s07-actor-probe", "science", seed, repeat, "order")
    global_rng = torch.get_rng_state().clone()
    train = collect(cfg, path, weights["theta0"], seeds["train"])
    evaluation = collect(evaluation_cfg, path, weights["theta0"], seeds["evaluation"])
    batches = (train, evaluation)
    before_sha = [fingerprint(x) for x in batches]
    order = torch.randperm(len(train["obs"]), generator=torch.Generator().manual_seed(order_seed))
    idx = order[:len(order) // cfg["num_minibatches"]]
    models = {k: value_model(cfg, weights[source]) for k, source in zip(BODIES, ("theta0", "model"), strict=True)}
    initial_models = {k: fingerprint(model.state_dict()) for k, model in models.items()}
    advantages = dict(zero=[b["advantages"] for b in batches],
                      trained=[targets(models["aged"], b, cfg)[0] for b in batches])
    results, steps = {}, {}
    for name, model in models.items():
        with torch.no_grad():
            feat_train = model.features(train["obs"][idx])[0]
            feat_eval = torch.cat([model.features(batch)[0] for batch in evaluation["obs"].split(1024)])
        results[name], steps[name] = {}, {}
        for target_name, (train_adv, eval_adv) in advantages.items():
            step, norm = first_step(feat_train, train["actions"][idx], normalize(train_adv[idx]), cfg["num_actions"], cfg)
            results[name][target_name] = dict(score(feat_eval, evaluation, normalize(eval_adv), step, cfg),
                gradient_norm=norm, step_sha256=fingerprint(step), features_rms=float(feat_train.square().mean().sqrt()))
            steps[name][target_name] = step
    assert torch.equal(global_rng, torch.get_rng_state()) and before_sha == [fingerprint(x) for x in batches]
    assert initial_models == {k: fingerprint(model.state_dict()) for k, model in models.items()}
    path.mkdir(parents=True, exist_ok=True)
    inputs = path / "inputs.pt"
    torch.save(dict(train=train, evaluation=evaluation, theta0=weights["theta0"],
                    advantages=advantages, steps=steps, first_batch_indices=idx), inputs)
    record_artifact(path, inputs, "actor_first_step_inputs")
    result = dict(seed=seed, repeat=repeat, sticky=sticky, source_sha256=source_sha, manifest_sha256=manifest_sha,
                  config=cfg, config_sha256=config_hash(cfg), evaluation_config_sha256=config_hash(evaluation_cfg),
                  seeds=seeds, order_seed=order_seed, inputs_sha256=digest(inputs), batches=before_sha,
                  advantages_sha256=fingerprint(advantages), actions=[fingerprint(batch["actions"]) for batch in batches],
                  results=results)
    atomic_json(path / "result.json", result)
    return result


def contrasts(rows):
    index = {(r["seed"], r["repeat"], r["sticky"]): r for r in rows}
    result = {}
    for target in TARGETS:
        nested = {p: [[index[s, r, p]["results"]["fresh"][target]["gain"] -
                        index[s, r, p]["results"]["aged"][target]["gain"] for r in REPEATS]
                       for s in SEEDS] for p in DYNAMICS}
        shifts = [[b - a for a, b in zip(unchanged, changed, strict=True)]
                  for unchanged, changed in zip(nested[.10], nested[.25], strict=True)]
        for name, diffs in (("original", nested[.10]), ("changed", nested[.25]), ("shift_interaction", shifts)):
            values = [mean(v) for v in diffs]
            m = mean(values)
            half = 2.570581835636314 * stdev(values) / len(values) ** .5
            result[f"{target}_{name}"] = dict(mean=m, ci95=[m - half, m + half], per_history=values)
    return result


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    contract = dict(revision=code_revision(), script_sha256=digest(__file__), protocol_sha256=digest(PROTOCOL),
                    shared_runner_sha256=digest(ROOT / "scripts/sprint07_actor_only.py"), seeds=list(SEEDS),
                    repeats=list(REPEATS), dynamics=list(DYNAMICS), targets=list(TARGETS))
    manifest = OUT / "dependency_manifest.json"
    if manifest.exists():
        assert read(manifest) == contract
    else:
        atomic_json(manifest, contract)
    rows = []
    for seed in SEEDS:
        source = source_weights(seed, False)
        for repeat in REPEATS:
            pair = [group(OUT / f"s{seed}/r{repeat}/p{p}", seed, repeat, p, source, digest(manifest))
                    for p in DYNAMICS]
            assert pair[0]["actions"] == pair[1]["actions"]
            rows.extend(pair)
        print("SCORED", seed, flush=True)
    result = contrasts(rows)
    atomic_json(OUT / "summary.json", dict(identity=contract, manifest_sha256=digest(manifest), rows=rows, contrasts=result))
    print(result, flush=True)


if __name__ == "__main__":
    main()
