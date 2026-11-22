"""Remove the original actor matrix from the gradient to the body."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from statistics import mean, median

import torch
from torch.nn import functional as F

from causal_trainability.ppo_minatar import ActorCritic
from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from scripts import sprint07_live_reward_match as match


live, runner = match.live, match.runner
OUT = match.ROOT / "runs/causal-trainability/sprint07_live_reward_route_v1"
ARCHIVE = match.ROOT / "research/results/sprint07-live-reward-match"
PROTOCOL = match.ROOT / "notes/sprint07_live_reward_route.md"


class RoutedLinear(torch.autograd.Function):
    """Use the full matrix in forward and its change since initialization for dL/dh."""

    @staticmethod
    def forward(ctx, hidden, weight, bias, original_weight):
        ctx.save_for_backward(hidden, weight, original_weight)
        return F.linear(hidden, weight, bias)

    @staticmethod
    def backward(ctx, delta):
        hidden, weight, original_weight = ctx.saved_tensors
        return delta @ (weight - original_weight), delta.T @ hidden, delta.sum(0), None


class RoutedPolicy(match.MatchedPolicy):
    def forward(self, obs):
        if not torch.is_grad_enabled():
            return super().forward(obs)
        hidden, _ = self.core.features(obs)
        actor = self.core.actor
        logits = RoutedLinear.apply(hidden, actor.weight, actor.bias, self.anchor.actor.weight)
        value = self.core.critic(hidden).squeeze(-1)
        with torch.no_grad():
            anchor_hidden, _ = self.anchor.features(obs)
            original = self.anchor.actor(anchor_hidden)
            reset = self.reset_actor(anchor_hidden)
        return reset + (logits - original), value


def wrapped(core):
    zero = {f"actor.{name}": torch.zeros_like(value) for name, value in core.actor.state_dict().items()}
    return RoutedPolicy(core, zero, "matched")


def initializer(folder, seed, repeat, arm, weights, cfg):
    assert arm == "route"
    agent, seeds = live.initial_learner(folder, seed, repeat, "keep", weights, cfg)
    agent.model = wrapped(agent.model)
    slots = {id(p) for group in agent.optimizer.param_groups for p in group["params"]}
    assert slots == {id(p) for p in agent.model.parameters() if p.requires_grad}
    return agent, seeds


@lru_cache(maxsize=1)
def archive():
    manifest = match.read(ARCHIVE / "manifest.json")
    assert all(digest(ARCHIVE / name) == sha for name, sha in manifest["files"].items())
    assert digest(match.OUT / "summary.json") == manifest["files"]["summary.json"]
    return match.read(ARCHIVE / "summary.json")


@lru_cache(maxsize=1)
def contract():
    source = dict(script=__file__, matched=match.__file__, live=live.__file__, runner=runner.__file__,
                  protocol=PROTOCOL, archive=ARCHIVE / "manifest.json",
                  reset_archive=match.PRIOR / "manifest.json")
    archive()
    match.prior_summary()
    return dict(files={name: digest(path) for name, path in source.items()}, revision=match.code_revision(),
                seeds=list(live.SEEDS), repeats=list(live.REPEATS), steps=live.STEPS)


def group(job, seed, repeat, sticky, source, logging, cal, sink, *, steps=live.STEPS):
    seal_path = job / "done.json"
    if seal_path.exists():
        seal = match.read(seal_path)
        folder = job / seal["attempt"]
        assert digest(folder / "result.json") == seal["sha256"]
        row = live.verify(folder, contract())
        assert match.verify_anchors(folder, row) == seal["anchor"]
    else:
        folder = job / f"attempt_{len(list(job.glob('attempt_*'))):03d}"
        row = live.run(folder, seed, repeat, sticky, source, "route", logging, cal, steps,
                       initializer=initializer, contract=contract())
        atomic_json(seal_path, dict(attempt=folder.name, sha256=digest(folder / "result.json"),
                                    anchor=match.verify_anchors(folder, row)))
        if not cal:
            print("ROUTE", seed, repeat, flush=True)
    expected = (seed, repeat, steps, logging, source[2])
    assert tuple(row[k] for k in ("seed", "repeat", "steps", "logging", "source_sha256")) == expected
    return sink.submit(dict, row, result_sha256=digest(folder / "result.json"))


def probe():
    generator = torch.Generator().manual_seed(71022)
    hidden = torch.randn(16, 32, generator=generator, requires_grad=True)
    original = torch.randn(5, 32, generator=generator)
    weight = (original + torch.randn(5, 32, generator=generator)).requires_grad_()
    bias = torch.randn(5, generator=generator, requires_grad=True)
    delta = torch.randn(16, 5, generator=generator)
    routed = RoutedLinear.apply(hidden, weight, bias, original)
    full = F.linear(hidden, weight, bias)
    grads = torch.autograd.grad(routed, (hidden, weight, bias), delta)
    reference = torch.autograd.grad(full, (hidden, weight, bias), delta)
    assert torch.equal(routed, full)
    assert torch.equal(grads[0], delta @ (weight - original))
    assert all(torch.equal(a, b) for a, b in zip(grads[1:], reference[1:], strict=True))
    weights, cfg, sha = runner.base.source_weights(100, True)
    cfg = dict(cfg, sticky_action_prob=.25, total_steps=4096)
    full_agent, a = match.initializer(OUT / "probe", 100, 0, "matched", weights, cfg)
    route_agent, b = initializer(OUT / "probe", 100, 0, "route", weights, cfg)
    assert a == b
    full_rollout, routed_rollout = full_agent.rollout(), route_agent.rollout()
    assert fingerprint(full_rollout) == fingerprint(routed_rollout)
    assert torch.equal(full_agent.generator.get_state(), route_agent.generator.get_state())
    atomic_json(OUT / "probe.json", dict(identity=contract(), passed=True, linear_gradient=True,
                                       source_sha256=sha, rollout=fingerprint(full_rollout), seeds=a))


def calibrate():
    probe()
    root = OUT / "calibration"
    attempt = root / f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    pairs = []
    with ProcessPoolExecutor(max_workers=2, initializer=runner.worker_init) as pool:
        warm = attempt / "warm"
        tasks = [(warm / f"s{s}", s, 9, .25) for s in (100, 101)]
        runner.run_concurrent(pool, warm, tasks, (True, False), True, run_group=partial(group, steps=4096))
        for repeat in (0, 1):
            flags = ((True, False), (False, True))
            if repeat:
                flags = tuple(reversed(flags))
            blocks = []
            for block, logging in enumerate(flags):
                stage = attempt / f"p{repeat}/b{block}"
                tasks = [(stage / f"s{s}", s, repeat, .25) for s in (100, 101)]
                blocks.append(runner.run_concurrent(pool, stage, tasks, logging, True, run_group=group)["rows"])
            fields = ("initial", "seeds", "first_rollout", "first_rng", "last_rollout", "learner", "raw_sha256",
                      "episode_curve")
            bit_equal = all(a[k] == b[k] for a, b in zip(*blocks, strict=True) for k in fields)
            samples = []
            for slot, (first, second) in enumerate(zip(*blocks, strict=True)):
                by_mode = {r["logging"]: r["seconds"] for r in (first, second)}
                samples.append(dict(slot=slot, on=by_mode[True], off=by_mode[False],
                                    overhead=by_mode[True] / by_mode[False] - 1))
            pair = dict(bit_equal=bit_equal, samples=samples)
            pairs.append(pair)
            atomic_json(attempt / f"p{repeat}/timing.json", pair)
            print("CAL", repeat, [round(100*s["overhead"], 2) for s in samples], bit_equal, flush=True)
    times = match.ratios(pairs)
    passed = all(r["bit_equal"] for r in pairs) and max(mean(times), median(times)) <= .05
    atomic_json(root / "summary.json", dict(identity=contract(), attempt=attempt.name, pairs=pairs,
                                          mean=mean(times), median=median(times), passed=passed))
    print("GATE", passed, flush=True)
    return passed


def gradient_check(checkpoint):
    batch, cfg = checkpoint["rollout"], checkpoint["config"]
    with torch.random.fork_rng(devices=[]):
        model = wrapped(ActorCritic(cfg))
        full = match.wrapped(ActorCritic(cfg))
    for branch in (model, full):
        branch.load_state_dict(checkpoint["model"])
    generator = torch.Generator()
    generator.set_state(checkpoint["generator"])
    size = len(batch["actions"]) // cfg["num_minibatches"]
    indices = torch.randperm(len(batch["actions"]), generator=generator)[:size]
    obs, actions = batch["obs"][indices], batch["actions"][indices]
    logits, values = model(obs)
    full_logits, full_values = full(obs)
    assert torch.equal(logits, full_logits) and torch.equal(values, full_values)
    adv = batch["advantages"][indices]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    logp = logits.log_softmax(-1).gather(1, actions[:, None]).flatten()
    ratio = (logp - batch["logprobs"][indices]).exp()
    assert torch.equal(ratio, torch.ones_like(ratio))
    clipped = ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"])
    loss = torch.maximum(-adv * ratio, -adv * clipped).mean()
    layers = model.layers()
    conv, fc, actor = (layers[name] for name in ("conv", "fc", "actor"))
    grads = torch.autograd.grad(loss, conv + fc + actor, retain_graph=True)
    assert all(not g.any() for g in grads[:len(conv) + len(fc)])
    # The value branch is independent of the custom actor derivative.
    critic_loss = F.mse_loss(values, batch["returns"][indices])
    full_critic_loss = F.mse_loss(full_values, batch["returns"][indices])
    critic_grads = torch.autograd.grad(critic_loss, conv + fc + layers["critic"])
    full_layers = full.layers()
    full_critic_grads = torch.autograd.grad(full_critic_loss,
                                          full_layers["conv"] + full_layers["fc"] + full_layers["critic"])
    assert all(torch.equal(a, b) for a, b in zip(critic_grads, full_critic_grads, strict=True))
    return dict(order_sha256=fingerprint(indices), actor_sha256=fingerprint(list(grads[-len(actor):])),
                critic_sha256=fingerprint(list(critic_grads)), actor_body_zero=True)


def summarize(rows):
    reference = {(r["seed"], r["repeat"]): r for r in archive()["rows"]}
    archived_checks = {(r["seed"], r["repeat"]): r for r in archive()["checks"]}
    index = {(r["seed"], r["repeat"]): r for r in rows}
    assert reference.keys() == archived_checks.keys() == index.keys()
    checks = []
    for key, route in sorted(index.items()):
        seed, repeat = key
        matched = reference[key]
        expected = archived_checks[key]
        for name in ("seeds", "source_sha256", "first_rollout", "first_rng", "initial"):
            assert route[name] == matched[name]
        assert route["config"] == dict(matched["config"], run_name="route")
        assert live.compact_eval(route["evaluation"]["before"]) == matched["evaluation"]["before"]
        path = OUT / f"science/s{seed}/r{repeat}"
        grads = gradient_check(match.start(path, route))
        assert all(grads[k] == expected["matched"][k] for k in ("actor_sha256", "order_sha256"))
        assert expected["matched"]["norms"]["conv"] > 0 and expected["matched"]["norms"]["fc"] > 0
        anchor = match.read(path / "done.json")["anchor"]
        assert anchor == expected["anchor"]
        checks.append(dict(seed=seed, repeat=repeat, same_first_rollout=True, same_value_gradient=True,
                           gradients=grads, matched_auc=matched["auc"], route_auc=route["auc"],
                           reset_auc=expected["auc"]["actor"], anchor=anchor,
                           matched_result_sha256=matched["result_sha256"], route_result_sha256=route["result_sha256"]))
    effects = {}
    for first, second in (("matched", "route"), ("route", "reset")):
        values = [mean(r[f"{first}_auc"] - r[f"{second}_auc"] for r in checks if r["seed"] == seed)
                  for seed in live.SEEDS]
        effects[f"{first}_minus_{second}"] = match.contrast(values)
    lo, hi = effects["matched_minus_route"]["ci95"]
    margin = match.MARGIN
    verdict = "uncertain"
    if lo > margin:
        verdict = "above_margin"
    elif hi < -margin:
        verdict = "below_negative_margin"
    elif lo > -margin and hi < margin:
        verdict = "equivalent_within_margin"
    return dict(effects=effects, verdict=verdict, margin=margin, checks=checks)


def science():
    gate_path, probe_path = OUT / "calibration/summary.json", OUT / "probe.json"
    gate, first = match.read(gate_path), match.read(probe_path)
    assert gate["passed"] and first["passed"] and gate["identity"] == first["identity"] == contract()
    times = match.ratios(gate["pairs"])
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
    atomic_json(OUT / "summary.json", dict(identity=contract(), gate_sha256=digest(gate_path),
                                         probe_sha256=digest(probe_path), rows=compact, **result))
    print("RESULT", result["effects"], result["verdict"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "science"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    manifest = OUT / "dependency_manifest.json"
    if manifest.exists():
        assert match.read(manifest) == contract()
    else:
        atomic_json(manifest, contract())
    if args.phase == "calibrate":
        if not calibrate():
            raise SystemExit(1)
    else:
        science()


if __name__ == "__main__":
    main()
