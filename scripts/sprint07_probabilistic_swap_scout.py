"""Screen strengths of one stochastic action swap on frozen Breakout policies."""
import json
from time import perf_counter

import numpy as np
import torch
from minatar import Environment

from causal_trainability.ppo_minatar import ActorCritic, evaluate, observation, seed_of
from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import ROOT, code_revision, config_hash
from scripts import sprint07_transfer as transfer


OUT = ROOT / "runs/causal-trainability/sprint07_probabilistic_swap_scout_v1"
PROTOCOL = ROOT / "notes/sprint07_probabilistic_swap_scout.md"
SWAP = [0, 3, 2, 1, 4, 5]
LEVELS = list(range(21))
BLOCKS = (0, 1)
EPISODES = 30


def probe(model, cfg, seeds, level):
    generator = torch.Generator().manual_seed(seeds["policy"])
    returns = []
    for env_seed, swap_seed in zip(seeds["environment"], seeds["swap"], strict=True):
        env = Environment(cfg["game"], sticky_action_prob=cfg["sticky_action_prob"],
                          difficulty_ramping=cfg["difficulty_ramping"])
        env.seed(env_seed)
        env.reset()
        swap_rng = np.random.RandomState(swap_seed)
        total = 0
        with torch.no_grad():
            for _ in range(cfg["episode_cap"]):
                logits, _ = model(torch.tensor(observation(env, cfg)[None]))
                action = int(torch.multinomial(torch.softmax(logits, -1), 1, generator=generator))
                proposed = SWAP[action] if swap_rng.rand() < level / 20 else action
                reward, done = env.act(proposed)
                assert reward in (0, 1)
                total += int(reward)
                if done:
                    break
        returns.append(total)
    return returns


def assess(rows):
    results = []
    for level in LEVELS:
        pairs = [[(sum(block["returns"][0]), sum(block["returns"][level])) for block in row["blocks"]]
                 for row in rows]
        low = [row["seed"] for row, p in zip(rows, pairs, strict=True)
               if all(before > 0 and 5 * after < 2 * before for before, after in p)]
        high = [row["seed"] for row, p in zip(rows, pairs, strict=True)
                if all(before > 0 and 5 * after > 3 * before for before, after in p)]
        ratios = [[after / before if before else None for before, after in p] for p in pairs]
        choices = [["reset" if 2 * after < before else "keep" for before, after in p] for p in pairs]
        results.append(dict(level=level, probability=level / 20, retention=ratios, choices=choices,
                            low=low, high=high, eligible=min(len(low), len(high)) >= 2))
    return results


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    transfer.gate()
    contract = dict(script_sha256=digest(__file__), protocol_sha256=digest(PROTOCOL),
                    revision=code_revision(), source_identity=transfer.identity(),
                    seeds=list(transfer.SEEDS), levels=LEVELS, perm=SWAP, blocks=list(BLOCKS), episodes=EPISODES)
    manifest = OUT / "dependency_manifest.json"
    if manifest.exists():
        assert transfer.read(manifest) == contract
    else:
        atomic_json(manifest, contract)
    rows, hashes = [], {}
    for seed in transfer.SEEDS:
        started = perf_counter()
        out, source = transfer.sealed(seed, "source", 0)
        cfg = source["config"]
        assert cfg["sticky_action_prob"] == .10 and not cfg.get("shift")
        path = OUT / f"s{seed}.json"
        metadata = dict(seed=seed, source_sha256=source["final_sha256"], config=cfg,
                        manifest_sha256=digest(manifest),
                        configs_sha256=[config_hash(dict(cfg, swap=SWAP, swap_probability=p / 20)) for p in LEVELS])
        if path.exists():
            row = transfer.read(path)
            assert all(row[k] == v for k, v in metadata.items())
        else:
            weights = torch.load(out / "final.pt", weights_only=True, map_location="cpu")
            with torch.random.fork_rng(devices=[]):
                model = ActorCritic(cfg)
            model.load_state_dict(weights["model"])
            initial = fingerprint(model.state_dict())
            global_rng = torch.get_rng_state().clone()
            blocks = []
            for block in BLOCKS:
                seeds = {name: [seed_of("s07-probabilistic-swap", name, seed, block, ep)
                                for ep in range(EPISODES)] for name in ("environment", "swap")}
                seeds["policy"] = seed_of("s07-probabilistic-swap", "policy", seed, block)
                returns = [probe(model, cfg, seeds, level) for level in LEVELS]
                endpoints = [cfg, dict(cfg, shift=dict(kind="actions", perm=SWAP))]
                for point, returns_at_point in zip(endpoints, (returns[0], returns[-1]), strict=True):
                    expected = evaluate(model, point, seeds["environment"],
                                        torch.Generator().manual_seed(seeds["policy"]))
                    assert expected == sum(returns_at_point) / EPISODES
                blocks.append(dict(block=block, seeds=seeds, returns=returns))
            assert fingerprint(model.state_dict()) == initial and torch.equal(global_rng, torch.get_rng_state())
            row = dict(metadata, blocks=blocks, seconds=perf_counter() - started)
            atomic_json(path, row)
        rows.append(row)
        hashes[path.name] = digest(path)
        print("SCOUT", seed, flush=True)
    results = assess(rows)
    eligible = sorted((r for r in results if r["eligible"]),
                      key=lambda r: (-min(len(r["low"]), len(r["high"])),
                                     -len(r["low"]) - len(r["high"]), r["level"]))
    selected = eligible[0]["probability"] if eligible else None
    atomic_json(OUT / "summary.json", dict(dependencies=contract, manifest_sha256=digest(manifest),
                observations=rows, observations_sha256=hashes, results=results, selected=selected))
    print(json.dumps(dict(eligible=len(eligible), selected=selected)), flush=True)


if __name__ == "__main__":
    main()
