"""Screen fixed Breakout action maps on development policies, without training."""
import json
from itertools import permutations
from time import perf_counter

import torch
from minatar import Environment

from causal_trainability.ppo_minatar import ActorCritic, evaluate, seed_of
from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import ROOT, code_revision, config_hash
from scripts import sprint07_transfer as transfer
from scripts.sprint07_start_policy_rule import select


OUT = ROOT / "runs/causal-trainability/sprint07_action_map_scout_v1"
PROTOCOL = ROOT / "notes/sprint07_action_map_scout.md"
EPISODES = 30
ORIGINAL = (1, 3)


def action_maps(count):
    aliases = [a for a in range(count) if a not in ORIGINAL]
    for left, right in permutations(range(count), 2):
        remaining = iter(aliases)
        mapping = [1 if a == left else 3 if a == right else next(remaining) for a in range(count)]
        yield (left, right), dict(kind="actions", perm=mapping)


def assess_maps(maps, rows):
    results = []
    for index, (pair, shift) in enumerate(maps):
        if pair == ORIGINAL:
            continue
        ratios = [row["values"][index] / row["before"] if row["before"] > 0 else None for row in rows]
        choices = [select(row["before"], row["values"][index]) for row in rows]
        low = sum(r < .4 for r in ratios if r is not None)
        high = sum(r > .6 for r in ratios if r is not None)
        results.append(dict(pair=list(pair), shift=shift, retention=ratios, choices=choices,
                            low=low, high=high, eligible=min(low, high) >= 2))
    return results


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    env = Environment("breakout", sticky_action_prob=.10)
    assert env.minimal_action_set() == [0, *ORIGINAL] and env.num_actions() == 6
    maps = list(action_maps(env.num_actions()))
    original = [pair for pair, _ in maps].index(ORIGINAL)
    assert maps[original][1]["perm"] == list(range(env.num_actions()))
    contract = dict(script_sha256=digest(__file__), protocol_sha256=digest(PROTOCOL),
                    revision=code_revision(), source_identity=transfer.identity(), seeds=list(transfer.SEEDS),
                    episodes=EPISODES, maps=[dict(pair=list(pair), shift=shift) for pair, shift in maps])
    transfer.gate()
    manifest = OUT / "dependency_manifest.json"
    if manifest.exists():
        assert transfer.read(manifest) == contract
    else:
        atomic_json(manifest, contract)
    rows = []
    hashes = {}
    for seed in transfer.SEEDS:
        path = OUT / f"s{seed}.json"
        source_path, source = transfer.sealed(seed, "source", 0)
        cfg = source["config"]
        assert cfg["sticky_action_prob"] == .10 and not cfg.get("shift")
        cfgs = [cfg if pair == ORIGINAL else dict(cfg, shift=shift) for pair, shift in maps]
        seeds = [seed_of("s07-action-map-scout-env", seed, i) for i in range(EPISODES)]
        policy_seed = seed_of("s07-action-map-scout-policy", seed)
        metadata = dict(seed=seed, source_sha256=source["final_sha256"],
                        manifest_sha256=digest(manifest), config=cfg,
                        configs_sha256=[config_hash(c) for c in cfgs], environment_seeds=seeds,
                        policy_seed=policy_seed)
        if path.exists():
            row = transfer.read(path)
            assert all(row[k] == v for k, v in metadata.items())
        else:
            started = perf_counter()
            weights = torch.load(source_path / "final.pt", weights_only=True, map_location="cpu")
            with torch.random.fork_rng(devices=[]):
                model = ActorCritic(cfg)
            model.load_state_dict(weights["model"])
            initial = fingerprint(model.state_dict())
            global_rng = torch.get_rng_state().clone()
            values = [evaluate(model, c, seeds, torch.Generator().manual_seed(policy_seed)) for c in cfgs]
            assert fingerprint(model.state_dict()) == initial and torch.equal(global_rng, torch.get_rng_state())
            row = dict(metadata, before=values[original], values=values, seconds=perf_counter() - started)
            atomic_json(path, row)
        assert len(row["values"]) == len(maps) and row["before"] == row["values"][original]
        rows.append(row)
        hashes[path.name] = digest(path)
        print("SCOUT", seed, flush=True)
    results = assess_maps(maps, rows)
    eligible = sorted((r for r in results if r["eligible"]),
                      key=lambda r: (-min(r["low"], r["high"]), -r["low"] - r["high"], r["pair"]))
    selected = eligible[0]["pair"] if eligible else None
    summary = dict(dependencies=contract, manifest_sha256=digest(manifest), observations=rows,
                   observations_sha256=hashes, results=results, selected=selected)
    atomic_json(OUT / "summary.json", summary)
    print(json.dumps(dict(eligible=len(eligible), selected=selected)), flush=True)


if __name__ == "__main__":
    main()
