"""Audit action relabeling invariance of the archived, first-step actor probe."""
from statistics import mean

import torch

from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import ROOT, code_revision
from scripts.sprint07_actor_first_step import first_step, normalize, score, value_model
from scripts.sprint07_actor_only import source_weights
from scripts.sprint07_transfer import read


ARCHIVE = ROOT / "runs/causal-trainability/sprint07_actor_first_step_v1"
LIVE = ROOT / "research/results/sprint07-start-policy-rule"
OUT = ROOT / "runs/causal-trainability/sprint07_actor_permutation_audit_v1"


def relabel(batch, permutation):
    actions = permutation.argsort()[batch["actions"]]
    assert torch.equal(permutation[actions], batch["actions"])
    return dict(batch, actions=actions)


def evaluate(row, model_weights, permutation):
    history, repeat, sticky = row["seed"], row["repeat"], row["sticky"]
    path = ARCHIVE / f"s{history}/r{repeat}/p{sticky}/inputs.pt"
    assert digest(path) == row["inputs_sha256"]
    original = torch.load(path, weights_only=True, map_location="cpu")
    train, heldout = original["train"], original["evaluation"]
    assert row["batches"] == [fingerprint(train), fingerprint(heldout)]
    train_relabel, heldout_relabel = (relabel(batch, permutation) for batch in (train, heldout))
    assert train["logprobs"].unique().numel() == heldout["logprobs"].unique().numel() == 1
    idx = original["first_batch_indices"]
    assert fingerprint(original["advantages"]) == row["advantages_sha256"]
    cfg = row["config"]
    outputs = []
    for body, key in (("fresh", "theta0"), ("aged", "model")):
        model = value_model(cfg, model_weights[key])
        with torch.no_grad():
            train_features = model.features(train["obs"][idx])[0]
            eval_features = torch.cat([model.features(obs)[0] for obs in heldout["obs"].split(1024)])
        for target, (train_adv, eval_adv) in original["advantages"].items():
            archived_step = original["steps"][body][target]
            archived = row["results"][body][target]
            assert fingerprint(archived_step) == archived["step_sha256"]
            step, _ = first_step(train_features, train_relabel["actions"][idx], normalize(train_adv[idx]),
                                 len(permutation), cfg)
            max_update_error = max(float((a - b[permutation]).abs().max()) for a, b in zip(step, archived_step, strict=True))
            observed = score(eval_features, heldout_relabel, normalize(eval_adv), step, cfg)
            gain_error = abs(observed["gain"] - archived["gain"])
            assert max_update_error < 1e-7 and gain_error < 1e-7
            assert observed["clip_fraction"] == archived["clip_fraction"]
            outputs.append(dict(body=body, target=target, original_gain=archived["gain"],
                                relabel_gain=observed["gain"], gain_error=gain_error, max_update_error=max_update_error))
    return dict(seed=history, repeat=repeat, inputs_sha256=row["inputs_sha256"], outcomes=outputs)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source = read(ARCHIVE / "summary.json")
    assert digest(ARCHIVE / "dependency_manifest.json") == source["manifest_sha256"]
    live_path = LIVE / "summary.json"
    assert digest(live_path) == read(LIVE / "manifest.json")["files"]["summary.json"]
    live = read(live_path)
    rows = []
    histories = []
    for probe in live["probes"]:
        seed = probe["seed"]
        outputs = [x for x in live["records"] if x["seed"] == seed and x["condition"] == "actions"]
        assert len(outputs) == 2
        maps = [x["arms"][arm]["config"]["shift"]["perm"] for x in outputs for arm in ("keep", "reset")]
        assert all(maps[0] == x for x in maps)
        permutation = torch.tensor(maps[0])
        assert sorted(permutation.tolist()) == list(range(len(permutation)))
        model_weights, _, source_sha = source_weights(seed, False)
        groups = [x for x in source["rows"] if x["sticky"] == .10 and x["seed"] == seed]
        assert len(groups) == 3 and all(x["source_sha256"] == source_sha == probe["source_sha256"] for x in groups)
        rows.extend(evaluate(row, model_weights, permutation) for row in groups)
        histories.append(dict(seed=seed, source_sha256=source_sha, action_permutation=maps[0],
                              live_return_fraction=probe["values"]["actions"] / probe["values"]["source"],
                              live_reset_effect=mean(x["arms"]["reset"]["auc"] - x["arms"]["keep"]["auc"] for x in outputs)))
        print("AUDIT", seed, flush=True)
    scores = [x for r in rows for x in r["outcomes"]]
    summary = dict(revision=code_revision(), script_sha256=digest(__file__),
                   first_step_sha256=digest(ARCHIVE / "summary.json"), live_sha256=digest(live_path), histories=histories,
                   compared=len(scores), gain_error=max(x["gain_error"] for x in scores),
                   update_error=max(x["max_update_error"] for x in scores), rows=rows)
    atomic_json(OUT / "summary.json", summary)
    print({k: summary[k] for k in ("compared", "gain_error", "update_error")}, flush=True)


if __name__ == "__main__":
    main()
