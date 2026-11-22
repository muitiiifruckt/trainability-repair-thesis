"""Rescore sprint 05 models on separately generated fixed-policy rollouts."""
from collections import defaultdict
from math import sqrt
from statistics import mean, stdev

import torch

from causal_trainability import common_batch_v2 as engine
from causal_trainability.ppo_minatar import ActorCritic
from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.sprint04_pilot import fingerprint
from causal_trainability.telemetry import ROOT, code_revision, record_artifact
from scripts.sprint07_transfer import read


ARCHIVE = ROOT / "runs/causal-trainability/sprint05_common_exception_20261116"
PUBLISHED = ROOT / "research/results/sprint05/common_batch_summary.json"
OUT = ROOT / "runs/causal-trainability/sprint07_s05_heldout_v2"
PROTOCOL = ROOT / "notes/sprint07_s05_heldout.md"
NAMESPACE = "s07-s05-out-of-batch"


def score_group(h, repeat, archive_identity, hashes, folder):
    history = f"breakout_cnn_s{h}"
    original = ARCHIVE / history / f"repeat{repeat}"
    seal = read(original / "result.json")
    attempt = original / seal["attempt"]
    source = read(attempt / "manifest.json")
    fresh, aged, sources = engine.sources(history)
    assert source["identity"] == archive_identity and source["sources"] == sources
    global_rng = torch.get_rng_state().clone()
    cfg, batch, _, seeds, _ = engine.prepare(history, repeat, NAMESPACE, fresh, folder)
    assert cfg == source["config"] and all(seeds[k] != source["seeds"][k] for k in seeds)
    batch_sha = fingerprint(batch)
    assert batch_sha != source["batch_sha256"]
    folder.mkdir(parents=True, exist_ok=True)
    batch_file = folder / "evaluation_batch.pt"
    if batch_file.exists():
        assert fingerprint(torch.load(batch_file, weights_only=True)) == batch_sha
    else:
        torch.save(batch, batch_file)
        record_artifact(folder, batch_file, "heldout_common_batch")
    with torch.random.fork_rng(devices=[]):
        model = ActorCritic(cfg)
    cells = {}
    for name in engine.CELLS:
        body, _ = name.split("_", 1)
        path = attempt / name / "result.json"
        result_sha = digest(path)
        assert result_sha == seal["hashes"][name] == hashes[str(path.relative_to(ARCHIVE)).replace("\\", "/")]
        training = engine.verified(path)
        assert training["batch_sha256"] == source["batch_sha256"]
        model.load_state_dict(fresh["theta0"] if body == "fresh" else aged["model"])
        engine.zero_heads(model)
        before = engine.objective(model, batch, cfg)
        final = torch.load(path.parent / "final.pt", weights_only=True)
        model.load_state_dict(final["model"])
        after = engine.objective(model, batch, cfg)
        cells[name] = dict(before=before, after=after, training_before=training["before"],
                           training_after=training["after"], training_result_sha256=result_sha,
                           training_final_sha256=digest(path.parent / "final.pt"))
    assert max(c["before"]["total"] for c in cells.values()) - min(c["before"]["total"] for c in cells.values()) <= 1e-7
    assert fingerprint(batch) == batch_sha and torch.equal(global_rng, torch.get_rng_state())
    return dict(history=h, repeat=repeat, config=cfg, seeds=seeds, sources=sources,
                training_batch_sha256=source["batch_sha256"], evaluation_batch_fingerprint=batch_sha,
                evaluation_batch_sha256=digest(batch_file), cells=cells)


def contrasts(rows):
    output = {}
    for mode in ("full", "head_only"):
        for metric in ("policy", "total"):
            for prefix in ("", "training_"):
                differences = defaultdict(list)
                gains = {body: [] for body in ("fresh", "aged")}
                for row in rows:
                    for body in gains:
                        cell = row["cells"][f"{body}_{mode}"]
                        gains[body].append(cell[prefix + "before"][metric] - cell[prefix + "after"][metric])
                    differences[row["history"]].append(gains["fresh"][-1] - gains["aged"][-1])
                values = [mean(differences[h]) for h in range(6)]
                m = mean(values)
                half = 2.570581835636314 * stdev(values) / sqrt(len(values))
                output[f"{prefix or 'heldout_'}{mode}_{metric}"] = dict(
                    mean=m, ci95=[m - half, m + half], per_history=values,
                    mean_gains={body: mean(v) for body, v in gains.items()})
    return output


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    published = read(PUBLISHED)
    archive_identity = published["identity"]
    current = engine.identity()
    assert archive_identity["protocols"] == current["protocols"]
    assert all(current["files"].get(path) == sha for path, sha in archive_identity["files"].items())
    contract = dict(revision=code_revision(), script_sha256=digest(__file__), protocol_sha256=digest(PROTOCOL),
                    archive_identity=archive_identity, archive_summary=digest(PUBLISHED), namespace=NAMESPACE)
    manifest = OUT / "dependency_manifest.json"
    if manifest.exists():
        assert read(manifest) == contract
    else:
        atomic_json(manifest, contract)
    hashes = {k.replace("\\", "/"): v for k, v in published["inputs_sha256"].items()}
    rows = []
    for h in range(6):
        for repeat in range(3):
            rows.append(score_group(h, repeat, archive_identity, hashes, OUT / f"s{h}" / f"repeat{repeat}"))
        print("RESCORED", h, flush=True)
    output = contrasts(rows)
    atomic_json(OUT / "summary.json", dict(dependencies=contract, manifest_sha256=digest(manifest),
                                           rows=rows, contrasts=output))
    print(output["heldout_full_policy"], flush=True)


if __name__ == "__main__":
    main()
