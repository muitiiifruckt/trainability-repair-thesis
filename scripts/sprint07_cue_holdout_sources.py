"""Train fresh, paired histories for the retention-constrained holdout."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import torch

from causal_trainability.telemetry import code_revision, config_hash
from scripts import sprint07_cue_reversal as prior

age, runner = prior.age, prior.runner
read, digest, fingerprint, atomic_json = age.read, age.digest, age.fingerprint, age.atomic_json
ROOT = age.ROOT
OUT = ROOT / "runs/causal-trainability/sprint07_cue_holdout_sources_v1"
PROTOCOL = ROOT / "notes/sprint07_cue_retention_holdout.md"
SEEDS = tuple(range(700,706))
HISTORIES = age.SOURCES


@lru_cache(maxsize=1)
def contract():
    paths = dict(script=__file__,protocol=PROTOCOL,source=age.__file__,environment=age.cue.__file__,
                 prior=prior.__file__,training_gate=age.OUT / "calibration/summary.json")
    _,gate_sha = prior.training_gate()
    return dict(files={k:digest(p) for k,p in paths.items()}, revision=code_revision(),
                source_contract=age.contract(), gate_sha256=gate_sha,
                seeds=list(SEEDS), histories=list(HISTORIES), steps=age.TRAIN)


@lru_cache(maxsize=1)
def archive():
    manifest = read(OUT / "dependency_manifest.json")
    book = read(OUT / "sources.json")
    assert book["identity"] == manifest
    assert manifest["seeds"] == list(SEEDS) and manifest["histories"] == list(HISTORIES) and manifest["steps"] == age.TRAIN
    assert manifest["files"] == contract()["files"] and manifest["gate_sha256"] == contract()["gate_sha256"]
    assert manifest["revision"]["files"] == contract()["revision"]["files"]
    records = {(r["seed"],r["goal"]):r for r in book["rows"]}
    assert len(records) == len(book["rows"]) == len(SEEDS)*len(HISTORIES)
    return records,manifest


@lru_cache(maxsize=3)
def source_pair(seed):
    archived,manifest = archive()
    states,rows = {},{}
    for h in HISTORIES:
        folder,row = age.source_path(OUT / "sources" / f"s{seed}" / h)
        assert row == archived[seed,h] and row["identity"] == manifest["source_contract"]
        assert row["steps"] == age.TRAIN and row["logging"] and config_hash(row["config"]) == row["config_sha256"]
        for name in ("artifacts","checkpoints"):
            assert digest(folder / f"{name}.jsonl") == row[f"{name}_sha256"]
        path = folder / "final.pt"
        assert digest(path) == row["final_sha256"]
        states[h] = torch.load(path,weights_only=True,map_location="cpu")
        assert fingerprint(states[h]) == row["final_fingerprint"]
        rows[h] = row
    assert fingerprint(states["native"]["theta0"]) == fingerprint(states["useful"]["theta0"])
    assert all(rows["native"][k]==rows["useful"][k] for k in ("first_exogenous","seeds","initial"))
    return states,rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    runner.worker_init()
    path = OUT / "dependency_manifest.json"
    if not path.exists():
        atomic_json(path,contract())
    assert read(path) == contract()
    jobs = [(OUT / "sources" / f"s{s}" / h,s,h,age.TRAIN,True) for s in SEEDS for h in HISTORIES]
    with ProcessPoolExecutor(max_workers=2,initializer=runner.worker_init) as pool:
        rows = age.launch(pool,jobs,age.source)
    assert len(rows) == len(jobs)
    for s in SEEDS:
        age.source_pair(OUT / "sources",s)
    atomic_json(OUT / "sources.json",dict(identity=contract(), rows=rows))
    for s in SEEDS:
        source_pair(s)
    print("SOURCE_BOOK",len(rows),digest(OUT / "sources.json"),flush=True)


if __name__ == "__main__":
    main()
