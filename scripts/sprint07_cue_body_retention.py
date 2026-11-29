"""Measure compatibility of adapted PPO bodies with their original heads.

Exploratory follow-up after observing the new-task results. No training updates.
Use equal evaluation seeds to compare the archived source and both adapted cores
after attaching the same original actor and critic. The training anchor is absent
from these counterfactual evaluations.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import torch

from scripts import sprint07_cue_body_reset as e

PUBLISHED = e.age.ROOT / "research/results/sprint07-cue-body-reset"
OUT = e.age.ROOT / "runs/causal-trainability/sprint07_cue_body_retention_v1"


@lru_cache(maxsize=1)
def archive():
    manifest = e.read(PUBLISHED / "manifest.json")
    raw = e.OUT / "summary.json"
    assert e.digest(raw) == manifest["files"]["summary.json"]
    rows = e.read(raw)["rows"]
    return {(x["seed"],x["repeat"],x["arm"]):x for x in rows}


def core(seed, repeat, arm):
    folder,row = e.age.source_path(e.OUT / "science" / f"s{seed}/r{repeat}" / arm)
    assert row == archive()[seed,repeat,arm]
    path = folder / "final.pt"
    assert e.digest(path) == row["final_sha256"]
    payload = torch.load(path,weights_only=True,map_location="cpu")
    assert e.fingerprint(payload) == row["final_fingerprint"]
    return {k.removeprefix("core."):v for k,v in payload["model"].items() if k.startswith(("core.conv.","core.fc."))}


def evaluate(seed, repeat):
    _,sources,_ = e.sources(seed,False)
    folder = OUT / f"s{seed}/r{repeat}"
    row = archive()[seed,repeat,"reset"]
    cfg,seeds = row["config"],row["seeds"]
    rng = torch.get_rng_state().clone()
    with torch.random.fork_rng(devices=[]):
        agent = e.live.PPO(cfg,folder)
    reset = core(seed,repeat,"reset")
    histories = {}
    for h in e.HISTORIES:
        original = sources[h][0]["model"]
        keep = core(seed,repeat,h)
        assert set(keep)==set(reset)=={k for k in original if k.startswith(("conv.","fc."))}
        goal = "reversed" if h == "useful" else "novel"
        out = {}
        for tag,body in (("source",{}),("keep",keep),("reset",reset)):
            agent.model.load_state_dict(original | body)
            out[tag] = e.live.evaluate(folder,cfg,agent.model,seeds,goal,None,old=True)
        assert all(torch.equal(value,agent.model.state_dict()[k]) for k,value in original.items() if k.startswith("actor."))
        histories[h] = out
    assert torch.equal(torch.get_rng_state(),rng)
    return dict(seed=seed,repeat=repeat,histories=histories,seeds=seeds)


def main():
    proof = e.read(PUBLISHED / "manifest.json")
    tasks = [(s,r) for r in e.REPEATS for s in e.SEEDS]
    with ProcessPoolExecutor(max_workers=2,initializer=e.runner.worker_init) as pool:
        rows = e.age.launch(pool,tasks,evaluate)
    data = {(x["seed"],x["repeat"]):x["histories"] for x in rows}
    assert set(data)==set(tasks)
    stat = e.cue.fixed.baseline.interval
    effects = {h:{key:{f"{a}_minus_{b}":stat([[data[s,r][h][a][key]-data[s,r][h][b][key]
                                             for r in e.REPEATS] for s in e.SEEDS])
                        for a,b in (("keep","reset"),("keep","source"),("reset","source"))}
                  for key in ("score","rate")} for h in e.HISTORIES}
    result = dict(exploratory=True,rows=rows,effects=effects,live_summary_sha256=proof["files"]["summary.json"],
                  script_sha256=e.digest(__file__),evaluations=3*len(e.HISTORIES)*len(rows))
    e.atomic_json(PUBLISHED / "old_head_compatibility.json",result)
    print(json.dumps(effects),flush=True)


if __name__ == "__main__":
    main()
