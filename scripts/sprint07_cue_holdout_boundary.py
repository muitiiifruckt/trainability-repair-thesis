"""Re-evaluate the two missed resets near the retention threshold on new seeds.

The cases were selected after the main outcome. This check keeps the trained
checkpoints fixed and measures variation from separate evaluation trajectories.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

import torch

from causal_trainability.ppo_minatar import seed_of
from scripts import sprint07_cue_holdout_live as e

OUT = e.source.ROOT / "research/results/sprint07-cue-retention-holdout"
SEEDS = (701, 703)
EVAL_REPEATS = range(4)


def checkpoint(seed, repeat, arm):
    folder,row=e.age.source_path(e.OUT/"science"/f"s{seed}/r{repeat}"/arm)
    path=folder/"final.pt"
    assert e.digest(path)==row["final_sha256"]
    final=torch.load(path,weights_only=True,map_location="cpu")
    assert e.fingerprint(final)==row["final_fingerprint"]
    body={k.removeprefix("core."):v for k,v in final["model"].items() if k.startswith(("core.conv.","core.fc."))}
    return body,row


def evaluate(seed, repeat):
    states,_=e.source.source_pair(seed)
    original=states["useful"]["model"]
    keep,keep_row=checkpoint(seed,repeat,"useful")
    reset,reset_row=checkpoint(seed,repeat,"reset")
    assert set(keep)==set(reset)=={k for k in original if k.startswith(("conv.","fc."))}
    cfg=reset_row["config"]
    folder=e.OUT/"boundary_reevaluation"/f"s{seed}/r{repeat}"
    rng=torch.get_rng_state().clone()
    with torch.random.fork_rng(devices=[]):
        agent=e.live.PPO(cfg,folder)
    results=[]
    for idx in EVAL_REPEATS:
        seeds={k:seed_of("s07-cue-holdout-boundary",seed,repeat,idx,k) for k in ("eval_env","eval_cue","eval_policy")}
        values={}
        for tag,body in (("source",{}),("keep",keep),("reset",reset)):
            agent.model.load_state_dict(original|body)
            values[tag]=e.live.evaluate(folder,cfg,agent.model,seeds,e.GOAL,None,old=True)
        results.append(dict(seed_values=seeds,values=values))
    assert torch.equal(torch.get_rng_state(),rng)
    return dict(seed=seed,repeat=repeat,results=results,
                checkpoint_sha256={"keep":keep_row["final_sha256"],"reset":reset_row["final_sha256"]})


def retention(rows):
    original=mean(row["values"]["source"]["rate"] for row in rows)
    assert original>0
    return {a:mean(row["values"][a]["rate"] for row in rows)/original for a in ("keep","reset")}


def main():
    manifest=e.read(OUT/"manifest.json")
    sha=manifest["files"]["summary.json"]
    assert e.digest(e.OUT/"summary.json")==sha
    tasks=[(n,r) for n in SEEDS for r in e.REPEATS]
    with ProcessPoolExecutor(max_workers=2,initializer=e.runner.worker_init) as pool:
        rows=e.age.launch(pool,tasks,evaluate)
    data={(x["seed"],x["repeat"]):x["results"] for x in rows}
    assert len(data)==len(tasks)==len(rows)
    result={n:dict(repeats=[retention(data[n,r]) for r in e.REPEATS],
                   combined=retention([x for r in e.REPEATS for x in data[n,r]])) for n in SEEDS}
    e.atomic_json(OUT/"boundary_reevaluation.json",dict(exploratory=True,rows=rows,relative_retention=result,
                  live_summary_sha256=sha,script_sha256=e.digest(__file__),evaluations=len(rows)*len(EVAL_REPEATS)*3))
    print("BOUNDARY",json.dumps(result),flush=True)


if __name__=="__main__":
    main()
