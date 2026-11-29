"""Replay equal-training-budget decisions with separately scored midpoints."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from statistics import mean, stdev

import torch

from causal_trainability.ppo_minatar import seed_of
from causal_trainability.telemetry import code_revision
from scripts import sprint07_cue_holdout_live as live

PROTOCOL=live.source.ROOT/"notes/sprint07_cue_early_retention.md"
OUT=live.source.ROOT/"runs/causal-trainability/sprint07_cue_early_retention_v1"
ARCHIVE=live.source.ROOT/"research/results/sprint07-cue-retention-holdout"
PILOT=live.probe.PILOT/"old_head_compatibility.json"
SEEDS,REPEATS,HISTORIES,ARMS=live.SEEDS,live.REPEATS,live.HISTORIES,live.ARMS
MID,END,EVAL,FLOOR=16,32,8192,.85
ACTIONS=("keep","reset")
RULES=("frozen_full","frozen_half","switch","both_halves")


@lru_cache(maxsize=1)
def archive():
    manifest=live.read(ARCHIVE/"manifest.json")
    raw=live.OUT/"summary.json"
    decisions=live.OUT/"decisions_before_live.json"
    assert live.digest(raw)==manifest["files"]["summary.json"]
    assert live.digest(decisions)==manifest["files"]["decisions_before_live.json"]
    rows=live.read(raw)["rows"]
    by={(r["seed"],r["repeat"],r["arm"]):r for r in rows}
    assert len(by)==len(rows)==len(SEEDS)*len(REPEATS)*len(ARMS)
    decision={(q["seed"],q["history"]):q["actions"]["cheap"] for q in live.read(decisions)["cases"]}
    return by,decision,manifest


@lru_cache(maxsize=1)
def contract():
    paths=dict(script=__file__,protocol=PROTOCOL,archive=ARCHIVE/"manifest.json",pilot=PILOT,
               body=live.pilot.__file__,live=live.__file__,reward=live.live.__file__,source=live.source.__file__)
    return dict(files={k:live.digest(p) for k,p in paths.items()},revision=code_revision(),
                seeds=list(SEEDS),repeats=list(REPEATS),mid=MID,end=END,eval_steps=EVAL,floor=FLOOR)


def snapshots(seed, repeat, arm):
    folder,row=live.age.source_path(live.OUT/"science"/f"s{seed}/r{repeat}"/arm)
    assert row==archive()[0][seed,repeat,arm]
    index=folder/"artifacts.jsonl"
    assert live.digest(index)==row["artifacts_sha256"]
    files={x["path"]:x["sha256"] for x in map(json.loads,index.read_text(encoding="utf-8").splitlines())}
    data={}
    for point in (MID,END):
        path=f"snapshots/{arm}_u{point}.pt"
        assert live.digest(folder/path)==files[path]
        saved=torch.load(folder/path,weights_only=True,map_location="cpu")
        assert saved["update"]==point
        data[point]=dict(model=saved["model"],sha256=files[path])
    final=folder/"final.pt"
    assert live.digest(final)==row["final_sha256"]
    reference=torch.load(final,weights_only=True,map_location="cpu")
    assert live.fingerprint(reference["model"])==live.fingerprint(data[END]["model"])
    return data,row


def eval_seeds(seed,repeat,stream):
    return {k:seed_of("s07-early-retention",seed,repeat,stream,k) for k in ("env","cue","policy")}


def rollout(agent,model,seeds,mode):
    agent.model=model
    if mode=="new":
        agent.envs=live.live.reward_vec(agent.cfg,seeds["env"],seeds["cue"],live.GOAL)
    else:
        agent.envs=live.cue.CueVec(agent.cfg,seeds["env"],seeds["cue"],mode=="useful")
    agent.obs=torch.tensor(agent.envs.observations())
    agent.generator.manual_seed(seeds["policy"])
    batch=agent.rollout()
    if mode=="new":
        expected=live.live.labels(batch["obs"],live.GOAL)==batch["actions"]
        assert torch.equal(expected.float(),batch["raw_rewards"])
    rewards=batch["raw_rewards"]
    assert rewards.numel()==EVAL and torch.equal(rewards,rewards.round())
    return dict(reward=int(rewards.sum()),
                trajectory=live.fingerprint({k:batch[k] for k in ("obs","actions","raw_rewards","dones")}))


def core_state(state):
    return {k.removeprefix("core."):v for k,v in state.items() if k.startswith(("core.conv.","core.fc."))}


def evaluate(seed,repeat):
    path=OUT/"eval"/f"s{seed}"/f"r{repeat}.json"
    if path.exists():
        row=live.read(path)
        assert row["identity"]==contract() and (row["seed"],row["repeat"])==(seed,repeat)
        return row
    states,_=live.source.source_pair(seed)
    models={a:snapshots(seed,repeat,a) for a in ARMS}
    cfg=dict(models["reset"][1]["config"],num_steps=EVAL//8,total_steps=EVAL)
    assert cfg["num_envs"]==8
    rng=torch.get_rng_state().clone()
    with torch.random.fork_rng(devices=[]):
        agent=live.live.PPO(cfg,path.parent)
        plain=live.live.PPO(cfg,path.parent).model
        delta=live.pilot.UniformDelta(live.live.PPO(cfg,path.parent).model)
    streams={name:eval_seeds(seed,repeat,name) for name in ("a","b","new")}
    assert len(set(tuple(x.values()) for x in streams.values()))==len(streams)
    old={}
    for h in HISTORIES:
        original=states[h]["model"]
        keys={k for k in original if k.startswith(("conv.","fc."))}
        plain.load_state_dict(original)
        origin={s:rollout(agent,plain,streams[s],h) for s in ("a","b")}
        variants={}
        for a,arm in (("keep",h),("reset","reset")):
            mid=core_state(models[arm][0][MID]["model"])
            final=core_state(models[arm][0][END]["model"])
            assert set(mid)==set(final)==keys
            plain.load_state_dict(original|mid)
            early={s:rollout(agent,plain,streams[s],h) for s in ("a","b")}
            plain.load_state_dict(original|final)
            variants[a]=dict(mid=early,end=rollout(agent,plain,streams["b"],h))
        old[h]=dict(source=origin,arms=variants)
    new={}
    for a,(snaps,_) in models.items():
        new[a]={}
        for p in (MID,END):
            delta.load_state_dict(snaps[p]["model"])
            new[a][str(p)]=rollout(agent,delta,streams["new"],"new")
    assert torch.equal(torch.get_rng_state(),rng)
    result=dict(identity=contract(),seed=seed,repeat=repeat,streams=streams,old=old,new=new,
                prefix_auc={a:mean(r["windows"][:2]) for a,(_,r) in models.items()},
                snapshot_sha256={a:{str(p):v["sha256"] for p,v in snaps.items()} for a,(snaps,_) in models.items()})
    live.atomic_json(path,result)
    print("EARLY_RETENTION",seed,repeat,flush=True)
    return result


def pilot_feasibility():
    x=live.read(PILOT)
    by={(q["seed"],q["repeat"]):q["histories"] for q in x["rows"]}
    return {h:{a:mean(mean(by[s,r][h][a]["rate"] for r in REPEATS)>=FLOOR*mean(by[s,r][h]["source"]["rate"] for r in REPEATS)
                           for s in live.pilot.SEEDS) for a in ACTIONS} for h in HISTORIES}


def interval(values):
    assert len(values)==len(SEEDS)
    m=mean(values)
    half=2.570581835636314*stdev(values)/len(values)**.5
    return dict(mean=m,ci95=[m-half,m+half],per_history=values)


def summarize(rows):
    data={(r["seed"],r["repeat"]):r for r in rows}
    assert len(data)==len(rows)==len(SEEDS)*len(REPEATS)
    decisions=archive()[1]
    priors=pilot_feasibility()
    comparison={rule:{"tp":0,"tn":0,"fp":0,"fn":0} for rule in ("early","pilot")}
    agreement=[]
    cases={}
    for s,h in product(SEEDS,HISTORIES):
        default=decisions[s,h]
        alt=next(a for a in ACTIONS if a!=default)
        selected={rule:[] for rule in RULES}
        oracles=[]
        records=[]
        for r in REPEATS:
            row=data[s,r]
            old=row["old"][h]
            old_a,old_b=(old["source"][stream]["reward"] for stream in ("a","b"))
            assert old_a>0 and old_b>0
            early={a:old["arms"][a]["mid"]["a"]["reward"]/old_a for a in ACTIONS}
            early_b={a:old["arms"][a]["mid"]["b"]["reward"]/old_b for a in ACTIONS}
            final={a:old["arms"][a]["end"]["reward"]/old_b for a in ACTIONS}
            for a in ACTIONS:
                truth=final[a]>=FLOOR
                tests=dict(early=early[a]>=FLOOR,pilot=priors[h][a]>=.5)
                for rule,p in tests.items():
                    comparison[rule][("t" if p==truth else "f")+("p" if p else "n")]+=1
                agreement.append((early[a]>=FLOOR)==(early_b[a]>=FLOOR))
            candidate=max(ACTIONS,key=lambda a:(early[a]>=FLOOR,
                              row["prefix_auc"][h if a=="keep" else "reset"] if early[a]>=FLOOR else early[a],a=="keep"))
            switch=early[default]<FLOOR and priors[h][alt]>=.5
            choices=dict(frozen_full=(default,END),frozen_half=(default,MID),
                         switch=(alt,MID) if switch else (default,END),both_halves=(candidate,MID))

            def endpoint(a,p):
                arm=h if a=="keep" else "reset"
                val=old["arms"][a]["end"] if p==END else old["arms"][a]["mid"]["b"]
                return dict(action=a,update=p,old=val["reward"],source=old_b,new=row["new"][arm][str(p)]["reward"]/EVAL)
            for rule,(a,p) in choices.items():
                selected[rule].append(endpoint(a,p))
            oracles.append([endpoint(a,MID) for a in ACTIONS])
            records.append(dict(repeat=r,early=early,early_independent=early_b,final=final))

        def score(endpoints):
            retained=sum(x["old"] for x in endpoints)/sum(x["source"] for x in endpoints)
            new=mean(x["new"] for x in endpoints)
            return dict(retention=retained,new_accuracy=new,eligible=retained>=FLOOR,
                        score=new if retained>=FLOOR else 0.,endpoints=endpoints)
        cases[s,h]=dict(seed=s,history=h,checks=records,rules={name:score(ep) for name,ep in selected.items()},
                        prefix_oracle=max(score(ep)["score"] for ep in product(*oracles)))
    results={}
    for rule in RULES:
        outcomes=[q["rules"][rule] for q in cases.values()]
        diffs=[mean(cases[s,h]["rules"][rule]["score"]-cases[s,h]["rules"]["frozen_full"]["score"] for h in HISTORIES) for s in SEEDS]
        results[rule]=dict(score=mean(x["score"] for x in outcomes),new_accuracy=mean(x["new_accuracy"] for x in outcomes),
                           eligible=sum(x["eligible"] for x in outcomes),delta=interval(diffs))
    cost=dict(frozen_full=dict(training=32768,old_branch_evaluations=0),frozen_half=dict(training=16384,old_branch_evaluations=0),
              switch=dict(training=32768,old_branch_evaluations=EVAL),both_halves=dict(training=32768,old_branch_evaluations=2*EVAL))
    for rule,v in cost.items():
        v["source_evaluation_if_uncached"]=EVAL if rule in ("switch","both_halves") else 0
    return dict(pilot_feasibility=priors,classification=comparison,midpoint_threshold_agreement=dict(matches=sum(agreement),total=len(agreement)),
                policies=results,cost=cost,cases=list(cases.values()),prefix_oracle=mean(q["prefix_oracle"] for q in cases.values()))


def main():
    identity=contract()
    path=OUT/"dependency_manifest.json"
    if not path.exists():
        live.atomic_json(path,identity)
    assert live.read(path)==identity
    tasks=[(s,r) for s in SEEDS for r in REPEATS]
    with ProcessPoolExecutor(max_workers=2,initializer=live.runner.worker_init) as pool:
        rows=live.age.launch(pool,tasks,evaluate)
    result=summarize(rows)
    live.atomic_json(OUT/"summary.json",dict(identity=identity,rows=rows,**result))
    print("EARLY_RESULT",json.dumps({k:result[k] for k in ("classification","midpoint_threshold_agreement","policies","prefix_oracle")}),flush=True)


if __name__=="__main__":
    main()
