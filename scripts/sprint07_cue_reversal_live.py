"""Evaluate frozen repair decisions on live novel and reversed cue tasks."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from causal_trainability import hybrids
from causal_trainability.ppo_minatar import PPO, seed_of
from causal_trainability.telemetry import Telemetry, code_revision, config_hash, record_artifact
from scripts import sprint07_cue_adapter as adapter, sprint07_cue_reversal as reversal

age,cue,runner = reversal.age,reversal.cue,reversal.runner
live = adapter.live
read,digest,atomic_json,fingerprint = age.read,age.digest,age.atomic_json,age.fingerprint
OUT = age.ROOT/"runs/causal-trainability/sprint07_cue_reversal_live_v1"
PUBLISHED = age.ROOT/"research/results/sprint07-cue-reversal"
PROTOCOL = age.ROOT/"notes/sprint07_cue_reversal_live.md"
GOALS,SEEDS,TECH,REPEATS = reversal.GOALS,reversal.SEEDS,reversal.TECH,reversal.REPEATS
ARMS,STEPS,MARGIN = ("adapter","full"),live.STEPS,.02


class ReversedGame(cue.CueGame):
    def act(self, action):
        reward = action == (cue.LEFT if self.cue else cue.RIGHT)
        _, terminal = super().act(action)
        return float(reward), terminal


class ReversedVec(cue.CueVec):
    def __init__(self, cfg, seed, cue_seed):
        cue.VecMinAtar.__init__(self,cfg,seed)
        self.envs = [ReversedGame(env,seed_of("cue-lane",cue_seed,i),True) for i,env in enumerate(self.envs)]


def reward_vec(cfg,seed,cue_seed,g):
    return ReversedVec(cfg,seed,cue_seed) if g=="reversed" else cue.CueVec(cfg,seed,cue_seed,True)


def labels(obs,g):
    label = cue.labels(obs)
    return cue.LEFT+cue.RIGHT-label if g=="reversed" else label


class Agent(PPO):
    def __init__(self, cfg, folder):
        super().__init__(cfg,folder)
        self.raw = []

    def rollout(self):
        batch = super().rollout()
        expected = (labels(batch["obs"],self.cfg["cue_mapping"])==batch["actions"]).to(torch.uint8)
        assert torch.equal(expected.float(),batch["raw_rewards"])
        self.raw.append(expected)
        return batch


@lru_cache(maxsize=1)
def archive():
    manifest = read(PUBLISHED/"manifest.json")
    for n,h in manifest["files"].items():
        assert digest(PUBLISHED/n) in {h,manifest["git_lf_files"][n]}
    summary_path = reversal.OUT/"summary.json"
    assert digest(summary_path)==manifest["raw_summary_sha256"]
    m = read(summary_path)
    plan = read(PUBLISHED/"decisions_before_live.json")
    assert plan["eligible"] and m["live_eligible"] and plan["diagnosis_summary_sha256"]==digest(summary_path)
    assert plan["choices"]==m["choices"] and plan["disagreements"]==m["disagreements"]
    book = read(reversal.OUT/"sources.json")
    assert digest(reversal.OUT/"sources.json")==m["sources_sha256"] and book["identity"]==m["identity"]
    sources = {(r["seed"],r["goal"]):r for r in book["rows"]}
    probes = {(r["seed"],r["repeat"]):r for r in m["rows"]}
    assert len(sources)==len(probes)==12
    return sources,probes,plan


@lru_cache(maxsize=1)
def contract():
    deps = dict(script=__file__,protocol=PROTOCOL,adapter=adapter.__file__,reversal=reversal.__file__,
                age=age.__file__,cue=cue.__file__,prior=PUBLISHED/"manifest.json")
    return dict(files={k:digest(p) for k,p in deps.items()},revision=code_revision(),seeds=list(SEEDS),
                shifts=list(GOALS),arms=list(ARMS),repeats=list(REPEATS),steps=STEPS,margin=MARGIN)


@lru_cache(maxsize=4)
def source(seed,g,technical):
    goal = reversal.SOURCE_GOAL[g]
    if technical:
        states,rows = reversal.sources(seed,True)
        return states[goal],rows[goal]
    folder,r = age.source_path(reversal.OUT/"sources"/f"s{seed}"/goal)
    assert r==archive()[0][seed,goal] and r["steps"]==age.TRAIN and r["logging"]
    path = folder/"final.pt"
    assert digest(path)==r["final_sha256"]
    payload = torch.load(path,weights_only=True,map_location="cpu")
    assert fingerprint(payload)==r["final_fingerprint"]
    return payload,r


def make_agent(folder,seed,repeat,g,arm,src):
    weights,row = src
    cfg = dict(row["config"],total_steps=STEPS,run_name=arm,run_kind="s07_cue_reversal_live",cue_mapping=g,
               telemetry_every=16, snapshot_fractions=[0.,.5,1.],checkpoint_fractions=[0.,1.])
    seeds = {k:seed_of("cue-reversal-live",seed,repeat,k) for k in ("environment","cue","policy","eval_env","eval_cue","eval_policy")}
    with torch.random.fork_rng(devices=[]):
        agent = Agent(cfg,folder)
    agent.model.load_state_dict(weights["model"])
    agent.theta0 = weights["theta0"]
    agent.model.actor.load_state_dict({k[6:]:v for k,v in agent.theta0.items() if k.startswith("actor.")})
    if arm=="adapter":
        for n,p in agent.model.named_parameters():
            if n.startswith(adapter.retention.BODY):
                p.requires_grad_(False)
        agent.model = adapter.Adapted(agent.model)
        params = [p for p in agent.model.parameters() if p.requires_grad]
        agent.optimizer = torch.optim.Adam(params,lr=cfg["lr"],eps=cfg["adam_eps"])
    agent.envs = reward_vec(cfg,seeds["environment"],seeds["cue"],g)
    agent.obs = torch.tensor(agent.envs.observations())
    agent.generator.manual_seed(seeds["policy"])
    return agent,seeds


def physics():
    cfg = dict(cue.CFG,episode_cap=31)
    seed,aux,actions = (seed_of("cue-reversal-live-physics",k) for k in ("env","cue","actions"))
    envs = [reward_vec(cfg,seed,aux,g) for g in GOALS]
    rng = np.random.RandomState(actions)
    timeouts = terminals = 0
    for _ in range(512):
        a,b = (x.observations() for x in envs)
        assert np.array_equal(a,b)
        act = rng.randint(cfg["num_actions"],size=cfg["num_envs"])
        u,v = [e.step(act) for e in envs]
        assert np.array_equal(u[1],v[1]) and u[2].keys()==v[2].keys()
        assert all(np.array_equal(u[2][k],v[2][k]) for k in u[2])
        for g,result in zip(GOALS,(u,v),strict=True):
            expected = labels(torch.tensor(a),g).numpy()==act
            assert np.array_equal(expected,result[0])
        timeouts += len(u[2])
        terminals += int(u[1].sum())-len(u[2])
    assert 0<timeouts and 0<terminals
    atomic_json(OUT/"physics.json",dict(transitions=512*cfg["num_envs"],timeouts=timeouts,terminals=terminals,
                                                        seed=seed,cue_seed=aux,action_seed=actions))


def reference(seed,repeat):
    folder,row = age.source_path(reversal.OUT/"science"/f"s{seed}/r{repeat}")
    assert row==archive()[1][seed,repeat]
    path = folder/"inputs.pt"
    assert digest(path)==row["inputs_sha256"]
    data = torch.load(path,weights_only=True,map_location="cpu")
    return data["batches"][-1]["obs"]


def evaluate(folder,cfg,model,seeds,g,obs,old=False):
    cfg = dict(cfg,num_steps=1024,total_steps=live.EVAL_STEPS)
    with torch.random.fork_rng(devices=[]):
        agent = PPO(cfg,folder)
    agent.model = model
    env,c = seeds["eval_env"],seeds["eval_cue"]
    agent.envs = cue.CueVec(cfg,env,c,g=="reversed") if old else reward_vec(cfg,env,c,g)
    agent.obs = torch.tensor(agent.envs.observations())
    agent.generator.manual_seed(seeds["eval_policy"])
    result = agent.rollout()
    if old:
        return dict(rate=float(result["raw_rewards"].mean()),score=mean(v[0] for v in agent.envs.finished),
                    traj=fingerprint({k:result[k] for k in ("obs","actions","raw_rewards","dones","next_obs")}))
    return dict(rate=float(result["raw_rewards"].mean()),cue=reversal.orient(cue.score(model,obs,False),g))


def verify(folder,row):
    assert row["identity"]==contract() and config_hash(row["config"])==row["config_sha256"]
    for stem in ("artifacts","checkpoints"):
        path = folder/f"{stem}.jsonl"
        assert digest(path)==row[f"{stem}_sha256"]
        items = {x["path"]:x["sha256"] for x in map(json.loads,path.read_text(encoding="utf-8").splitlines())}
        assert all(digest(folder/p)==h for p,h in items.items())
        if stem=="checkpoints":
            assert set(items)=={"checkpoints/age0.00.pt","checkpoints/age1.00.pt"}
        else:
            assert {"theta0.pt","final.pt","raw_rewards.pt"}<=items.keys() and items["final.pt"]==row["final_sha256"]
            if row["logging"]:
                arm = row["arm"]
                trace = f"telemetry/{arm}.jsonl"
                assert {"runs_index.jsonl","telemetry/initial.jsonl",trace,*[f"snapshots/{arm}_u{i}.pt" for i in (0,16,32)]}<=items.keys()
                t = list(map(json.loads,(folder/trace).read_text(encoding="utf-8").splitlines()))
                assert [q["update"] for q in t]==[16,32]
                slots = {"actor","critic","adapter"} if arm=="adapter" else {"actor","critic","fc","conv"}
                assert all({k for k,d in q["layers"].items() if "adam_step" in d}==slots for q in t)
    data = torch.load(folder/"raw_rewards.pt",weights_only=True)
    assert data.numel()==STEPS and fingerprint(data)==row["raw_sha256"]
    assert live.density(data)=={k:row[k] for k in ("windows","auc")}


def branch(job,seed,repeat,g,arm,logging,technical):
    src = source(seed,g,technical)
    want = dict(seed=seed,repeat=repeat,shift=g,arm=arm,logging=logging,technical=technical,source_sha256=src[1]["final_sha256"])
    if (job/"done.json").exists():
        folder,row = age.source_path(job)
        assert all(row[k]==v for k,v in want.items())
        verify(folder,row)
        return row
    folder = job/f"attempt_{len(list(job.glob('attempt_*'))):03d}"
    folder.mkdir(parents=True)
    agent,seeds = make_agent(folder,seed,repeat,g,arm,src)
    cfg = agent.cfg
    before = torch.get_rng_state().clone()
    torch.save(agent.theta0,folder/"theta0.pt")
    record_artifact(folder,folder/"theta0.pt","theta0")
    t = perf_counter()
    log = Telemetry(folder,"initial",agent.model.layers(),agent.optimizer,
                    meta=dict(kind="s07_reversal_live",config_hash=config_hash(cfg)),enabled=logging)
    log.step(0,force=True)
    log.close()
    agent.train(telemetry_enabled=logging)
    cost = perf_counter()-t
    assert agent.global_step==STEPS
    if logging:
        record_artifact(folder,folder/"runs_index.jsonl","runs_index")
    raw = torch.stack(agent.raw)
    torch.save(raw,folder/"raw_rewards.pt")
    record_artifact(folder,folder/"raw_rewards.pt","raw_rewards")
    final = dict(**age.transfer.state(agent),theta0=agent.theta0)
    torch.save(final,folder/"final.pt")
    record_artifact(folder,folder/"final.pt","final")
    first,last = (hybrids.load(folder,tag) for tag in ("age0.00","age1.00"))
    if arm=="adapter":
        adapter.verify_frozen(first,final,src)
    else:
        live.verify_initial(first,src,"actor")
    restore,_ = make_agent(folder/"resume",seed,repeat,g,arm,src)
    with torch.no_grad():
        function = fingerprint(restore.model(first["rollout"]["obs"]))
    assert fingerprint(age.transfer.replay_last(restore,last))==fingerprint(age.transfer.state(agent))
    successor = fingerprint(restore.rollout())
    assert successor==fingerprint(agent.rollout())
    ev = {}
    if not technical:
        obs = reference(seed,repeat)
        ev["new"] = evaluate(folder,cfg,agent.model,seeds,g,obs)
        with torch.random.fork_rng(devices=[]):
            old = PPO(cfg,folder/"old")
        old.model.load_state_dict(src[0]["model"])
        assert fingerprint(old.model.state_dict())==fingerprint(src[0]["model"])
        ev["old"] = evaluate(folder,cfg,old.model,seeds,g,obs,old=True)
    assert torch.equal(torch.get_rng_state(),before)
    row = dict(**want,identity=contract(),config=cfg,config_sha256=config_hash(cfg),seeds=seeds,evaluation=ev,
               first_rollout=fingerprint(first["rollout"]),first_rng=fingerprint(first["generator"]),initial_function=function,
               final_fingerprint=fingerprint(final),successor=successor,raw_sha256=fingerprint(raw),final_sha256=digest(folder/"final.pt"),
               artifacts_sha256=digest(folder/"artifacts.jsonl"),checkpoints_sha256=digest(folder/"checkpoints.jsonl"),
               seconds=cost,**live.density(raw))
    verify(folder,row)
    atomic_json(folder/"result.json",row)
    atomic_json(job/"done.json",dict(attempt=folder.name,sha256=digest(folder/"result.json")))
    print("BRANCH",seed,repeat,g,arm,technical,round(cost,1),flush=True)
    return row


def calibrate(pool):
    physics()
    root = OUT/"calibration"
    attempt = root/f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    age.launch(pool,[(attempt/"warm"/f"s{s}",s,9,"novel","adapter",True,True) for s in TECH],branch)
    groups = {}
    for a in ARMS:
        samples = []
        for r,g in zip(REPEATS,GOALS,strict=True):
            flags = (not r,bool(r))
            first,last = (age.launch(pool,[(attempt/a/g/phase/f"s{s}",s,r,g,a,on,True)
                              for s,on in zip(TECH,mask,strict=True)],branch)
                          for phase,mask in (("a",flags),("b",flags[::-1])))
            keys = ("seed","repeat","shift","arm","seeds","config","first_rollout","first_rng","initial_function",
                    "final_fingerprint","successor","raw_sha256")
            samples.extend(age.timing(x,y,keys) for x,y in zip(first,last,strict=True))
        groups[a] = samples
    passed = all(age.passes(v) for v in groups.values())
    atomic_json(root/"summary.json",dict(identity=contract(),attempt=attempt.name,passed=passed,groups=groups,
                                         physics_sha256=digest(OUT/"physics.json")))
    print("GATE",passed,flush=True)
    return passed


def rules():
    _,probes,plan = archive()
    cases = [dict(x) for x in plan["choices"]]
    for c in cases:
        s,g = c["seed"],c["shift"]
        trajectories = [probes[s,r]["cells"][g]["aged"]["scores"] for r in REPEATS]
        c["short_gain"] = mean(q["8"]["interaction"]-q["0"]["interaction"] for q in trajectories)
        c["short"] = "adapter"
    quotas = {}
    for g in GOALS:
        group = [x for x in cases if x["shift"]==g]
        n = sum(x["diagnostic"]=="full" for x in group)
        quotas[g] = n
        for x in sorted(group,key=lambda c:(c["short_gain"],c["seed"]))[:n]:
            x["short"] = "full"
    return dict(cases=cases,quotas=quotas,source_sha256=digest(PUBLISHED/"decisions_before_live.json"))


def summarize(rows,book):
    data = {(x["seed"],x["repeat"],x["shift"],x["arm"]):x for x in rows}
    assert len(data)==len(rows)==len(SEEDS)*len(REPEATS)*len(GOALS)*len(ARMS)
    for s,r,g,a in data:
        x,y = data[s,r,g,a], data[s,r,g,"adapter"]
        assert all(x[k]==y[k] for k in ("source_sha256","seeds","first_rollout","first_rng","initial_function"))
        assert x["evaluation"]["old"]==y["evaluation"]["old"]
    choices = {(x["seed"],x["shift"]):x for x in book["cases"]}
    fn = dict(auc=lambda x:x["auc"],early=lambda x:x["windows"][0],late=lambda x:x["windows"][-1],
              final=lambda x:x["evaluation"]["new"]["rate"],reaction=lambda x:x["evaluation"]["new"]["cue"]["interaction"])
    policies = ("diagnostic","context_start","pooled_start","short","random","adapter","full")
    full_counts = {p:{g:sum(choices[s,g].get(p,p)=="full" for s in SEEDS) for g in GOALS}
                   for p in policies if p!="random"}
    for p in ("diagnostic","context_start","short"):
        assert full_counts[p]==book["quotas"]
    assert sum(full_counts["pooled_start"].values())==sum(book["quotas"].values())
    full_counts["random"] = book["quotas"]
    model = source(SEEDS[0],GOALS[0],False)[0]["model"]
    size = {"adapter":model["conv.weight"][:,0].numel(),
            "full":sum(t.numel() for k,t in model.items() if k.startswith(adapter.retention.BODY))}
    def value(s,r,g,p,m):
        if p=="random":
            q = book["quotas"][g]/len(SEEDS)
            return (1-q)*fn[m](data[s,r,g,"adapter"])+q*fn[m](data[s,r,g,"full"])
        return fn[m](data[s,r,g,choices[s,g].get(p,p)])
    stat = cue.fixed.baseline.interval
    contrasts = [("diagnostic",p) for p in policies[1:]]+[("full","adapter")]
    effects = {}
    for name,types in (("all",GOALS),*((g,(g,)) for g in GOALS)):
        effects[name] = {m:{f"{a}_minus_{b}":stat([[mean(value(s,r,g,a,m)-value(s,r,g,b,m) for g in types)
                              for r in REPEATS] for s in SEEDS]) for a,b in contrasts} for m in fn}
    lo,hi = effects["all"]["auc"]["diagnostic_minus_context_start"]["ci95"]
    verdict = "benefit" if lo>MARGIN else "below_margin" if hi<MARGIN else "uncertain"
    return dict(effects=effects,verdict=verdict,full_counts=full_counts,representation_parameters=size,
                mean_auc={p:mean(value(s,r,g,p,"auc") for s in SEEDS for r in REPEATS for g in GOALS) for p in policies})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("calibrate","science"))
    args=p.parse_args()
    runner.worker_init()
    path=OUT/"dependency_manifest.json"
    if not path.exists():
        atomic_json(path,contract())
    assert read(path)==contract()
    with ProcessPoolExecutor(max_workers=2,initializer=runner.worker_init) as pool:
        if args.phase=="calibrate":
            if not calibrate(pool):
                raise SystemExit(1)
            return
        gate_path=OUT/"calibration/summary.json"
        gate=read(gate_path)
        assert gate["identity"]==contract() and gate["passed"] and all(age.passes(v) for v in gate["groups"].values())
        assert digest(OUT/"physics.json")==gate["physics_sha256"]
        path=OUT/"rules.json"
        plan=rules()
        if not path.exists():
            atomic_json(path,plan)
        assert read(path)==plan
        rows=age.launch(pool,[(OUT/"science"/f"s{s}/r{r}"/g/a,s,r,g,a,True,False)
                              for r in REPEATS for s in SEEDS for g in GOALS for a in ARMS],branch)
        result=summarize(rows,plan)
        atomic_json(OUT/"summary.json",dict(identity=contract(),rows=rows,gate_sha256=digest(gate_path),
                    rules_sha256=digest(path),**result))
        print("RESULT",result["verdict"],json.dumps(result["effects"]["all"]["auc"]),flush=True)


if __name__=="__main__":
    from scripts import sprint07_cue_reversal_live
    sprint07_cue_reversal_live.main()
