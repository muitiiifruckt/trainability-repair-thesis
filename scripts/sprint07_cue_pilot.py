"""Positive control for a newly informative observation channel in Breakout."""
import argparse
import io
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch

from causal_trainability.ppo_minatar import CONFIG, PPO, VecMinAtar, native_channels, seed_of
from scripts import sprint07_frozen_actor_body as fixed, sprint07_actor_targets as targets

ROOT, runner = fixed.ROOT, fixed.runner
atomic_json, read, digest, fingerprint = fixed.atomic_json, fixed.read, fixed.digest, fixed.fingerprint
OUT = ROOT / "runs/causal-trainability/sprint07_cue_pilot_v1"
PROTOCOL = ROOT / "notes/sprint07_cue_pilot.md"
SEEDS, REPEATS, ARMS = (100, 101), (0, 1), ("visible", "masked", "shuffled")
CHANNEL, LEFT, RIGHT = 4, 1, 3
CFG = dict(CONFIG,input_channels=5,num_steps=256,total_steps=2048,update_epochs=2,vf_coef=0.,ent_coef=0.)
POINTS = runner.POINTS


class CueGame:
    def __init__(self, native, seed, active):
        self.native, self.active = native, active
        self.rng = np.random.RandomState(seed)
        self.cue = self.rng.randint(2)

    def act(self, action):
        matching = action == (RIGHT if self.cue else LEFT)
        reward, terminal = self.native.act(action)
        self.cue = self.rng.randint(2)
        return float(matching) if self.active else reward, terminal

    def reset(self):
        return self.native.reset()

    def state(self):
        return self.native.state()


class CueVec(VecMinAtar):
    def __init__(self, cfg, seed, cue_seed, active):
        assert cfg["game"] == "breakout" and cfg["input_channels"] == CHANNEL+1 and not cfg.get("shift")
        super().__init__(cfg,seed)
        self.envs = [CueGame(env,seed_of("cue-lane",cue_seed,i),active) for i,env in enumerate(self.envs)]

    def observe(self, env):
        obs = super().observe(env)
        start = 5*env.cue
        obs[CHANNEL,:,start:start+5] = 1
        return obs


def labels(obs):
    left = obs[:,CHANNEL,0,0].bool()
    right = obs[:,CHANNEL,0,-1].bool()
    assert torch.equal(left,~right)
    assert (obs[:,CHANNEL,:,:5] == left[:,None,None]).all() and (obs[:,CHANNEL,:,5:] == right[:,None,None]).all()
    return torch.where(left,LEFT,RIGHT)


@lru_cache(maxsize=1)
def contract():
    return dict(script=digest(__file__),protocol=digest(PROTOCOL),fixed=digest(fixed.__file__),targets=digest(targets.__file__),
                stream=digest(runner.__file__),logger=digest(runner.base.__file__),revision=fixed.age.transfer.code_revision(),
                config=CFG,seeds=list(SEEDS),repeats=list(REPEATS),arms=list(ARMS),actions=[LEFT,RIGHT],
                score_margin=0.01,cue_margin=0.02)


def physics():
    assert native_channels("breakout") == CHANNEL
    cfg = dict(CFG,episode_cap=31)
    seed = seed_of("cue-physics")
    cue_seed = seed_of("cue-physics-label")
    gen = np.random.RandomState(seed_of("cue-physics-action"))
    plain,cue = VecMinAtar(cfg,seed),CueVec(cfg,seed,cue_seed,False)
    assert all(x.native.env.action_map[LEFT] == "l" and x.native.env.action_map[RIGHT] == "r" for x in cue.envs)
    timeouts = dones = 0
    for _ in range(512):
        a,b = plain.observations(),cue.observations()
        assert np.array_equal(a[:,:CHANNEL],b[:,:CHANNEL])
        labels(torch.tensor(b))
        acts = gen.randint(cfg["num_actions"],size=cfg["num_envs"])
        r,d,t = plain.step(acts)
        rr,dd,tt = cue.step(acts)
        assert np.array_equal(r,rr) and np.array_equal(d,dd) and t.keys() == tt.keys()
        assert all(np.array_equal(t[k][:CHANNEL],tt[k][:CHANNEL]) for k in t)
        timeouts += len(t)
        dones += int(d.sum())
    assert plain.finished == cue.finished and 0 < timeouts < dones
    result = dict(transitions=512*cfg["num_envs"],terminations=dones-timeouts,timeouts=timeouts,
                  seed=seed,cue_seed=cue_seed,action_seed=seed_of("cue-physics-action"),passed=True)
    atomic_json(OUT/"physics.json",result)


def collect(cfg, folder, theta0, seeds):
    agent = runner.base.learner(cfg,folder,theta0)
    agent.envs = CueVec(cfg,seeds["environment"],seeds["cue"],True)
    agent.obs = torch.tensor(agent.envs.observations())
    agent.generator.manual_seed(seeds["policy"])
    batch = agent.rollout()
    expected = labels(batch["obs"]) == batch["actions"]
    assert torch.equal(expected.float(),batch["raw_rewards"]) and torch.equal(batch["raw_rewards"],batch["rewards"])
    adv = targets.zero_gae(batch["raw_rewards"],batch["dones"],batch["shape"],cfg)
    assert torch.equal(adv,batch["advantages"]) and torch.equal(adv,batch["returns"])
    assert .44 < float((labels(batch["obs"]) == LEFT).float().mean()) < .56
    assert .12 < float(expected.float().mean()) < .22
    return batch


def obs_variant(obs, arm, seed):
    if arm == "visible":
        return obs
    result = obs.clone()
    if arm == "masked":
        result[:,CHANNEL].zero_()
    else:
        permutation = torch.randperm(len(obs),generator=torch.Generator().manual_seed(seed))
        result[:,CHANNEL] = obs[permutation,CHANNEL]
        assert abs(float((labels(result) == labels(obs)).float().mean())-.5) < .04
    return result


@torch.no_grad()
def score(model, obs, masked):
    pair = []
    for cue in (0,1):
        x = obs.clone()
        x[:,CHANNEL].zero_()
        if not masked:
            x[:,CHANNEL,:,5*cue:5*(cue+1)] = 1
        prob = torch.cat([model(block)[0].softmax(-1)[:,[LEFT,RIGHT]] for block in x.split(1024)]).mean(0)
        pair.append([float(p) for p in prob])
    delta = [pair[0][0]-pair[1][0],pair[1][1]-pair[0][1]]
    return dict(probability=pair,correct=mean((pair[0][0],pair[1][1])),directions=delta,interaction=mean(delta))


def cell(arm, folder, cfg, theta0, head, batches, seeds, order, logger):
    agent = fixed.initialize(folder,cfg,theta0,head,order)
    raw = batches[-1]
    data = [dict(b,obs=obs_variant(b["obs"],arm,s["shuffle"])) for b,s in zip(batches,seeds,strict=True)]
    scores = {}
    start = {k:v.clone() for k,v in agent.model.state_dict().items() if not k.startswith(("core.conv.","core.fc."))}
    for i,b in enumerate([None,*data[:-1]]):
        point = i*cfg["num_minibatches"]*cfg["update_epochs"]
        if b is not None:
            agent.learn(b)
        if point in POINTS:
            scores[str(point)] = dict(**score(agent.model,raw["obs"],arm=="masked"),
                                      loss=runner.evaluate(agent.model,data[-1],cfg))
            if logger is not None:
                logger.log(arm,point,agent)
    model = agent.model.state_dict()
    assert all(torch.equal(v,model[k]) for k,v in start.items())
    assert tuple(map(int,scores)) == POINTS and len(agent.optimizer.state) == 4
    return dict(scores=scores,state=fingerprint(dict(model=model,optimizer=agent.optimizer.state_dict())),
                generator=fingerprint(agent.generator.get_state()))


def snapshots(folder):
    view = memoryview((folder/runner.SNAPSHOTS).read_bytes())
    for arm in ARMS:
        size = int.from_bytes(view[:8],"little")
        assert 0 < size <= len(view)-8
        block = torch.load(io.BytesIO(view[8:8+size]),weights_only=True,map_location="cpu")
        view = view[8+size:]
        assert set(block) == {f"{arm}_u{p}" for p in POINTS}
        yield arm,block
    assert not view


def verify(folder, row):
    assert row["identity"] == contract() and digest(folder/"inputs.pt") == row["inputs_sha256"]
    if not row["logging"]:
        return
    index = folder/"artifacts.jsonl"
    assert digest(index) == row["index_sha256"]
    files = {x["path"]:x["sha256"] for x in map(json.loads,index.read_text(encoding="utf-8").splitlines())}
    assert all(digest(folder/p) == h for p,h in files.items())
    path = "telemetry/actor_probe.jsonl"
    assert {path,runner.SNAPSHOTS,"runs_index.jsonl","revision.json"} <= files.keys()
    trace = list(map(json.loads,(folder/path).read_text(encoding="utf-8").splitlines()))
    for arm,block in snapshots(folder):
        first,last = block[f"{arm}_u0"],block[f"{arm}_u32"]
        assert not first["optimizer"]["state"] and len(last["optimizer"]["state"]) == 4
        assert fingerprint({k:last[k] for k in ("model","optimizer")}) == row["cells"][arm]["state"]
        rows = [t for t in trace if t["run_id"] == arm]
        assert tuple(t["update"] for t in rows) == POINTS
        assert all({k for k,v in t["layers"].items() if "adam_step" in v} == {"conv","fc"} for t in rows[1:])
    assert len(trace) == len(ARMS)*len(POINTS)


def experiment(root, seed, repeat, logging):
    folder = root/f"s{seed}"
    folder.mkdir(parents=True)
    t0 = perf_counter()
    cfg = dict(CFG,seed=seed)
    namespace = ("s07-cue-pilot",seed,repeat)
    seeds = [{k:seed_of(*namespace,i,k) for k in ("environment","cue","policy","shuffle")} for i in range(5)]
    assert all(len({s[k] for s in seeds}) == len(seeds) for k in ("environment","cue","policy","shuffle"))
    order = seed_of(*namespace,"minibatch")
    rng = torch.get_rng_state().clone()
    with torch.random.fork_rng(devices=[]):
        theta0 = PPO(cfg,folder).theta0
    head = fixed.heads(theta0,seed)["initial"]
    batches = [collect(cfg if i<4 else dict(cfg,num_steps=1024,total_steps=8192),folder,theta0,s) for i,s in enumerate(seeds)]
    torch.save(dict(batches=batches,theta0=theta0),folder/"inputs.pt")
    hashes = [fingerprint(b) for b in batches]
    logger = fixed.Logger(folder,cfg) if logging else None
    cells = {a:cell(a,folder,cfg,theta0,head,batches,seeds,order,logger) for a in ARMS}
    if logger is not None:
        logger.close()
    assert torch.equal(torch.get_rng_state(),rng)
    assert [fingerprint(b) for b in batches] == hashes
    assert all(c["scores"]["0"] == cells["visible"]["scores"]["0"] and c["generator"] == cells["visible"]["generator"]
               for c in cells.values())
    row = dict(seed=seed,repeat=repeat,logging=logging,config=cfg,seeds=seeds,order=order,cells=cells,
               batch_hashes=hashes,inputs_sha256=digest(folder/"inputs.pt"),seconds=perf_counter()-t0,identity=contract(),
               index_sha256=digest(folder/"artifacts.jsonl") if logging else None)
    atomic_json(folder/"result.json",row)
    verify(folder,row)
    return dict(row,result_sha256=digest(folder/"result.json"),folder=folder.relative_to(OUT).as_posix())


def worker(slot, root, seed, repeat, logging):
    if sys.platform == "win32":
        cores = runner.CORES[slot]
        os.environ["THESIS_ACTOR_PROBE_CPUS"] = ",".join(map(str,cores))
        runner.base.pin_thread(cores[0])
    return experiment(root,seed,repeat,logging)


def launch(pool, root, repeat, flags):
    jobs = [pool.submit(worker,i,root,s,repeat,flag) for i,(s,flag) in enumerate(zip(SEEDS,flags,strict=True))]
    return [j.result() for j in jobs]


def assess(row):
    out = {a:c["scores"]["32"] for a,c in row["cells"].items()}
    v = out["visible"]
    increment = v["correct"] - max(out[a]["correct"] for a in ARMS[1:])
    passed = min(v["directions"]) > 0 and v["interaction"] > .02 and increment > .01
    return dict(seed=row["seed"],repeat=row["repeat"],scores=out,over_controls=increment,passed=passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("pilot",))
    parser.parse_args()
    runner.worker_init()
    identity = contract()
    path = OUT/"dependency_manifest.json"
    if path.exists():
        assert read(path) == identity
    else:
        atomic_json(path,identity)
    physics()
    root = OUT/"calibration"
    attempt = root/f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    with ProcessPoolExecutor(max_workers=2,initializer=runner.worker_init) as pool:
        launch(pool,attempt/"warm",0,(True,False))
        results,samples = [],[]
        for repeat in REPEATS:
            flags = (not repeat,bool(repeat))
            first,second = (launch(pool,attempt/f"r{repeat}"/phase,repeat,mode)
                            for phase,mode in (("first",flags),("second",flags[::-1])))
            keys = ("config","seeds","order","batch_hashes","cells")
            for a,b in zip(first,second,strict=True):
                on,off = (a,b) if a["logging"] else (b,a)
                samples.append(dict(seed=on["seed"],repeat=repeat,on=on["seconds"],off=off["seconds"],
                                    bit_equal=all(a[k] == b[k] for k in keys)))
                results.append(on)
            print("CAL",repeat,[round(100*(x["on"]/x["off"]-1),2) for x in samples[-2:]],flush=True)
    costs = [v["on"]/v["off"]-1 for v in samples]
    gate = all(v["bit_equal"] for v in samples) and max(mean(costs),median(costs)) <= .05
    atomic_json(root/"summary.json",dict(identity=identity,samples=samples,attempt=attempt.name,passed=gate))
    print("GATE",gate,flush=True)
    if not gate:
        raise SystemExit(1)
    assessments = [assess(row) for row in results]
    summary = dict(identity=identity,rows=results,assessments=assessments,passed=all(a["passed"] for a in assessments),
                   physics_sha256=digest(OUT/"physics.json"),calibration_sha256=digest(root/"summary.json"))
    atomic_json(OUT/"summary.json",summary)
    print("PILOT",json.dumps(assessments),flush=True)


if __name__ == "__main__":
    main()
