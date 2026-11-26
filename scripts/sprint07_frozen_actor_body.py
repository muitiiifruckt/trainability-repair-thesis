"""Measure body plasticity with fixed nonzero heads and matched uniform starts."""
import argparse
import io
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean, median
from time import perf_counter

import torch

from causal_trainability.behavior_match import MatchedPolicy
from causal_trainability.ppo_minatar import seed_of
from scripts import sprint07_age_reward as prior

age, baseline, runner = prior.age, prior.baseline, prior.runner
atomic_json, read, digest, fingerprint = prior.atomic_json, prior.read, prior.digest, prior.fingerprint
ROOT = age.transfer.ROOT
OUT = ROOT / "runs/causal-trainability/sprint07_frozen_actor_body_v1"
PROTOCOL = ROOT / "notes/sprint07_frozen_actor_body.md"
MANIFEST = ROOT / "research/results/sprint07-age-reward/manifest.json"
SEEDS, REPEATS, GOALS = age.sources.SEEDS, prior.REPEATS, prior.GOALS
HEADS, BODIES, POINTS = ("initial", "independent"), ("fresh", "aged"), runner.POINTS
MARGIN, MIN_FRESH_GAIN = baseline.MARGIN, 0.001


@lru_cache(maxsize=1)
def archive():
    manifest = read(MANIFEST)
    for name, expected in manifest["files"].items():
        assert digest(MANIFEST.parent/name) in {expected, manifest["git_lf_files"][name]}
    raw = prior.OUT / "summary.json"
    assert digest(raw) == manifest["reward_summary_sha256"]
    assert digest(age.OUT / "summary.json") == manifest["source_summary_sha256"]
    return {(r["seed"],r["repeat"]):r for r in read(raw)["rows"]}


@lru_cache(maxsize=1)
def contract():
    paths = dict(script=__file__,protocol=PROTOCOL,prior=prior.__file__,prior_manifest=MANIFEST,
                 diagnostics=baseline.__file__,stream=runner.__file__,logger=runner.base.__file__)
    return dict(files={k:digest(v) for k,v in paths.items()},revision=age.transfer.code_revision(),
                seeds=list(SEEDS),repeats=list(REPEATS),goals=list(GOALS),heads=list(HEADS),
                bodies=list(BODIES),points=list(POINTS),margin=MARGIN,min_fresh_gain=MIN_FRESH_GAIN)


def heads(theta0, seed):
    original = theta0["actor.weight"]
    gen = torch.Generator().manual_seed(seed_of("s07-fixed-head",seed))
    q, _ = torch.linalg.qr(torch.randn(original.T.shape,generator=gen,dtype=original.dtype))
    weights = dict(initial=original/original.norm(dim=1,keepdim=True),independent=q.T.contiguous())
    assert all(torch.allclose(w @ w.T,torch.eye(w.shape[0]),atol=2e-6) for w in weights.values())
    return weights


def initialize(folder, cfg, model, head, rng):
    agent = runner.base.learner(cfg,folder,model)
    core = agent.model
    assert cfg["vf_coef"] == cfg["ent_coef"] == 0
    with torch.no_grad():
        core.actor.weight.copy_(head)
    core.actor.requires_grad_(False)
    core.critic.requires_grad_(False)
    assert not core.actor.bias.any() and not any(p.any() for p in core.critic.parameters())
    reset = {f"actor.{k}":torch.zeros_like(v) for k,v in core.actor.state_dict().items()}
    agent.model = MatchedPolicy(core,reset,"matched")
    params = [p for p in agent.model.parameters() if p.requires_grad]
    assert {id(p) for p in params} == {id(p) for name, group in core.layers().items() for p in group if name in ("conv","fc")}
    agent.optimizer = torch.optim.Adam(params,lr=cfg["lr"],eps=cfg["adam_eps"])
    agent.generator.manual_seed(rng)
    return agent


class Logger(runner.PackedLogger):
    def write(self, name, update, snapshot, parameter_groups, gradients, adam_keys):
        unmapped = dict.fromkeys((p for g in parameter_groups.values() for p in g if p not in adam_keys),-1)
        super().write(name,update,snapshot,parameter_groups,gradients,unmapped | adam_keys)


def cell(name, folder, cfg, model, head, batches, rng, logger):
    agent = initialize(folder,cfg,model,head,rng)
    heldout = batches[-1]
    with torch.no_grad():
        for batch in batches:
            logits,value = agent.model(batch["obs"])
            assert not logits.any() and not value.any()
            assert torch.equal(logits.log_softmax(-1).gather(1,batch["actions"][:,None]).flatten(),batch["logprobs"])
    frozen = {k:p.detach().clone() for k,p in agent.model.named_parameters() if not p.requires_grad}
    gradients, scores, training = {}, {}, []
    points = 0

    def observe(*_):
        nonlocal points
        points += 1
        if points == 1:
            gradients.update({k:sum(float(p.grad.square().sum()) for p in group if p.grad is not None)**0.5
                              for k,group in agent.model.layers().items()})

    handle = agent.optimizer.register_step_post_hook(observe)
    for batch in [None,*batches[:-1]]:
        if batch is not None:
            training.append(agent.learn(batch))
        if points in POINTS:
            scores[str(points)] = runner.evaluate(agent.model,heldout,cfg)
            if logger is not None:
                logger.log(name,points,agent)
    handle.remove()
    assert points == POINTS[-1] and tuple(map(int,scores)) == POINTS
    assert all(torch.equal(p,frozen[k]) and p.grad is None for k,p in agent.model.named_parameters() if k in frozen)
    assert all(gradients[k] == 0 for k in ("actor","critic","anchors"))
    state = dict(model=agent.model.state_dict(),optimizer=agent.optimizer.state_dict())
    return dict(scores=scores,first_gradient=gradients,training=training,state=fingerprint(state),
                generator=fingerprint(agent.generator.get_state()),frozen=fingerprint(frozen))


def bundles(folder):
    view = memoryview((folder/runner.SNAPSHOTS).read_bytes())
    for name in (f"{h}_{a}" for h in HEADS for a in BODIES):
        length = int.from_bytes(view[:8],"little")
        assert 0 < length <= len(view)-8
        bundle = torch.load(io.BytesIO(view[8:8+length]),weights_only=True,map_location="cpu")
        view = view[8+length:]
        assert set(bundle) == {f"{name}_u{p}" for p in POINTS}
        yield name,bundle
    assert not view


def verify(folder, wanted):
    row = read(folder/"result.json")
    assert row["identity"] == contract() and all(row[k] == v for k,v in wanted.items())
    assert digest(folder/"theta0.pt") == row["theta0_sha256"]
    if row["logging"]:
        for goal in GOALS:
            path = folder/goal
            index = path/"artifacts.jsonl"
            assert digest(index) == row["indices"][goal]
            files = {x["path"]:x["sha256"] for x in map(json.loads,index.read_text(encoding="utf-8").splitlines())}
            assert all(digest(path/p) == h for p,h in files.items())
            trace = list(map(json.loads,(path/"telemetry/actor_probe.jsonl").read_text(encoding="utf-8").splitlines()))
            assert len(trace) == len(HEADS)*len(BODIES)*len(POINTS)
            for name,bundle in bundles(path):
                h,a = name.split("_",1)
                first, last = bundle[f"{name}_u0"], bundle[f"{name}_u32"]
                assert not first["optimizer"]["state"] and len(last["optimizer"]["state"]) == 4
                assert fingerprint({k:last[k] for k in ("model","optimizer")}) == row["cells"][goal][h][a]["state"]
                entries = [x for x in trace if x["run_id"] == name]
                assert tuple(x["update"] for x in entries) == POINTS
                assert all({k for k,x in v["layers"].items() if "adam_step" in x} == {"conv","fc"} for v in entries[1:])
    return row


def experiment(job, seed, repeat, states, logging, technical):
    expected = dict(seed=seed,repeat=repeat,logging=logging,technical=technical,source_sha256=states["source_sha256"],
                    aged_sha256=states["sha256s"]["extended"])
    seal = job/"done.json"
    if seal.exists():
        folder, _, sha = prior.attempt(job)
        return dict(verify(folder,expected),result_sha256=sha)
    started = perf_counter()
    folder = job/f"attempt_{len(list(job.glob('attempt_*'))):03d}"
    folder.mkdir(parents=True)
    info, stream_sha, streams, theta0 = prior.input_data(seed,repeat,technical)
    assert info["source_sha256"] == states["source_sha256"]
    old = states["weights"]["extended"]
    assert fingerprint(theta0) == fingerprint(old["theta0"])
    if not technical:
        assert archive()[seed,repeat]["inputs_sha256"] == info["inputs_sha256"]
    torch.save(theta0,folder/"theta0.pt")
    rng = torch.get_rng_state().clone()
    projections = heads(theta0,seed)
    cells, indices, support = {}, {}, {}
    for goal in GOALS:
        cfg = info["goals"][goal]["configs"][0]
        batches = streams[goal]
        support[goal] = [dict(rewards=int(b["raw_rewards"].count_nonzero()),adv_std=float(b["advantages"].std())) for b in batches]
        assert all(x["rewards"] > 0 and x["adv_std"] > 0 for x in support[goal])
        path = folder/goal
        path.mkdir()
        logger = Logger(path,cfg) if logging else None
        cells[goal] = {h:{a:cell(f"{h}_{a}",path,cfg,m,projections[h],batches,info["order"],logger)
                          for a,m in zip(BODIES,(theta0,old["model"]),strict=True)} for h in HEADS}
        if logger is not None:
            logger.close()
            indices[goal] = digest(path/"artifacts.jsonl")
        assert [fingerprint(b) for b in batches] == info["goals"][goal]["batch_hashes"]
        assert len({v["generator"] for c in cells[goal].values() for v in c.values()}) == 1
        first = cells[goal][HEADS[0]][BODIES[0]]["scores"]["0"]
        assert all(v["scores"]["0"] == first for c in cells[goal].values() for v in c.values())
    assert torch.equal(torch.get_rng_state(),rng)
    result = dict(**expected,identity=contract(),cells=cells,indices=indices,order_seed=info["order"],support=support,
                  seeds=info["seeds"],projection_seed=seed_of("s07-fixed-head",seed),
                  inputs_sha256=info["inputs_sha256"],stream_sha256=stream_sha,
                  batch_hashes={g:info["goals"][g]["batch_hashes"] for g in GOALS},
                  configs={g:info["goals"][g]["configs"] for g in GOALS},
                  head_sha256={h:fingerprint(p) for h,p in projections.items()},
                  theta0_sha256=digest(folder/"theta0.pt"),seconds=perf_counter()-started)
    atomic_json(folder/"result.json",result)
    row = verify(folder,expected)
    sha = digest(folder/"result.json")
    atomic_json(seal,dict(attempt=folder.name,sha256=sha))
    return dict(row,result_sha256=sha)


@lru_cache(maxsize=2)
def weights(seed,technical):
    return prior.age_weights(seed,technical)


def worker(slot, root, tasks, logging, technical):
    if sys.platform == "win32":
        cores = runner.CORES[slot]
        os.environ["THESIS_ACTOR_PROBE_CPUS"] = ",".join(map(str,cores))
        runner.base.pin_thread(cores[0])
    return [experiment(root/f"s{s}/r{r}",s,r,weights(s,technical),logging,technical) for s,r in tasks]


def launch(pool, root, tasks, flags, technical):
    jobs = [pool.submit(worker,slot,root,tasks[slot::2],flag,technical) for slot,flag in enumerate(flags)]
    return [r for j in jobs for r in j.result()]


def passes(rows):
    expected = [(s,r) for r in REPEATS for s in age.TECH]
    costs = [x["on"]/x["off"]-1 for x in rows]
    return ([(x["seed"],x["repeat"]) for x in rows] == expected and all(x["bit_equal"] for x in rows)
            and max(mean(costs),median(costs)) <= .05)


def calibrate(pool):
    root = OUT/"calibration"
    attempt = root/f"attempt_{len(list(root.glob('attempt_*'))):03d}"
    launch(pool,attempt/"warm",[(s,0) for s in age.TECH],(True,False),True)
    samples = []
    for repeat in REPEATS:
        flags, tasks = (not repeat,bool(repeat)), [(s,repeat) for s in age.TECH]
        first = launch(pool,attempt/f"r{repeat}/first",tasks,flags,True)
        second = launch(pool,attempt/f"r{repeat}/second",tasks,flags[::-1],True)
        keys = ("seed","repeat","order_seed","inputs_sha256","head_sha256","cells")
        for a,b in zip(first,second,strict=True):
            on,off = (a,b) if a["logging"] else (b,a)
            stats = [c for g in on["cells"].values() for h in g.values() for label,c in h.items() if label == "fresh"]
            assert all(c["first_gradient"]["conv"] > 0 and c["first_gradient"]["fc"] > 0 for c in stats)
            samples.append(dict(seed=a["seed"],repeat=repeat,on=on["seconds"],off=off["seconds"],
                                bit_equal=all(a[k] == b[k] for k in keys)))
        print("CAL",repeat,[round(100*(x["on"]/x["off"]-1),2) for x in samples[-2:]],flush=True)
    result = passes(samples)
    atomic_json(root/"summary.json",dict(identity=contract(),attempt=attempt.name,samples=samples,passed=result))
    print("GATE",result,flush=True)
    return result


def gain(row,goal,head,body):
    scores = row["cells"][goal][head][body]["scores"]
    return scores["0"]["loss"]-scores["32"]["loss"]


def summarize(rows):
    by = {(x["seed"],x["repeat"]):x for x in rows}
    assert len(rows) == len(by) == len(SEEDS)*len(REPEATS)
    results, by_head = {}, {}
    for h in HEADS:
        gains = {g:{a:[[gain(by[s,r],g,h,a) for r in REPEATS] for s in SEEDS] for a in BODIES} for g in GOALS}
        diff = {g:[[x-y for x,y in zip(f,a,strict=True)] for f,a in zip(v["fresh"],v["aged"],strict=True)] for g,v in gains.items()}
        effects = {g:baseline.interval(v) for g,v in diff.items()}
        effects["left_minus_native"] = baseline.interval([[x-y for x,y in zip(l,n,strict=True)]
                                                        for l,n in zip(diff["left"],diff["native"],strict=True)])
        fresh = baseline.interval(gains["left"]["fresh"])
        control = fresh["mean"] >= MIN_FRESH_GAIN and fresh["ci95"][0] > 0 and fresh["positive"] >= 5
        primary = effects["left"]
        lo,hi = primary["ci95"]
        verdict = "uncertain"
        if not control:
            verdict = "weak_fresh_control"
        elif lo > MARGIN and primary["positive"] >= 5 and primary["mean"] > primary["rms_repeat_sd"]:
            verdict = "deficit"
        elif hi < MARGIN:
            verdict = "below_margin"
        results[h] = dict(effects=effects,fresh_control=fresh,verdict=verdict)
        by_head[h] = diff["left"]
    choices = []
    for i,s in enumerate(SEEDS):
        starts = {a:mean(archive()[s,r]["start"]["evaluations"][a]["rate"] for r in REPEATS) for a in ("keep","actor")}
        cheap = "reset_actor" if starts["keep"] < starts["actor"] else "continue"
        estimates = {h:by_head[h][i] for h in HEADS}
        change = cheap == "reset_actor" and all(x > MARGIN for v in estimates.values() for x in v)
        choices.append(dict(seed=s,baseline=cheap,decision="reset_body_and_actor" if change else cheap,
                            start=starts,deficits=estimates))
    differences = [x["seed"] for x in choices if x["decision"] != x["baseline"]]
    supported = len(differences) >= baseline.MIN_DISAGREEMENTS and all(r["verdict"]=="deficit" for r in results.values())
    return dict(projections=results,choices=choices,disagreements=differences,live_comparison_supported=supported)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("calibrate","science"))
    args = parser.parse_args()
    runner.worker_init()
    path = OUT/"dependency_manifest.json"
    if path.exists():
        assert read(path) == contract()
    else:
        atomic_json(path,contract())
    with ProcessPoolExecutor(max_workers=2,initializer=runner.worker_init) as pool:
        if args.phase == "calibrate":
            if not calibrate(pool):
                raise SystemExit(1)
            return
        gate_path = OUT/"calibration/summary.json"
        gate = read(gate_path)
        assert gate["passed"] and gate["identity"] == contract() and passes(gate["samples"])
        tasks = [(s,r) for r in REPEATS for s in SEEDS]
        rows = launch(pool,OUT/"science",tasks,(True,True),False)
        result = summarize(rows)
        atomic_json(OUT/"summary.json",dict(identity=contract(),gate_sha256=digest(gate_path),rows=rows,**result))
        print("RESULT",json.dumps(result),flush=True)


if __name__ == "__main__":
    main()
