"""Check whether a body-deficit rule adds a distinct decision on the new reward."""
import io
from statistics import mean

import torch

from causal_trainability.sprint03_live import atomic_json, digest
from causal_trainability.telemetry import ROOT, code_revision
from scripts import sprint07_actor_targets as targets
from scripts.sprint07_start_policy_rule import SEEDS
from scripts.sprint07_transfer import read


AUDIT = ROOT / "runs/causal-trainability/sprint07_actor_adam_audit_v1"
AUDIT_EXPORT = ROOT / "research/results/sprint07-actor-mechanism/adam_audit.json"


def density(batch, cfg):
    native = targets.zero_gae(batch["raw_rewards"], batch["dones"], batch["shape"], cfg)
    zero_critic = dict(batch, values=torch.zeros_like(batch["values"]), advantages=native)
    _, support = targets.relabel(zero_critic, cfg)
    return support["left_rewards"] / support["transitions"]


def main():
    torch.set_num_threads(1)
    result_path = targets.OUT / "summary.json"
    result = read(result_path)
    assert digest(AUDIT / "summary.json") == digest(AUDIT_EXPORT)
    audit = read(AUDIT_EXPORT)
    assert digest(AUDIT / "dependency_manifest.json") == audit["manifest_sha256"]
    rows = []
    d = result["contrasts"]["loss_left_left_full"]["per_history"]
    for idx, seed in enumerate(SEEDS):
        original_rates, uniform_rates = [], []
        for repeat in targets.REPEATS:
            archived, = [r for r in audit["rows"] if (r["seed"], r["repeat"], r["condition"]) == (seed, repeat, "sticky")]
            job = AUDIT / f"s{seed}/sticky/r{repeat}"
            inputs = targets.checked_file(job / "inputs.pt", archived["inputs_sha256"])
            old = torch.load(io.BytesIO(inputs), weights_only=True, map_location="cpu")["evaluation"]
            original_rates.append(density(old, archived["train_config"]))
            _, uniform, data, _ = targets.archive(seed, repeat, False)
            assert uniform["source_sha256"] == archived["source_sha256"]
            assert len(old["actions"]) == len(data["evaluation"]["actions"])
            uniform_rates.append(density(data["evaluation"], uniform["configs"][1]))
        old_mean, uniform_mean = mean(original_rates), mean(uniform_rates)
        transfer_choice = "reset_actor" if old_mean < uniform_mean else "continue"
        diagnostic_choice = "reset_body_and_actor" if d[idx] > targets.runner.MARGIN else transfer_choice
        rows.append(dict(seed=seed, old_rates=original_rates, uniform_rates=uniform_rates,
                         old_mean=old_mean, uniform_mean=uniform_mean, deficit=d[idx],
                         transfer_choice=transfer_choice, diagnostic_choice=diagnostic_choice))
    disagreements = [r["seed"] for r in rows if r["transfer_choice"] != r["diagnostic_choice"]]
    out = dict(revision=code_revision(), script_sha256=digest(__file__), targets_sha256=digest(result_path),
               audit_sha256=digest(AUDIT_EXPORT), minimum_distinct_histories=4, disagreements=disagreements,
               live_comparison_supported=len(disagreements) >= 4, histories=rows)
    atomic_json(targets.OUT / "transfer_preflight.json", out)
    for row in rows:
        print(row["seed"], round(row["old_mean"], 5), round(row["uniform_mean"], 5), round(row["deficit"], 7),
              row["transfer_choice"], row["diagnostic_choice"], flush=True)
    print("DISAGREEMENTS", disagreements, flush=True)


if __name__ == "__main__":
    main()
