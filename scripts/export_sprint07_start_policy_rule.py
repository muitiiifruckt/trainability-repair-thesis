"""Recompute the policy-rule comparison from outcomes and export the audit trail."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/causal-trainability/sprint07_start_policy_rule_v1"
EXPORT = ROOT / "research/results/sprint07-start-policy-rule"
STRATEGIES = ("rule", "always_keep", "always_reset", "shift_label")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def main():
    summary = load(RUN / "summary.json")
    assert len(summary["records"]) == 24 and len(summary["probes"]) == 6
    assert len({(r["seed"], r["condition"], r["repeat"]) for r in summary["records"]}) == 24
    registry = load(RUN / "probe_manifest.json")
    assert registry["identity"] == summary["identity"]
    probes = []
    scores = {}
    for probe in summary["probes"]:
        seed = probe["seed"]
        path = RUN / "probes" / f"s{seed}.json"
        assert sha256(path) == registry["sha256"][str(seed)] == probe["sha256"]
        original = load(path)
        assert original["values"] == probe["values"] and original["choices"] == probe["choices"]
        probes.append(original)
        rows = [r for r in summary["records"] if r["seed"] == seed]
        assert {(r["condition"], r["repeat"]) for r in rows} == {
            (c, r) for c in ("actions", "sticky") for r in (0, 1)}
        values = {strategy: [] for strategy in STRATEGIES}
        for row in rows:
            condition, repeat = row["condition"], row["repeat"]
            returns = original["values"]
            rule = "reset" if returns[condition] * 2 < returns["source"] else "keep"
            assert rule == original["choices"][condition]
            choices = (rule, "keep", "reset", "reset" if condition == "actions" else "keep")
            assert dict(zip(STRATEGIES, choices)) == row["choices"]
            aucs = {}
            for arm in ("keep", "reset"):
                folder = RUN / "science" / f"s{seed}" / condition / f"{arm}_{repeat}"
                seal = load(folder / "done.json")
                source = folder / seal["attempt"] / "result.json"
                assert sha256(source) == seal["result_sha256"] == row["arms"][arm]["result_sha256"]
                curve = load(source)["curve"]
                assert len(curve) == 128
                aucs[arm] = mean(mean(x for p in curve[i:i + 32] for x in p["returns"]) for i in range(0, 128, 32))
                assert aucs[arm] == row["arms"][arm]["auc"]
            for strategy, arm in zip(STRATEGIES, choices):
                values[strategy].append(aucs[arm])
        scores[seed] = {strategy: mean(xs) for strategy, xs in values.items()}
    for strategy in STRATEGIES[1:]:
        differences = [row["rule"] - row[strategy] for row in scores.values()]
        center = mean(differences)
        half = 2.570581835636314 * stdev(differences) / math.sqrt(6)
        assert summary["effects"][strategy] == dict(mean=center, ci95=[center - half, center + half],
                                                   per_history=differences)
    EXPORT.mkdir(parents=True, exist_ok=True)
    files = ("summary.json", "dependency_manifest.json", "probe_manifest.json")
    for name in files:
        (EXPORT / name).write_bytes((RUN / name).read_bytes())
    (EXPORT / "probes.json").write_text(json.dumps(probes, indent=2) + "\n", encoding="utf-8")
    manifest = dict(files={n: sha256(EXPORT / n) for n in (*files, "probes.json")},
                    run_root=RUN.relative_to(ROOT).as_posix(), independently_recomputed_branches=48)
    (EXPORT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(means=summary["means"], effects=summary["effects"], verdict=summary["verdict"],
                         disagreements=summary["shift_label_disagreements"]), indent=2))


if __name__ == "__main__":
    main()
