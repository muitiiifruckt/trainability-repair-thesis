"""Check which first-update features and retention floors matter on the archive."""

from statistics import mean

from scripts import sprint07_cue_first_update_choice as choice

RESULTS = choice.ROOT / "research/results"
OUT = RESULTS / "sprint07-cue-first-update-choice"


def archive(root):
    manifest = choice.read(root / "manifest.json")
    path = root / "summary.json"
    assert choice.digest(path) in {manifest["files"][path.name], manifest["git_lf_files"][path.name]}
    return choice.read(path), choice.digest(path)


def compare(result, held, streams):
    features = {"start_kl": (*choice.BASE, "kl_before"),
                "after_kl": (*choice.BASE, "kl_after"),
                "initial_and_after_kl": (*choice.BASE, "kl_before", "kl_after"),
                "duplicate_start_kl": (*choice.BASE, "kl_before", "kl_before_copy"),
                "keep_gain": (*choice.BASE, "keep_gain")}
    # Give a duplicated starting metric the same number of ridge coefficients,
    # without giving that control any information from the update.
    def with_duplicate(values):
        return dict(values, kl_before_copy=values["kl_before"])

    training = [dict(q, features=with_duplicate(q["features"])) for q in result["training"]]
    fitted = {name: choice.hold.probe.fit(training, keys) for name, keys in features.items()}
    by_case = {(q["seed"], q["history"]): q for q in held["cases"]}
    by_repeat = {(q["seed"], q["repeat"]): q["old"] for q in streams["rows"]}
    rows = []
    for q in result["cases"]:
        seed, history = q["seed"], q["history"]
        case = by_case[seed, history]
        rate = case["source_rate"]
        assert rate > 0
        other = [by_repeat[seed, r][history] for r in choice.REPEATS]
        source_b = sum(x["source"]["b"]["reward"] for x in other)
        assert source_b > 0
        options = dict(q["options"])
        for name, model in fitted.items():
            pred = choice.hold.probe.predict(model, history, with_duplicate(q["features"]))
            options[name] = "reset" if pred > 0 else "keep"
        rows.append(dict(seed=seed, history=history, options=options,
                         auc={a: v["auc"] for a, v in case["arms"].items()},
                         original={a: v["old"] / rate for a, v in case["arms"].items()},
                         alternate={a: sum(x["arms"][a]["end"]["reward"] for x in other) / source_b
                                    for a in case["arms"]}))
    scores = {}
    for stream in ("original", "alternate"):
        scores[stream] = {}
        for floor in (.8, .85, .9):
            methods = {}
            for name in rows[0]["options"]:
                eligible = [q[stream][q["options"][name]] >= floor for q in rows]
                values = [q["auc"][q["options"][name]] * ok for q, ok in zip(rows, eligible, strict=True)]
                methods[name] = dict(score=mean(values), eligible=sum(eligible))
            scores[stream][str(floor)] = methods
    assert all(scores["original"]["0.85"][name]["score"] == score for name,score in result["scores"].items())
    return dict(models=fitted, cases=rows, scores=scores)


def main():
    roots = (OUT, RESULTS / "sprint07-cue-retention-holdout", RESULTS / "sprint07-cue-early-retention")
    snapshots = [archive(root) for root in roots]
    result = compare(*(block for block, _ in snapshots))
    inputs = {root.name: sha for root, (_, sha) in zip(roots, snapshots, strict=True)}
    choice.atomic_json(OUT / "ablation.json", dict(exploratory=True, inputs_sha256=inputs, **result))
    for stream, scores in result["scores"].items():
        print(stream, {floor: {name: round(x["score"] * 100, 2) for name, x in methods.items()}
                       for floor, methods in scores.items()})


if __name__ == "__main__":
    main()
