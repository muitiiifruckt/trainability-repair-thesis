from pytest import approx

from scripts import sprint07_cue_holdout_live as live
from scripts import sprint07_cue_holdout_probe as probe


def test_ridge_centers_within_history_and_removes_zero_variance():
    cases = [dict(history=h, delta=offset + val, features={"varying": val, "fixed": offset})
             for h, offset in (("native", .2), ("useful", -.2)) for val in (-.1, .1)]
    model = probe.fit(cases, ("varying", "fixed"))

    assert model["scale"] == {"varying": approx(.1)}
    assert model["coefficient"] == {"varying": approx(.05)}
    assert probe.predict(model, "native", {"varying": .2}) == approx(.3)
    assert probe.predict(model, "useful", {"varying": .2}) == approx(-.1)


def test_retention_floor_is_applied_after_averaging_repeats():
    rows = []
    cases = []
    for seed in live.SEEDS:
        for history in live.HISTORIES:
            cases.append(dict(seed=seed, history=history,
                              actions=dict(diagnostic="reset", cheap="keep", same_horizon="keep",
                                           diagnostic_matched="reset", history_only="keep")))
        for rep in live.REPEATS:
            baseline = (.5, 1.)[rep]
            for arm in live.ARMS:
                if arm == "reset":
                    old = {h: dict(source={"rate": baseline}, adapted={"rate": .64}) for h in live.HISTORIES}
                else:
                    old = {arm: dict(adapted={"rate": .63})}
                auc = .6 if arm == "reset" else .4
                rows.append(dict(seed=seed, repeat=rep, arm=arm, old=old, auc=auc, windows=[auc],
                                 first_rollout=0, first_rng=0, initial_function=0, seeds=0, initial_reward=0))
    book = dict(cases=cases, disagreements=12, same_horizon_disagreements=12)
    result = live.summarize(rows, book)

    assert result["main"]["diagnostic"]["score"] == approx(.6)
    assert result["main"]["diagnostic"]["failures"] == 0
    assert result["main"]["cheap"]["new_auc"] == approx(.4)
    assert result["main"]["cheap"]["score"] == 0
    assert result["main"]["cheap"]["failures"] == 12
    assert result["sensitivity"]["0.8"]["cheap"]["score"] == approx(.4)
    assert result["paired"]["matched_horizon_added_value"]["mean"] == approx(.6)
    assert result["verdict"] == "benefit"
