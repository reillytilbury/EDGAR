import pytest

from edgar_study.frontier.audit import audit, seeds


def _wave():
    events = []
    for i, (parent, mse) in enumerate([("double_gaussian", 3), ("a", 1), ("a", None)], 1):
        events.append(
            {
                "kind": "new",
                "mode": "single_idea",
                "parents": [parent],
                "eligible_parents": ["double_gaussian"] + (["a"] if i > 1 else []),
                "node": "abc"[i - 1],
                "candidates": [
                    {
                        "status": "fitted",
                        "proposal": {"equation": f"a*cos(theta*{i})", "initial": {"a": i}},
                        "metrics": {"score": mse, "mse": mse},
                    }
                ]
                if mse
                else [],
            }
        )
    return {"episodes": events, "baseline_exploration": {"score": 2, "mse": 2}, "graph": []}


def test_reweight_only_choices_with_alternatives_using_pre_draw_scores():
    wave = _wave()
    wave["episodes"][2]["parents"] = ["double_gaussian"]
    result = audit(wave)
    assert result["modes"]["single_idea"] == {"batches": 3, "fitted": 2, "beat_baseline": 1, "front": 2}
    observed, tilted, *_ = result["single_parent"]["all"]
    assert observed["beat_baseline"] == 0.5
    assert tilted["bias"] == 3
    assert tilted["front"] == pytest.approx(0.2)
    assert tilted["ess"] == pytest.approx(25 / 17)
    assert result["single_parent"]["late"][0]["front"] == 0


def test_audit_uses_logged_parent_probabilities_not_uniform_route_field():
    wave = _wave()
    for event in wave["episodes"][1:]:
        event["parent_probabilities"] = {"double_gaussian": 0.8, "a": 0.2}
        event["route_probability"] = 0.5
    wave["episodes"][2]["parents"] = ["double_gaussian"]
    uniform, tilted, *_ = audit(wave)["single_parent"]["all"]
    assert uniform["beat_baseline"] == pytest.approx(0.8)
    assert tilted["beat_baseline"] == pytest.approx(0.5)


def test_seed_export_uses_only_current_front_and_fresh_ids():
    wave = _wave()
    wave["graph"] = [{"node": "b", "text": "B", "routes": [["a"]]}]
    (row,) = seeds(wave)
    assert row["node"] == "seed-P1" and row["text"] == "B"
    assert row["equation"] == "a*cos(theta*2)" and row["initial"] == {"a": 2}
    assert not row.get("routes") and "metrics" not in row


def test_refitted_seed_sets_the_front_before_any_new_probe():
    wave = _wave()
    root = dict(node="root", text="Offset", equation="a+theta", initial={"a": 1})
    wave.update(
        graph=[root], config={"seed_ideas": [root]}, seed_metrics={"root": {"score": 0.5, "mse": 0.5}}
    )
    assert audit(wave)["modes"]["single_idea"]["front"] == 0
    assert [row["equation"] for row in seeds(wave)] == ["a+theta"]
