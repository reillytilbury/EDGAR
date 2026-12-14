import numpy as np
import pytest

from edgar_study.frontier.grammar import compile_equation
from edgar_study.frontier.protocol import fit_equation, split_trials


def test_symbfitrs_does_not_substitute_the_baseline_for_an_arbitrary_callable():
    from edgar_study.frontier.protocol import fit_model

    x = np.ones((3, 12), dtype=np.float32)
    with pytest.raises(ValueError, match="expression"):
        fit_model(lambda x, a: a * x, lambda x, y: [2], (x, x), 100, fitter="symbfitrs")


def test_signed_wrap_and_soft_cutoffs_match_the_scored_model():
    from edgar_study.frontier.symbfit import compiled

    text = "b + a*wrap(theta-m) + (wrap(theta-m) >= 0)"
    initial = {"b": 2, "m": 1.5, "a": 0.5}
    equation = compile_equation({"equation": text, "initial": initial})
    x = np.linspace(-1, 7, 101)
    y = compiled(text, tuple(initial)).predict(x, list(initial.values()))
    np.testing.assert_allclose(y, equation.model(x, *initial.values()), atol=1e-5)


def test_held_out_responses_cannot_relax_training_bounds():
    eq = compile_equation({"equation": "a*cos(theta)", "initial": {"a": 0}})
    x = np.tile(np.linspace(0, 2 * np.pi, 64), (4, 1)).astype(np.float32)
    train, held = split_trials(x)
    x[:, train] = np.arccos(0.01)
    y = np.ones_like(x)
    first = fit_equation(eq, (x, y), 100, fitter="symbfitrs", starts=1, budget_ms=250)
    y[:, held] = 1e4
    second = fit_equation(eq, (x, y), 100, fitter="symbfitrs", starts=1, budget_ms=250)
    assert first.params[0, 0] == pytest.approx(11, abs=0.01)
    np.testing.assert_allclose(first.params, second.params, atol=1e-5)
    assert second.mse > 1e6
