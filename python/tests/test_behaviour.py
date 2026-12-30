import math

import numpy as np
import pytest

import openepistats as oes
from openepistats import growth, sample_size

Y = [0, 0, 0, 1, 1, 1, 0, 1]


def num(*v):
    return [oes.numeric("x", v)]


@pytest.mark.parametrize("why, run", [
    ("perfect prediction", lambda: oes.logistic(Y, num(1, 2, 3, 4, 5, 6, 3, 7))),
    ("the same thing twice", lambda: oes.logistic(Y, num(1, 2, 3, 4, 5, 6, 9, 1) + [oes.numeric("y", [2, 4, 6, 8, 10, 12, 18, 2])])),
    ("never changes", lambda: oes.linear([1, 2, 3, 5], num(7, 7, 7, 7))),
    ("perfect order", lambda: oes.cox([1, 2, 3, 4], [1, 1, 1, 1], num(4, 3, 2, 1))),
    ("risk of 0% and 100%", lambda: oes.log_binomial([1, 1, 1, 0, 0, 0], num(1, 1, 1, 0, 0, 0))),
    ("risk of 100%", lambda: oes.log_binomial([1, 1, 1, 0, 1, 0], num(1, 1, 1, 0, 0, 0))),
])
def test_says_so_when_a_model_has_no_answer(why, run):
    with pytest.raises(oes.ModelError):
        run()


@pytest.mark.parametrize("run", [
    lambda: oes.two_by_two(-1, 2, 3, 4), lambda: oes.two_by_two(1.5, 2, 3, 4), lambda: oes.two_by_two(math.nan, 2, 3, 4), lambda: oes.two_by_two(0, 0, 3, 4),
    lambda: oes.two_by_two(10**6, 1, 1, 1), lambda: oes.stratified([(1, 2, 3, 4)]), lambda: oes.binomial(5, 4, 0.5), lambda: oes.poisson(3, -1), lambda: oes.exact_proportion(0, 0),
    lambda: sample_size.two_groups(0.2, 0.2), lambda: oes.describe([1, math.nan]), lambda: oes.describe([]), lambda: oes.compare([[1, 2]]), lambda: oes.SurveyDesign(2, weights=[1, -1]),
    lambda: oes.logistic([1, 0, None], num(1, 2, 3)), lambda: oes.logistic([1, 0, 2], num(1, 2, 3)), lambda: oes.logistic([1, 1, 1], num(1, 2, 3)), lambda: oes.logistic([1, 0], num(1, 2, 3)),
    lambda: oes.categorical("x", ["a", None, "b"]), lambda: oes.categorical("x", ["a", "b"], reference="c"), lambda: oes.cox([1, 2], [1, 1], num(1, 2), start=[1, 0]),
    lambda: growth.GrowthReference([(24, 1, 80, 0.04), (25, 1, 81, 0.04)]).at(26), lambda: oes.fisher_exact(np.full((8, 8), 20), 200_000),
])
def test_refuses_unusable_input(run):
    with pytest.raises(ValueError):
        run()


@pytest.mark.parametrize("ties", ["breslow", "efron"])
def test_splitting_a_person_into_stretches_of_time_changes_nothing(ties):
    t, e, x = [5, 8, 8, 12, 3, 9, 15, 8], [1, 1, 0, 1, 1, 0, 1, 1], [1, 0, 1, 1, 0, 0, 0, 1]
    whole = oes.cox(t, e, num(*x), ties=ties)
    # Cut everyone at 8, which is also an event time: the later stretch must not count as at risk until after 8
    rows = [r for a, b, c in zip(t, e, x) for r in ([(0, 8, 0, c), (8, a, b, c)] if a > 8 else [(0, a, b, c)])]
    start, end, event, value = zip(*rows)
    split = oes.cox(end, event, num(*value), start=start, ties=ties)
    assert split.coefficients[0].value.value == pytest.approx(whole.coefficients[0].value.value, abs=1e-9)
    assert split.log_likelihood == pytest.approx(whole.log_likelihood, abs=1e-9)


def test_dummy_and_interaction_terms_give_the_table_odds_ratios():
    # 2x2 tables for each level of z; the saturated model must reproduce their odds ratios
    rows = [(c % 2 == 0, "yes" if c < 2 else "no", f"z{k}") for k, t in enumerate([[12, 5, 7, 11], [4, 9, 8, 6]]) for c, n in enumerate(t) for _ in range(n)]
    y, x, z = zip(*rows)
    X, Z = oes.categorical("x", x), oes.categorical("z", z)
    m = oes.logistic(y, [X, Z, oes.interaction(X, Z)])
    assert [c.name for c in m.coefficients] == ["x (yes/no)", "z (z1/z0)", "x (yes/no) * z (z1/z0)", "CONSTANT"]
    assert m.ratios["x (yes/no)"].value == pytest.approx(12 * 11 / 35)
    assert m.combine([1, 0, 1, 0]) == pytest.approx([24 / 72, *(math.exp(math.log(24 / 72) + s * 1.959963984540054 * math.sqrt(1 / 4 + 1 / 9 + 1 / 8 + 1 / 6)) for s in (-1, 1))])


def test_fisher_agrees_with_the_2x2_table():
    assert oes.fisher_exact([[12, 5], [7, 29]]) == pytest.approx(oes.two_by_two(12, 5, 7, 29).fisher_two_tail)
