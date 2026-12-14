from edgar_study.frontier.complexity import complexity, pareto_front, structure


def test_structure_counts_operators_and_constants_but_not_parameters():
    assert structure("theta") == 0
    assert structure("a*theta + b") == 2
    assert structure("a*exp(-0.5*(wrap(theta-m)/s)**2)") == 10


def test_complexity_puts_parameters_first_and_structure_in_the_fraction():
    assert complexity("a + b + c + d + e + f + g", 7) == 7.0
    assert complexity("a*b*c*d*e*f*g", 7) == 7.0
    plain = complexity("a + b + c + d + e + f + g", 7)
    nested = complexity("a*exp(-b*(cos(theta-c)-1)*(1+d*sin(theta-c))) + e*exp(-f*(cos(theta-g)-1))", 7)
    assert nested > plain
    assert int(nested) == 7 and nested < 8


def test_pareto_front_keeps_only_rows_nothing_beats_on_both_axes():
    rows = [
        {"complexity": 5.0, "mse": 3.0},
        {"complexity": 6.0, "mse": 2.5},
        {"complexity": 6.5, "mse": 2.8},
        {"complexity": 7.0, "mse": 2.4},
        {"complexity": 8.0, "mse": 2.5},
    ]
    assert [(row["complexity"], row["mse"]) for row in pareto_front(rows)] == [
        (5.0, 3.0),
        (6.0, 2.5),
        (7.0, 2.4),
    ]
