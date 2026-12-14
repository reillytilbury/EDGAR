from edgar_study.frontier.viewer import render


def test_curve_uses_declared_parameter_order_and_distinguishes_mean_from_one_fit():
    from edgar_study.frontier.viewer import curve

    wave = _chart_wave()
    candidate = wave["episodes"][0]["candidates"][1]
    candidate["metrics"]["mean_parameters"] = [3, 2]
    example = curve(wave, "1-2")
    assert "Mean parameters" in example["label"]
    assert example["y"][::60] == [5, 1, 5]
    candidate["metrics"]["example_parameters"] = [2, 1]
    assert curve(wave, "1-2")["y"][::60] == [3, 1, 3]


def test_difference_choices_exclude_frontier_points_without_refits():
    from edgar_study.frontier.viewer import render_charts

    grid = _chart_grid()
    grid["rows"].append(dict(grid["rows"][0], name="double Gaussian"))
    page = render_charts(_chart_wave(), grid)
    options = page.split('aria-label="Curve B">')[1].split("</select>")[0]
    assert "P1" in options and "double Gaussian" in options and "P2" not in options


def test_charts_grid_defaults_to_one_a_row_and_one_b_row():
    from edgar_study.frontier.viewer import render_charts

    grid = _chart_grid()
    grid["rows"][0]["expanded_only"] = True
    grid["rows"].append(dict(grid["rows"][0], name="double Gaussian", equation="baseline", mse=2.8591))
    grid["rows"].append(dict(grid["rows"][0], name="EDGAR paper model", equation="paper", mse=2.8381))
    page = render_charts(_chart_wave(), grid)
    assert 'id="expand"' not in page and "Show full front" not in page
    curve_a = page.split('aria-label="Curve A">')[1].split("</select>")[0]
    curve_b = page.split('aria-label="Curve B">')[1].split("</select>")[0]
    assert '<option value="0" selected>P1</option>' in curve_a
    assert '<option value="2" selected>double Gaussian</option>' in curve_b
    assert "Click a Pareto point to make it A" in page


def test_charts_rows_are_not_highlighted_on_click():
    from edgar_study.frontier.viewer import render_charts

    page = render_charts(_chart_wave(), _chart_grid())
    assert "classList.toggle('active'" not in page
    assert "classList.toggle('dim'" not in page


def test_pareto_equations_share_one_idea_and_keep_their_chart_ranks():
    from edgar_study.frontier.viewer import render_charts

    wave = _chart_wave()
    wave["graph"] = [{"node": "idea-1", "text": "Kernel", "routes": []}]
    summary = "2 Pareto equations across 1 idea"
    assert summary in render_charts(wave)
    assert summary in render(wave)
    wave["graph"].extend({"node": str(i), "text": str(i), "routes": []} for i in range(20))
    page = render(wave)
    assert summary in page
    assert page.count('class="vertex pareto') == 1
    assert "P1 · MSE 2.8000" in page and "P2 · MSE 2.5000" in page
    assert "P1, P2" in page
    assert summary not in render(wave, 0)
    assert 'href="/charts?step=0"' in render(wave, 0)
    replay = render_charts(wave, step=0)
    assert summary not in replay and 'href="/?step=0"' in replay


def test_replay_keeps_the_family_map_and_positions_from_the_first_batch():
    import re

    graph = [{"node": "seed", "text": "Original", "routes": []}]
    graph.extend(
        {"node": str(i), "text": f"Child {i}", "introduced_at": i, "routes": [["seed"]]} for i in range(1, 24)
    )
    wave = {"graph": graph, "episodes": [{"node": str(i)} for i in range(1, 24)]}
    start = render(wave, 1)
    assert 'id="overview"' in start and 'id="play"' in start and 'id="speed"' in start
    assert 'data-vertex="2"' not in start
    points = re.findall(r'cx="(\d+)" cy="(\d+)"', render(wave))
    assert re.findall(r'cx="(\d+)" cy="(\d+)"', start) == points[:2]
    assert len({x for x, _ in points}) > 10


def test_gaussian_reference_is_distinct_from_fitted_points():
    from edgar_study.frontier.viewer import _pareto_figure

    for theme in ("dark", "light"):
        traces = _pareto_figure(_chart_wave(), _chart_grid(), theme)["traces"]
        colors = {t["name"]: t["marker"]["color"] for t in traces}
        assert colors["double Gaussian"] not in {colors["2 fitted equations"], colors["EDGAR paper model"]}


def test_grid_scores_follow_the_live_equation_not_the_saved_refit_or_row_order():
    from edgar_study.frontier.viewer import render_charts

    grid = _chart_grid()
    row = grid["rows"][0]
    grid["rows"] = [
        dict(row, name="old equation", equation="theta", mse=2.7),
        dict(row, name="double Gaussian", equation="baseline", mse=2.8591),
        dict(row, name="2.50 · 2p · 2.7700", equation="b + a*cos(theta)", mse=2.77),
    ]
    page = render_charts(_chart_wave(), grid)
    assert "old equation" not in page
    assert "P1 · MSE 2.8000" in page and "Curve refit 2.7700" in page
    assert "double Gaussian · MSE 2.8600" in page and "Curve refit 2.8591" in page
    assert "P2 · MSE 2.5000" in page and "No saved curves" in page
    assert page.index("P1 · MSE") < page.index("P2 · MSE") < page.index("double Gaussian · MSE")


def test_replay_exposes_the_best_scored_fit_for_the_current_batch_only():
    wave = _chart_wave()
    wave["graph"] = [{"node": "idea-1", "text": "Kernel", "routes": []}]
    assert "Batch best" not in render(wave, 0)
    preview = render(wave, 1).split("Batch best", 1)[1].split("</code>", 1)[0]
    assert "b + a*exp" in preview and "MSE 2.5" in preview


def test_large_frontier_has_searchable_cards_and_exact_route_links():
    graph = [{"node": str(i), "text": f"Idea {i}", "routes": []} for i in range(40)]
    graph[-1]["routes"] = [["0", "1"], ["2"]]
    page = render({"graph": graph})
    assert 'type="search"' in page
    assert 'class="graph"' not in page
    assert page.count('data-card="') == 40
    assert 'data-jump="39"' in page
    assert 'data-jump="0">Idea 0</button> AND ' in page


def test_whole_map_has_a_distinct_position_for_every_idea_and_marks_frontier_probes():
    import re

    wave = _chart_wave()
    wave["graph"] = [
        {"node": f"idea-{i}", "text": str(i), "routes": [[f"idea-{i - 1}"]] if i else []} for i in range(1000)
    ]
    page = render(wave)
    assert len(set(re.findall(r'cx="(\d+)" cy="(\d+)"', page))) == 1000
    assert 'class="vertex pareto current" data-vertex="idea-1"' in page
    assert page.count('class="vertex pareto') == 1
    assert 'class="vertex pareto' not in render(wave, 0)


def test_front_points_use_equation_identity_and_grid_data_is_shared():
    from edgar_study.frontier.viewer import _pareto_figure, render_charts

    grid = _chart_grid()
    grid["rows"][0]["equation"] = "b + a*cos(theta)"
    grid["observed"][0]["y"][0] = 123.456789
    grid["rows"] *= 8
    figure = _pareto_figure(_chart_wave(), grid)
    front = next(trace for trace in figure["traces"] if trace.get("mode") == "lines+markers")
    assert front["customdata"][0] == "b + a*cos(theta)"
    page = render_charts(_chart_wave(), grid)
    assert page.count("123.456789") == 1
    assert 'data-baseline="double Gaussian"' in page
    assert 'data-baseline="EDGAR paper model"' in page


def test_replay_shows_alternative_routes_without_node_status_labels():
    wave = {
        "status": "complete",
        "graph": [
            {"node": "a", "text": "A", "routes": []},
            {"node": "b", "text": "B", "routes": []},
            {"node": "c", "text": "C", "routes": [["a", "b"], ["a"]]},
        ],
        "episodes": [
            {"node": "a", "candidates": [{"status": "fitted"}]},
            {"node": "b", "candidates": [{"status": "fitted"}]},
        ],
        "shortlist": {"a": {"equation": "a < b"}},
        "claims": {"a": "supported_fit"},
    }
    earlier = render(wave, 1)
    latest = render(wave)
    assert latest.count('data-child="c"') == 2
    assert ">AND<" in latest
    for status in ("Baseline", "Ready", "Attempted", "Fitted", "Blocked", "Confirmed"):
        assert f">{status}<" not in latest
    assert "data-state=" not in latest
    assert "a &lt; b" in latest
    assert 'data-live="true"' in latest
    assert 'data-live="false"' in earlier
    assert 'data-idea-detail="a"' in latest


def test_missing_snapshot_is_a_live_waiting_page():
    view = render({})
    assert "Waiting for the first batch" in view
    assert view.count('data-node="') == 1
    assert 'data-node="double_gaussian" data-equations="1"' in view
    assert "Starting equation" in view
    assert "b + a1*exp" in view
    assert 'data-live="true"' in render({}, 0)


def test_inspector_shows_seed_and_candidate_scores_in_the_correct_batch():
    root = {
        "node": "double_gaussian",
        "text": "Double Gaussian",
        "routes": [],
        "equation": "exp(-theta**2)",
        "introduced_at": 0,
    }
    child = {
        "node": "child",
        "text": "Shift the second peak.",
        "routes": [["double_gaussian"]],
        "introduced_at": 1,
    }
    wave = {
        "version": 3,
        "graph": [root, child],
        "idea_catalog": [child],
        "baseline_exploration": {"score": 123.45},
        "episodes": [
            {
                "node": "child",
                "candidates": [{"equation": "cos(theta)", "status": "fitted", "metrics": {"score": 75.25}}],
            }
        ],
    }
    assert 'data-node="child"' not in render(wave, 0)
    view = render(wave)
    assert 'data-child="child"' in view
    assert 'data-parent="double_gaussian"' in view
    assert "0 probe(s)" in view
    assert "Fit score: 123.45" in view and "Fit score: 75.25" in view
    assert "Fit score: 75.25" not in render(wave, 0)


def test_node_metrics_come_from_one_best_scored_equation_and_follow_replay():
    def event(score, mse, parameters):
        return {
            "node": "a",
            "candidates": [
                {
                    "equation": f"{score}*theta",
                    "status": "fitted",
                    "metrics": {"score": score, "mse": mse, "parameters": parameters},
                }
            ],
        }

    wave = {
        "graph": [{"node": "a", "text": "A", "routes": []}],
        "episodes": [event(4, 0.3, 5), event(3, 0.4, 2)],
    }
    assert "Score 4 · MSE 0.3 · 5 params" in render(wave, 1)
    assert "Score 3 · MSE 0.4 · 2 params" in render(wave)


def test_probe_failure_is_visible_even_without_a_node():
    wave = {
        "version": 2,
        "graph": [],
        "idea_catalog": [{"node": "tip", "text": "Free the main-peak exponent.", "routes": []}],
        "episodes": [{"node": "tip", "error": "No proposal text returned."}],
        "replay_note": "Recorded proposals, not a new run.",
    }
    view = render(wave)
    assert "No proposal text returned." in view
    assert "Recorded proposals, not a new run." in view
    assert 'data-node="tip"' not in view


def test_idea_with_only_invalid_equations_shows_the_reason_and_retry():
    wave = {
        "graph": [
            {
                "node": "idea-1",
                "text": "Use peaks.",
                "label": "Windowed peaks",
                "routes": [],
                "introduced_at": 1,
            }
        ],
        "episodes": [
            {
                "node": "idea-1",
                "mode": "independent_root",
                "candidates": [
                    {
                        "status": "invalid",
                        "reason_code": "unsupported_operator",
                        "error": "Unknown operation.",
                    },
                    {
                        "status": "invalid",
                        "source": "retry",
                        "replaces": 1,
                        "reason_code": "invalid_syntax",
                        "error": "Not an expression.",
                        "proposal": {"equation": "<bad>"},
                    },
                ],
            }
        ],
    }
    view = render(wave)
    assert 'data-node="idea-1" data-equations="0"' in view
    assert "Windowed peaks" in view
    assert "unsupported_operator" in view
    assert "Replacement for proposal 1" in view
    assert "&lt;bad&gt;" in view


def test_growing_replay_shows_ideas_and_all_their_probes_only_when_available():
    wave = {
        "version": 2,
        "graph": [
            {
                "node": "root",
                "label": "Circular harmonics",
                "text": "Use circular harmonics.",
                "routes": [],
                "introduced_at": 0,
            },
            {
                "node": "child",
                "label": "Shift the second peak",
                "text": "Move the second peak off 180°.",
                "routes": [["root"]],
                "introduced_at": 2,
            },
        ],
        "episodes": [
            {"node": "root", "candidates": [{"equation": "cos(theta)", "status": "fitted"}]},
            {"node": "child", "candidates": [{"equation": "sin(theta)", "status": "fit_failed"}]},
            {"node": "child", "candidates": [{"equation": "cos(2*theta)", "status": "fitted"}]},
        ],
    }
    start = render(wave, 0)
    assert 'data-node="root" data-equations="0"' in start
    assert 'data-node="child"' not in render(wave, 1)
    middle = render(wave, 2)
    assert 'data-node="child" data-equations="1"' in middle
    assert "No fit score" in middle
    assert "Shift the second peak" in middle
    assert "sin(theta)" in middle
    assert "cos(2*theta)" not in middle
    latest = render(wave)
    assert 'data-node="child" data-equations="2"' in latest
    assert "Batch 2" in latest and "Batch 3" in latest
    assert "cos(2*theta)" in latest
    assert 'marker-end="url(#arrow)"' in latest


def test_landing_page_links_each_run_and_view_all_first():
    from edgar_study.frontier.viewer import render_index

    wave = _chart_wave()
    page = render_index(
        [
            {"slug": "linear-100", "label": "linear-100", "wave": wave},
            {"slug": "wide-b", "label": "wide-b", "wave": wave},
        ]
    )
    assert page.index('href="/all"') < page.index('href="/linear-100/"')
    assert 'href="/wide-b/"' in page
    assert "Best MSE 2.5000" in page


def test_view_all_pareto_combines_runs_without_neuron_grid():
    from edgar_study.frontier.viewer import render_pareto_all

    other = _chart_wave()
    other["episodes"][0]["node"] = "idea-2"
    other["episodes"][0]["candidates"] = [
        {
            "status": "fitted",
            "proposal": {"equation": "b + a*sin(theta)", "initial": {"b": 1, "a": 1}},
            "metrics": {"mse": 2.6, "parameters": 2, "score": 26.02},
        }
    ]
    page = render_pareto_all([_chart_wave(), other])
    assert "Neuron grid" not in page
    assert "2 Pareto equations across 2 ideas" in page
    assert 'href="/"' in page


def test_view_all_with_charts_uses_the_full_charts_layout():
    from edgar_study.frontier.viewer import render_pareto_all

    page = render_pareto_all([_chart_wave()], charts=_chart_grid())
    assert "Neuron grid" in page
    assert "EDGAR paper model 2.8381" in page


def test_run_render_uses_base_for_nav_and_fetches():
    page = render(_chart_wave(), base="/linear-100")
    assert 'data-base="/linear-100"' in page
    assert 'href="/linear-100/charts"' in page
    assert "dataset.base" in page


def _chart_wave():
    return {
        "baseline_exploration": {"mse": 2.86, "score": 28.65, "parameters": 5},
        "episodes": [
            {
                "node": "idea-1",
                "candidates": [
                    {
                        "status": "fitted",
                        "proposal": {
                            "equation": "b + a*exp(-0.5*(wrap(theta-m)/s)**2)",
                            "initial": {"b": 1, "a": 1, "m": 1, "s": 0.5},
                        },
                        "metrics": {"mse": 2.5, "parameters": 4, "score": 25.04},
                    },
                    {
                        "status": "fitted",
                        "proposal": {"equation": "b + a*cos(theta)", "initial": {"b": 1, "a": 1}},
                        "metrics": {"mse": 2.8, "parameters": 2, "score": 28.02},
                    },
                ],
            }
        ],
    }


def _chart_grid():
    return {
        "neurons": [11, 22, 33, 44, 55],
        "grid_x": [0, 90, 180],
        "observed": [{"x": [0, 90, 180], "y": [1, 2, 1]} for _ in range(5)],
        "rows": [
            {
                "name": "a row",
                "equation": "b + a*cos(theta)",
                "mse": 2.5,
                "color": "#c2413b",
                "curves": [[1, 2, 1] for _ in range(5)],
            }
        ],
        "edgar_mse": 2.8381,
        "edgar_complexity": 11.744,
        "double_gaussian_complexity": 5.5,
    }


def test_the_charts_tab_shows_the_pareto_scatter_first_and_then_the_neuron_grid():
    from edgar_study.frontier.viewer import render_charts

    page = render_charts(_chart_wave(), _chart_grid())
    assert page.index("perfect at the top") < page.index("Neuron grid")
    assert "P1 · MSE 2.8000" in page and "Neuron 22" in page
    assert "double Gaussian 2.8600" in page and "EDGAR paper model 2.8381" in page
    assert 'href="/charts"' in page and 'href="/"' in page
    assert "<script src=" not in page and "fetch(" not in page


def test_the_charts_tab_explains_a_missing_neuron_grid():
    from edgar_study.frontier.viewer import render_charts

    page = render_charts(_chart_wave())
    assert "perfect at the top" in page
    assert "Neuron grid not built yet" in page


def test_the_frontier_page_links_to_the_charts_tab():
    page = render({})
    assert 'href="/charts"' in page and ">Charts<" in page


def test_the_pareto_chart_clamps_the_mse_axis_and_marks_equations_outside_it():
    from edgar_study.frontier.viewer import _pareto_figure

    wave = _chart_wave()
    wave["episodes"][0]["candidates"].append(
        {
            "status": "fitted",
            "proposal": {"equation": "a*theta + b", "initial": {"a": 1, "b": 1}},
            "metrics": {"mse": 9.5, "parameters": 2, "score": 95.02},
        }
    )
    figure = _pareto_figure(wave, _chart_grid())
    bottom, top = figure["range"]
    assert bottom == 2.88 and top < bottom
    assert any(trace["marker"].get("symbol") == "triangle-up" for trace in figure["traces"])
    assert "perfect at the top" in figure["title"]


def test_light_mode_switches_the_page_class_and_the_button():
    from edgar_study.frontier.viewer import render_charts

    frontier = render({}, theme="light")
    charts = render_charts(_chart_wave(), _chart_grid(), theme="light")
    for page in (frontier, charts):
        assert 'class="light"' in page
        assert "Dark mode" in page and 'data-theme-toggle="dark"' in page
    assert "#f5f7fa" in charts


def test_the_pareto_chart_marks_the_gaussian_and_edgar_references():
    from edgar_study.frontier.viewer import _pareto_figure

    figure = _pareto_figure(_chart_wave(), _chart_grid())
    markers = {trace["name"]: trace["marker"] for trace in figure["traces"]}
    assert markers["double Gaussian"]["symbol"] == "diamond"
    assert markers["EDGAR paper model"]["symbol"] == "star"
    assert markers["EDGAR paper model"]["size"] > markers["double Gaussian"]["size"]
