"""Plot fitted frontier equations as MSE against a complexity score.

Complexity is written X.YYY, where X is the number of free parameters and YYY is a
heuristic for the structure beyond them: every operator and numeric constant counts,
the X - 1 operators needed to join X parameters are free, and

    Y = extra / (extra + X),  extra = max(0, structure - (X - 1)).

So X.000 is X parameters added or multiplied together, and Y approaches 1 as the same
number of parameters is buried in more operators, constants and nesting.

    uv run python scripts/complexity_chart.py --run results/runs/session-a --output experiments/symbfitrs-muse-session
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure

from edgar_study.datasets import discovery_partition, load_dataset, prepare
from edgar_study.frontier.complexity import complexity, pareto_front
from edgar_study.frontier.protocol import fit_equation
from edgar_study.upstream import import_upstream

COLORS = ("#2f6f9f", "#c2413b", "#3f8f5f", "#8a5ba6")
DOUBLE_GAUSSIAN = "b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s)**2)"


def run_rows(wave):
    rows, seen = [], set()
    for event in wave.get("episodes", []):
        for record in event.get("candidates", []):
            if record.get("status") != "fitted":
                continue
            proposal = record.get("proposal") or {}
            text = proposal.get("equation")
            metrics = record.get("metrics") or {}
            if not text or text in seen or metrics.get("mse") is None:
                continue
            seen.add(text)
            params = len(proposal.get("initial") or {})
            rows.append(
                {
                    "equation": text,
                    "mse": float(metrics["mse"]),
                    "parameters": params,
                    "complexity": complexity(text, params),
                    "node": event.get("node"),
                }
            )
    return rows


def edgar_mse(cohort, path, starts):
    """The EDGAR model's best fit on the cohort: its grammar form and the paper's own model."""
    row = json.loads(Path(path).read_text())[0]
    from edgar_study import paper_models
    from edgar_study.frontier.grammar import compile_equation
    from edgar_study.frontier.protocol import fit_model

    equation = compile_equation({"equation": row["equation"], "initial": row["initial"]})
    grammar = fit_equation(equation, cohort, 200, starts=starts, fitter="symbfitrs").mse
    paper = fit_model(paper_models.ai_model, paper_models.ai_estimator, cohort, 200).mse
    print(f"EDGAR grammar form MSE {grammar:.5f}; paper model MSE {paper:.5f}")
    return min(grammar, paper)


def plot(series, baselines, path, cap, floor, points=()):
    figure = Figure(figsize=(10, 6), layout="constrained")
    axis = figure.subplots()
    for index, (label, rows) in enumerate(series.items()):
        color = COLORS[index % len(COLORS)]
        shown = [row for row in rows if floor <= row["mse"] <= cap]
        clipped = [row for row in rows if row["mse"] > cap]
        outside = [row for row in rows if row["mse"] < floor]
        axis.scatter(
            [row["complexity"] for row in shown],
            [row["mse"] for row in shown],
            s=16,
            color=color,
            alpha=0.7,
            linewidths=0,
            label=f"{label} ({len(rows)} equations)",
        )
        if clipped:
            axis.scatter(
                [row["complexity"] for row in clipped],
                [cap] * len(clipped),
                s=16,
                marker="^",
                color=color,
                alpha=0.4,
                linewidths=0,
            )
        if outside:
            axis.scatter(
                [row["complexity"] for row in outside],
                [floor] * len(outside),
                s=16,
                marker="v",
                color=color,
                alpha=0.4,
                linewidths=0,
            )
    for label, value, style in baselines:
        arrow = " ↑" if value < floor else (" ↓" if value > cap else "")
        axis.axhline(value, color=style[0], linestyle=style[1], lw=1.4, label=f"{label} ({value:.5f}){arrow}")
    for label, position, value, marker, color in points:
        axis.scatter([position], [value], s=90, marker=marker, color=color, zorder=5, label=label)
    front = pareto_front([row for rows in series.values() for row in rows])
    axis.step(
        [row["complexity"] for row in front],
        [row["mse"] for row in front],
        where="post",
        color="#111111",
        lw=1.3,
        linestyle="--",
        label=f"Pareto frontier ({len(front)} equations)",
    )
    axis.set_xlabel("complexity  X.YYY = parameters . extra structure")
    axis.set_ylabel("held-out MSE (0 = perfect, at the top)")
    axis.set_ylim(cap, floor)
    axis.set_title(f"MSE from {floor:.2f} to {cap:.2f} (perfect at the top)", loc="left", fontsize=10)
    print(f"axes limits (bottom, top): {axis.get_ylim()}")
    clipped = sum(1 for rows in series.values() for row in rows if row["mse"] > cap)
    outside = sum(1 for rows in series.values() for row in rows if row["mse"] < floor)
    axis.text(
        0.99,
        0.02,
        f"triangles: {clipped} equations above {cap:.2f} and {outside} below {floor:.2f}, plotted at the edges",
        transform=axis.transAxes,
        ha="right",
        fontsize=7,
        alpha=0.7,
    )
    axis.legend(fontsize=8, frameon=False)
    axis.grid(alpha=0.15)
    figure.savefig(path, dpi=150)
    print(f"Wrote {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("data/gratings_drifting_GT1_2019_04_12_1.npy"))
    parser.add_argument("--upstream", type=Path, default=Path("."))
    parser.add_argument("--seed", type=Path, default=Path("experiments/seeds/edgar-peaky.json"))
    parser.add_argument("--starts", type=int, default=10)
    parser.add_argument("--mse-min", type=float, default=None, help="Top of the MSE axis (best value).")
    parser.add_argument("--mse-max", type=float, default=None, help="Bottom of the MSE axis (worst value).")
    args = parser.parse_args(argv)
    up = import_upstream(args.upstream.resolve())
    response, angles, _ = load_dataset(args.dataset, up["utils"].extract_stimulus_related_response)
    x, y, groups, _ = prepare(response, angles, "strict-holdout-v1")
    explore, _ = discovery_partition(groups)
    cohort = (x[explore], y[explore])
    series = {}
    baseline = None
    for run in args.run:
        wave = json.loads((run / "wave.json").read_text())
        baseline = baseline if baseline is not None else wave["baseline_exploration"]["mse"]
        series[run.name] = run_rows(wave)
        print(
            f"{run.name}: {len(series[run.name])} equations, best MSE "
            f"{min(row['mse'] for row in series[run.name]):.5f}, baseline "
            f"{wave['baseline_exploration']['mse']:.5f}"
        )
    seed_row = json.loads(Path(args.seed).read_text())[0]
    seed_complexity = complexity(seed_row["equation"], len(seed_row["initial"]))
    edgar = edgar_mse(cohort, args.seed, args.starts)
    print(f"EDGAR seed MSE on the cohort: {edgar:.5f}")
    best = min((row for rows in series.values() for row in rows), key=lambda row: row["mse"])
    print(f"best equation MSE {best['mse']:.5f} at complexity {best['complexity']:.3f}: {best['equation']}")
    print("beats EDGAR seed" if best["mse"] < edgar else "nothing beats the EDGAR seed")
    args.output.mkdir(parents=True, exist_ok=True)
    plot(
        series,
        [
            ("EDGAR seed", edgar, ("#c2413b", "--")),
            ("double Gaussian", baseline, ("#2f6f9f", ":")),
        ],
        args.output / "complexity.png",
        cap=args.mse_max if args.mse_max is not None else baseline + 0.65,
        floor=args.mse_min
        if args.mse_min is not None
        else min(row["mse"] for rows in series.values() for row in rows) - 0.002,
        points=(
            ("EDGAR seed equation", seed_complexity, edgar, "*", "#c2413b"),
            ("double Gaussian", complexity(DOUBLE_GAUSSIAN, 5), baseline, "D", "#2f6f9f"),
        ),
    )


if __name__ == "__main__":
    main()
