"""Plot the best frontier equation against the double-Gaussian baselines.

uv run python scripts/plot_families.py --run results/runs/session-a --output experiments/symbfitrs-muse-session
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib.figure import Figure

from edgar_study import paper_models
from edgar_study.datasets import discovery_partition, load_dataset, prepare
from edgar_study.frontier.fits import double_gaussian_parent
from edgar_study.frontier.grammar import compile_equation
from edgar_study.frontier.protocol import fit_equation, fit_model
from edgar_study.upstream import import_upstream


def best_equation(wave):
    """The best reference equation from the shortlist, confirmed ones first."""
    confirmed = {row["node"] for row in wave.get("confirmation", []) if row.get("outcome") == "confirmed_fit"}
    rows = [
        {
            "node": node,
            "equation": row["equation"],
            "initial": row["initial"],
            "mse": (row.get("exploration") or {}).get("mse", np.inf),
            "confirmed": node in confirmed,
        }
        for node, row in (wave.get("shortlist") or {}).items()
    ]
    return min(rows, key=lambda row: (not row["confirmed"], row["mse"]))


def per_cell_mse(model, x, y, params):
    return np.array(
        [np.mean((np.asarray(model(x[i], *params[i])) - np.asarray(y[i])) ** 2) for i in range(len(x))]
    )


def plot(models, cohort, picks, path):
    x, y = cohort
    degrees = np.rad2deg(np.asarray(x))
    grid = np.linspace(0, 2 * np.pi, 361)
    figure = Figure(figsize=(3.1 * len(picks), 2.0 * len(models)), layout="constrained")
    axes = figure.subplots(len(models), len(picks), squeeze=False)
    for row_index, row in enumerate(models):
        for column, cell in enumerate(picks):
            axis = axes[row_index][column]
            axis.scatter(degrees[cell], np.asarray(y)[cell], s=7, color="#637b9b", alpha=0.35, linewidths=0)
            curve = np.asarray(row["model"](grid, *row["params"][cell]))
            axis.plot(np.rad2deg(grid), curve, color=row["color"], lw=1.5)
            axis.set_xticks([0, 180, 360])
            axis.tick_params(labelsize=6)
            if row_index == 0:
                axis.set_title(f"Neuron {cell:02d}", fontsize=8)
            if column == 0:
                axis.set_ylabel(f"{row['name']}\nMSE {row['mse']:.4f}", fontsize=7)
    figure.savefig(path, dpi=140)
    print(f"Wrote {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("data/gratings_drifting_GT1_2019_04_12_1.npy"))
    parser.add_argument("--upstream", type=Path, default=Path("."))
    parser.add_argument("--cells", type=int, default=5)
    parser.add_argument("--starts", type=int, default=10)
    args = parser.parse_args(argv)
    wave = json.loads((args.run / "wave.json").read_text())
    row = best_equation(wave)
    up = import_upstream(args.upstream.resolve())
    response, angles, _ = load_dataset(args.dataset, up["utils"].extract_stimulus_related_response)
    x, y, groups, _ = prepare(response, angles, "strict-holdout-v1")
    explore, _ = discovery_partition(groups)
    cohort = (x[explore], y[explore])

    equation = compile_equation({"equation": row["equation"], "initial": row["initial"]})
    best = fit_equation(equation, cohort, 200, starts=args.starts, fitter="symbfitrs")
    double = double_gaussian_parent(up, starts=args.starts, fitter="symbfitrs")
    _, double_mse, _, double_params = double.solve(cohort, 200)
    paper = fit_model(paper_models.ai_model, paper_models.ai_estimator, cohort, 200)

    errors = per_cell_mse(equation.model, cohort[0], cohort[1], best.params)
    picks = np.argsort(errors)[np.linspace(0.1, 0.9, args.cells).astype(int)]
    models = [
        {
            "name": f"Proposed family ({row['node']})",
            "model": equation.model,
            "params": best.params,
            "mse": best.mse,
            "color": "#c2413b",
        },
        {
            "name": "Double Gaussian baseline",
            "model": double.model,
            "params": double_params,
            "mse": double_mse,
            "color": "#2f6f9f",
        },
        {
            "name": "Peaky double Gaussian (EDGAR paper)",
            "model": paper_models.ai_model,
            "params": paper.params,
            "mse": paper.mse,
            "color": "#3f8f5f",
        },
    ]
    print(f"Proposed family {row['node']}: {row['equation']}")
    for entry in models:
        print(f"{entry['name']}: MSE {entry['mse']:.5f}")
    args.output.mkdir(parents=True, exist_ok=True)
    plot(models, cohort, [int(cell) for cell in picks], args.output / "best_curves.png")


if __name__ == "__main__":
    main()
