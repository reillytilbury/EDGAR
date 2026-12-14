"""Grid of the Pareto-front equations and the two baselines, one column per neuron.

Picks five neurons that span behaviour and difficulty: orientation selectivity, tuning width,
second-lobe strength, noise and the double Gaussian's per-cell error are rank-normalised and
sampled by farthest-point so the columns are as different from one another as the data allows.
Writes the data the viewer's Charts tab reads (charts.json beside wave.json) and a
matplotlib copy of the grid.

    uv run python scripts/pareto_grid.py --run results/runs/wide-b --output experiments/symbfitrs-muse-session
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
from edgar_study.frontier.complexity import complexity, pareto_front
from edgar_study.frontier.fits import double_gaussian_parent
from edgar_study.frontier.grammar import compile_equation
from edgar_study.frontier.protocol import fit_equation, fit_model
from edgar_study.upstream import import_upstream

BINS = 36
FEATURES = ("selectivity", "width", "second lobe", "noise", "difficulty")


def collect(runs):
    rows, seen = [], set()
    for run in runs:
        wave = json.loads((run / "wave.json").read_text())
        for event in wave.get("episodes", []):
            for record in event.get("candidates", []):
                if record.get("status") != "fitted":
                    continue
                proposal = record.get("proposal") or {}
                metrics = record.get("metrics") or {}
                text, initial = proposal.get("equation"), proposal.get("initial") or {}
                if not text or text in seen or metrics.get("mse") is None:
                    continue
                seen.add(text)
                rows.append(
                    {
                        "equation": text,
                        "initial": initial,
                        "parameters": len(initial),
                        "mse": float(metrics["mse"]),
                        "complexity": complexity(text, len(initial)),
                        "node": event.get("node"),
                    }
                )
    return rows


def neuron_features(x, y, fit_params, model):
    """Per cell: selectivity, width, second-lobe strength, noise and the baseline fit error."""
    angles, responses = np.asarray(x), np.asarray(y)
    index = np.clip(((angles % (2 * np.pi)) / (2 * np.pi) * BINS).astype(int), 0, BINS - 1)
    features = []
    for cell in range(len(angles)):
        binned = np.array(
            [
                responses[cell][index[cell] == b].mean() if (index[cell] == b).any() else np.nan
                for b in range(BINS)
            ]
        )
        spread = np.array(
            [
                responses[cell][index[cell] == b].std() if (index[cell] == b).sum() > 1 else 0.0
                for b in range(BINS)
            ]
        )
        baseline, peak = np.nanmin(binned), np.nanmax(binned)
        span = max(peak - baseline, 1e-9)
        top = int(np.nanargmax(binned))
        profile = np.clip(np.nan_to_num(binned - baseline, nan=0.0), 0, None)
        resultant = np.abs(np.sum(profile * np.exp(2j * np.arange(BINS) * 2 * np.pi / BINS))) / max(
            profile.sum(), 1e-9
        )
        width = float(np.sqrt(max(-2 * np.log(max(resultant, 1e-9)), 0.0))) / 2
        fitted = np.asarray(model(np.asarray(x)[cell], *fit_params[cell]))
        features.append(
            [
                span / max(peak + baseline, 1e-9),
                width,
                (binned[(top + BINS // 2) % BINS] - baseline) / span,
                float(np.nanmean(spread)) / span,
                float(np.mean((fitted - responses[cell]) ** 2)),
            ]
        )
    return np.asarray(features)


def diverse(features, count):
    """Farthest-point sample after rank-normalising each feature; starts from the hardest cell."""
    order = np.argsort(np.argsort(features, axis=0), axis=0) / max(len(features) - 1, 1)
    chosen = [int(np.argmax(features[:, FEATURES.index("difficulty")]))]
    while len(chosen) < count:
        distances = np.min(np.linalg.norm(order[:, None, :] - order[None, chosen, :], axis=2), axis=1)
        distances[chosen] = -1
        chosen.append(int(np.argmax(distances)))
    return chosen


def grid_subset(front, count):
    """Keep the ends of the Pareto front and the steps with the largest MSE drops between them."""
    if len(front) <= count:
        return list(front)
    drops = sorted(
        range(1, len(front) - 1), key=lambda i: front[i - 1]["mse"] - front[i]["mse"], reverse=True
    )
    keep = {0, len(front) - 1, *drops[: count - 2]}
    return [front[i] for i in sorted(keep)]


def plot(rows, cohort, picks, path):
    x, y = cohort
    degrees = np.rad2deg(np.asarray(x))
    grid = np.linspace(0, 2 * np.pi, 361)
    figure = Figure(figsize=(3.0 * len(picks), 1.55 * len(rows)), layout="constrained")
    axes = figure.subplots(len(rows), len(picks), squeeze=False)
    for row_index, row in enumerate(rows):
        for column, cell in enumerate(picks):
            axis = axes[row_index][column]
            axis.scatter(degrees[cell], np.asarray(y)[cell], s=5, color="#637b9b", alpha=0.35, linewidths=0)
            curve = np.asarray(row["model"](grid, *row["params"][cell]))
            axis.plot(np.rad2deg(grid), curve, color=row["color"], lw=1.4)
            axis.set_xticks([0, 180, 360])
            axis.tick_params(labelsize=5)
            if row_index == 0:
                axis.set_title(f"Neuron {cell:02d}", fontsize=8)
            if column == 0:
                axis.set_ylabel(f"{row['name']}\nMSE {row['mse']:.4f}", fontsize=6)
    figure.savefig(path, dpi=130)
    print(f"Wrote {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("data/gratings_drifting_GT1_2019_04_12_1.npy"))
    parser.add_argument("--upstream", type=Path, default=Path("."))
    parser.add_argument("--cells", type=int, default=5)
    parser.add_argument("--starts", type=int, default=10)
    parser.add_argument(
        "--charts",
        type=Path,
        default=None,
        help="charts.json path (default: beside the first run's wave.json).",
    )
    parser.add_argument("--grid-rows", type=int, default=5, help="Pareto rows in the PNG and collapsed grid.")
    parser.add_argument("--seed", type=Path, default=Path("experiments/seeds/edgar-peaky.json"))
    args = parser.parse_args(argv)
    up = import_upstream(args.upstream.resolve())
    response, angles, _ = load_dataset(args.dataset, up["utils"].extract_stimulus_related_response)
    x, y, groups, _ = prepare(response, angles, "strict-holdout-v1")
    explore, _ = discovery_partition(groups)
    cohort = (x[explore], y[explore])

    double = double_gaussian_parent(up, starts=args.starts)
    _, double_mse, _, double_params = double.solve(cohort, 200)
    paper = fit_model(paper_models.ai_model, paper_models.ai_estimator, cohort, 200)
    features = neuron_features(cohort[0], cohort[1], double_params, double.model)
    picks = diverse(features, args.cells)
    print("Chosen neurons (original ids):", [int(explore[cell]) for cell in picks])
    for name, values in zip(FEATURES, features[picks].T, strict=True):
        print(f"  {name:11s} min {values.min():.3f} max {values.max():.3f}")

    front = pareto_front(collect(args.run))
    default = {item["equation"] for item in grid_subset(front, args.grid_rows)}
    rows = []
    for item in front:
        equation = compile_equation({"equation": item["equation"], "initial": item["initial"]})
        result = fit_equation(equation, cohort, 200, starts=args.starts)
        rows.append(
            {
                "name": f"{item['complexity']:.2f} · {item['parameters']}p · {result.mse:.4f}",
                "equation": item["equation"],
                "expanded_only": item["equation"] not in default,
                "model": equation.model,
                "params": result.params,
                "mse": result.mse,
                "color": "#c2413b",
            }
        )
    rows.append(
        {
            "name": "double Gaussian",
            "equation": "b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s)**2)",
            "model": double.model,
            "params": double_params,
            "mse": double_mse,
            "color": "#2f6f9f",
        }
    )
    rows.append(
        {
            "name": "EDGAR paper model",
            "equation": "asymmetric double generalized Gaussian, 11 parameters",
            "model": paper_models.ai_model,
            "params": paper.params,
            "mse": paper.mse,
            "color": "#3f8f5f",
        }
    )
    for row in rows:
        print(f"{row['mse']:.5f}  {row['name']}")
    args.output.mkdir(parents=True, exist_ok=True)
    preview = [row for row in rows if not row.get("expanded_only")]
    plot(preview, cohort, picks, args.output / "pareto_grid.png")

    grid = np.linspace(0, 2 * np.pi, 121)
    charts = {
        "neurons": [int(explore[cell]) for cell in picks],
        "grid_x": np.round(np.rad2deg(grid), 2).tolist(),
        "observed": [
            {
                "x": np.round(np.rad2deg(np.asarray(cohort[0])[cell]), 2).tolist(),
                "y": np.round(np.asarray(cohort[1])[cell], 4).tolist(),
            }
            for cell in picks
        ],
        "rows": [
            {
                "name": row["name"],
                "equation": row.get("equation", ""),
                "expanded_only": row.get("expanded_only", False),
                "mse": row["mse"],
                "color": row["color"],
                "curves": [
                    np.round(np.asarray(row["model"](grid, *row["params"][cell])), 4).tolist()
                    for cell in picks
                ],
            }
            for row in rows
        ],
        "edgar_mse": paper.mse,
        "edgar_complexity": complexity(
            json.loads(args.seed.read_text())[0]["equation"],
            len(json.loads(args.seed.read_text())[0]["initial"]),
        ),
        "double_gaussian_mse": double_mse,
        "double_gaussian_complexity": complexity(
            "b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s)**2)", 5
        ),
    }
    charts_path = args.charts or (args.run[0] / "charts.json")
    charts_path.write_text(json.dumps(charts))
    print(f"Wrote {charts_path}")


if __name__ == "__main__":
    main()
