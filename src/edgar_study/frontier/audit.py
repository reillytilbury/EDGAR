"""Offline, one-step diagnostics for randomized generated searches."""

import json
from collections import Counter, defaultdict

from edgar_study.frontier.complexity import fitted_rows, pareto_front
from edgar_study.frontier.ideas import Guide
from edgar_study.frontier.seed import BASELINE_ID


def seeds(wave):
    """Start each frontier equation as an independent root with its own initial values."""
    graph = {row["node"]: row for row in wave["graph"]}
    for i, row in enumerate(pareto_front(fitted_rows(wave)), 1):
        idea = graph[row["node"]]
        yield {
            "node": f"seed-P{i}",
            "label": f"P{i} · {idea.get('label') or row['node']}",
            "text": idea["text"],
            "mechanism": idea.get("mechanism", ""),
            "equation": row["equation"],
            "initial": row["initial"],
        }


def _estimate(draws, bias):
    weights = [ratios[bias] for ratios, _ in draws]
    total = sum(weights)
    return {
        "bias": bias,
        "ess": total**2 / sum(w * w for w in weights),
        **{
            key: sum(ratios[bias] * outcome[key] for ratios, outcome in draws) / total
            for key in ("beat_baseline", "front")
        },
    }


def audit(wave):
    """Reweight single-parent draws by prior best score, holding logged histories and modes fixed.

    Unknown seed scores retain uniform probability. Failures count as zero yield. A front hit means
    at least one new equation survived on the exploration frontier at the end of that batch.
    """
    baseline = wave["baseline_exploration"]
    scores = {BASELINE_ID: baseline["score"]}
    scores.update({node: m["score"] for node, m in wave.get("seed_metrics", {}).items()})
    modes = defaultdict(Counter)
    batches = defaultdict(list)
    for row in fitted_rows(wave):
        batches[row["probe"][0]].append(row)
    front, draws = pareto_front(batches[0]), []
    for step, event in enumerate(wave["episodes"], 1):
        rows = batches[step]
        front = pareto_front(front + rows)
        outcome = dict(
            batches=1,
            fitted=int(bool(rows)),
            beat_baseline=int(any(r["mse"] < baseline["mse"] for r in rows)),
            front=int(any(r["probe"][0] == step for r in front)),
        )
        modes[event["mode"]].update(outcome)
        pool = event.get("eligible_parents", [])
        if event.get("kind") == "new" and len(event["parents"]) == 1 and len(pool) > 1:
            parent = event["parents"][0]
            logged = event.get("parent_probabilities")
            if logged and min(logged.values()) <= 0:
                raise ValueError("Cannot evaluate uniform sampling: a parent had zero probability.")
            ratio = 1 / (len(pool) * logged[parent]) if logged else 1.0
            known = [p for p in pool if p in scores]
            ratios = {0: ratio}
            for bias in (3, 9):
                weights = Guide(scores, rank_bias=bias).weights(known)
                ratios[bias] = ratio * (
                    len(known) * weights[parent] / sum(weights.values()) if parent in weights else 1.0
                )
            draws.append((ratios, outcome))
        for row in rows:
            score = event["candidates"][row["probe"][1] - 1]["metrics"]["score"]
            scores[row["node"]] = min(score, scores.get(row["node"], score))
    mid = (len(draws) + 1) // 2
    return {
        "modes": modes,
        "single_parent": {
            name: [_estimate(part, bias) for bias in (0, 3, 9)]
            for name, part in (("all", draws), ("early", draws[:mid]), ("late", draws[mid:]))
            if part
        },
    }


def run(args):
    """Audit a checkpoint and optionally export its current frontier for a new run."""
    path = args.run / "wave.json" if args.run.is_dir() else args.run
    wave = json.loads(path.read_text())
    result = audit(wave)
    if args.seeds:
        rows = list(seeds(wave))
        if not rows:
            raise SystemExit("No fitted equations to seed.")
        with args.seeds.open("x") as stream:
            json.dump(rows, stream, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2))
