"""A complexity score for frontier equations: parameters plus the structure around them.

Complexity is written X.YYY, where X is the number of free parameters and YYY is the share of
structure beyond them: every operator and numeric constant counts, the X - 1 operators needed
to join X parameters are free, and Y = extra / (extra + X). So X.000 is X parameters added or
multiplied together and the fraction grows as the same parameters are buried in more nesting.
"""

import ast
import math

CONSTANT_NAMES = {"pi"}


def structure(text):
    """Operators and constants in an equation: everything that is not a parameter or theta."""
    tree = ast.parse(text, mode="eval")

    def count(node):
        total = 0
        if isinstance(node, (ast.BinOp, ast.Call, ast.Compare, ast.UnaryOp)):
            total += 1
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            total += 1
        if isinstance(node, ast.Name) and node.id in CONSTANT_NAMES:
            total += 1
        return total + sum(count(child) for child in ast.iter_child_nodes(node))

    return count(tree.body)


def complexity(text, params):
    """X.YYY for an equation with `params` free parameters."""
    extra = max(0, structure(text) - (params - 1))
    share = extra / (extra + params) if params else 0.0
    return params + min(share, 0.999)


def probes(wave, step=None):
    """Enumerate actual batches after the batch-zero seed refits, if any."""
    for i, seed in enumerate(wave.get("config", {}).get("seed_ideas", []), 1):
        metrics = wave["seed_metrics"][seed["node"]]
        candidate = dict(proposal=seed, status="fitted", metrics=metrics)
        yield 0, dict(node=seed["node"], seed_index=i, candidates=[candidate])
    yield from enumerate(wave.get("episodes", [])[:step], 1)


def fitted_rows(wave, step=None):
    """Distinct fitted equations, in discovery order, with zero reserved for refitted seeds."""
    seen = set()
    for batch, event in probes(wave, step):
        for i, candidate in enumerate(event.get("candidates", []), event.get("seed_index", 1)):
            if candidate.get("status") != "fitted":
                continue
            proposal = candidate.get("proposal") or {}
            metrics = candidate.get("metrics") or {}
            text, initial = proposal.get("equation"), proposal.get("initial") or {}
            if not text or text in seen or metrics.get("mse") is None:
                continue
            seen.add(text)
            yield {
                "equation": text,
                "initial": initial,
                "mse": float(metrics["mse"]),
                "parameters": len(initial),
                "complexity": complexity(text, len(initial)),
                "node": event.get("node"),
                "probe": (batch, i),
            }


def pareto_front(rows):
    """The rows no other row beats on both complexity and MSE, cheapest first."""
    front, best = [], math.inf
    for row in sorted(rows, key=lambda row: (row["complexity"], row["mse"])):
        if row["mse"] < best:
            front.append(row)
            best = row["mse"]
    return front
