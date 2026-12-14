"""Fit validated frontier expressions on the shared training starts."""

import ast
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
import symbfitrs

from edgar_study.frontier.seed import BASE, BASE_NAMES


class _Translate(ast.NodeTransformer):
    def visit_Call(self, node):
        self.generic_visit(node)
        if node.func.id == "wrap":
            return ast.parse(f"(2*atan(tan(({ast.unparse(node.args[0])})/2)))", mode="eval").body
        return node

    def visit_Compare(self, node):
        self.generic_visit(node)
        a, b = ast.unparse(node.left), ast.unparse(node.comparators[0])
        if isinstance(node.ops[0], (ast.Gt, ast.GtE)):
            a, b = b, a
        return ast.parse(f"(0.5+0.5*tanh(10*(({b})-({a}))))", mode="eval").body


@lru_cache(maxsize=128)
def compiled(text, names):
    """Translate signed circular displacements and soft cutoffs for the Rust solver."""
    tree = _Translate().visit(ast.parse(text, mode="eval"))
    return symbfitrs.compile(ast.unparse(tree), variables=["theta"], params=list(names))


def fit(model, equation, xt, yt, starts, budget_ms):
    """Choose per neuron among starting and fitted parameters by float32 training loss."""
    if equation is None:
        raise ValueError("symbfitrs requires a symbolic expression.")
    if equation == BASE:
        text, names = BASE, BASE_NAMES
        bounds = dict(m=(0, 2 * np.pi), b=(0, None), a1=(0, None), a2=(0, None), s=(0.01, None))
    else:
        text, names = equation.text, equation.canonical_names
        scale = float(np.max(np.abs(yt)))
        bounds = {}
        for name, value in equation.initial.items():
            radius = 10 * (abs(value) + 1) + scale
            bounds[name] = (value - radius, value + radius)
    expr = compiled(text, names)
    jobs = [(expr, xt[j], yt[j], p) for start in starts for j, p in enumerate(start)]
    results = symbfitrs.Pool().fit_many(
        jobs, variables=["theta"], budget_ms=budget_ms, progress=False, bounds=bounds
    )
    fitted = starts.copy()
    for row, result in zip(fitted.reshape(len(jobs), -1), results, strict=True):
        if result.status != "error" and np.isfinite(result.loss) and np.isfinite(result.params).all():
            row[:] = result.params
    pool = np.concatenate((starts, fitted))

    def loss(params, x, y):
        return jnp.mean((model(x, *params) - y) ** 2)

    costs = np.asarray(jax.vmap(jax.vmap(loss), (0, None, None))(pool, xt, yt))
    return pool[np.where(np.isfinite(costs), costs, np.inf).argmin(axis=0), np.arange(len(xt))]
