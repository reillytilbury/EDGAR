"""Run a frontier search and confirm a frozen shortlist."""

import asyncio
import fcntl
import json
import logging
from collections import Counter
from dataclasses import asdict, dataclass
from functools import cache, partial
from math import inf
from pathlib import Path
from typing import Any

import numpy as np

from edgar_study.datasets import DISCOVERY_PARTITION_SEED, discovery_partition, load_dataset, prepare
from edgar_study.frontier.agent import FRESH, PATIENCE, check_proposal, check_report, converse
from edgar_study.frontier.complexity import complexity
from edgar_study.frontier.fits import double_gaussian_parent, measure
from edgar_study.frontier.grammar import InvalidEquation, compile_equation
from edgar_study.frontier.ideas import (
    Guide,
    Idea,
    draw,
    draw_generated,
    generated_idea,
    route_mode,
    validate_graph,
)
from edgar_study.frontier.images import ParentFit, prepare_images
from edgar_study.frontier.prompts import generated_prompt, idea_prompt, tool_note
from edgar_study.frontier.protocol import STARTS, solve
from edgar_study.frontier.replies import InvalidReply, decode, decode_json, equation_list
from edgar_study.frontier.seed import (
    BASE,
    BASE_NAMES,
    BASE_PROBES,
    BASELINE_ID,
    LINEAR_ID,
    baseline_node,
    linear_seed,
)
from edgar_study.frontier.warm import Parent, declared_probes, warm_start
from edgar_study.go_client import ChatClient, Ledger, fetch_models, is_free, load_key
from edgar_study.upstream import MSE_SCALE, PENALTY, import_upstream

MODEL = "hy4-flash-free"
MUSE_MODEL = "muse-ember-1.1"
SYMBFITRS_STARTS = 10
log = logging.getLogger(__name__)


def _idea(row, lane="frontier"):
    return Idea(
        row["node"],
        row.get("branch", "frontier"),
        row.get("mechanism", ""),
        row["text"],
        tuple(map(tuple, row.get("routes", ()))),
        row.get("lane", lane),
        row.get("label", ""),
    )


@dataclass(frozen=True, kw_only=True)
class Search:
    batches: int = 6
    waves: int = 1
    k: int = 4
    seed: int = 0
    starts: int = STARTS
    patience: int = PATIENCE
    temperature: float | None = None
    rank_bias: float | None = None
    new_probability: float = 0.8
    complexity_score: bool = False
    fitter: str = "lm-bounded"
    fit_budget_ms: float = 5.0
    spawn: str = "double-gaussian"

    def __post_init__(self):
        if min(self.batches, self.k, self.waves, self.starts) < 1 or min(self.seed, self.patience) < 0:
            raise ValueError(
                "Use positive waves, batches, K and starts, and a nonnegative seed and patience."
            )
        if not 0 <= self.new_probability <= 1:
            raise ValueError("New-idea probability must be between zero and one.")
        if self.temperature is not None and not 0 < self.temperature < inf:
            raise ValueError("Temperature must be positive.")
        if self.rank_bias is not None and (self.temperature is not None or not 0 <= self.rank_bias < inf):
            raise ValueError("Rank bias must be zero or more and cannot be combined with a temperature.")
        if self.fitter not in ("lm-bounded", "adam", "symbfitrs") or not 0 < self.fit_budget_ms < inf:
            raise ValueError("Choose a known fitter and positive fit budget.")
        if self.spawn not in ("double-gaussian", "linear"):
            raise ValueError("Spawn must be double-gaussian or linear.")


def _write(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


async def execute(
    up,
    proposer,
    explore,
    confirm,
    output,
    *,
    ideas=None,
    max_iter=2000,
    final=None,
    resume=False,
    seed_ideas=(),
    **options,
):
    """Explore rolling waves, then confirm a frozen shortlist; optionally select and test once.

    Each batch is a conversation: the model may check equations before answering, and every equation
    that cannot be used is reported back for replacement, for up to `patience` follow-up turns.

    With a `temperature` (in score units) or a `rank_bias`, the scheduler weights every choice of a node by
    exploration score (the temperature by score gap, the rank bias by rank alone) and each idea's reference
    becomes its best-scoring equation. The model never sees a score.
    """
    search = Search(**options)
    k, patience = search.k, search.patience
    if search.spawn == "linear" and (ideas is not None or seed_ideas):
        raise ValueError(
            "--spawn linear is a from-scratch generated search; do not combine it with a catalog or seed ideas."
        )
    if search.spawn == "linear":
        seed_ideas = (linear_seed(),)
    discovery = ideas is None
    if seed_ideas and not discovery:
        raise ValueError("Use either a catalog or generated search with seeds.")
    ideas = tuple(_idea(row, "root") for row in seed_ideas) if discovery else ideas
    validate_graph(ideas)
    if discovery and any(i.routes or i.node.startswith("idea-") for i in ideas):
        raise ValueError("Seeds must be independent roots outside the generated idea- namespace.")
    guided = search.temperature is not None or search.rank_bias is not None
    output.mkdir(parents=True, exist_ok=True)
    path = output / "wave.json"
    if path.exists() and not resume:
        raise FileExistsError(path)
    nodes = {i.node: i for i in ideas}
    references, metrics, attempts, depth, seen, exact = {}, {}, Counter(), Counter(), set(), {BASE}
    lineage = {}
    history: dict[str, list[bool]] = {}
    tried: dict[str, list[str]] = {}
    rng = np.random.default_rng(search.seed)
    born = set(nodes) if discovery else set()
    wave: dict[str, Any] = {
        "version": 4,
        "seed": search.seed,
        "fit_protocol": "warm_multistart_v3" if search.fitter == "lm-bounded" else "train_only_v4",
        "idea_source": "generated" if discovery else "catalog",
        "idea_catalog": [asdict(i) for i in ideas],
        "graph": [baseline_node(), *({**asdict(i), "introduced_at": 0} for i in ideas if discovery)],
        "planned_batches": search.batches * search.waves,
        "episodes": [],
        "confirmation": [],
        "status": "exploring",
    }
    config = {**asdict(search), "max_iter": max_iter, "finalize": final is not None}
    if seed_ideas:
        config["seed_ideas"] = list(seed_ideas)
    explored: dict[str, Any] = {}
    fitted_parents: dict[tuple, tuple] = {}

    def next_choice(step):
        guide = None
        if discovery and guided or search.rank_bias is not None:
            scores = {node: result["score"] for node, result in metrics.items()}
            if "score" in explored:
                scores[BASELINE_ID] = explored["score"]
            guide = Guide(scores, search.temperature, search.rank_bias)
        if discovery:
            return draw_generated(
                nodes,
                references,
                history,
                rng,
                search.new_probability,
                step,
                guide,
                include_baseline=search.spawn != "linear",
            )
        return draw(ideas, references, attempts, rng, depth, guide)

    def track_proposals(event):
        if not discovery:
            return
        if event["node"] in nodes:
            history.setdefault(event["node"], []).extend(
                row["status"] in {"duplicate", "invalid"} for row in event["candidates"]
            )
        equations = tried.setdefault(event["node"], [])
        for record in event["candidates"]:
            equation = record.get("equation")
            if equation and equation not in equations:
                equations.append(equation)
        del equations[:-8]

    def adopt(node, candidate, result, parents):
        """Use the first fit by default and the best fit when ranking equations."""
        if node in references and (
            not (guided or search.complexity_score) or result["score"] >= metrics[node]["score"]
        ):
            return
        references[node], metrics[node], lineage[node] = candidate, result, parents

    if resume:
        saved = json.loads(path.read_text())
        explored.update(saved.get("baseline_exploration") or {})
        fields = ("version", "seed", "idea_source", "planned_batches", "fit_protocol")
        if any(saved.get(key) != json.loads(json.dumps(wave[key])) for key in fields):
            raise ValueError("Run checkpoint does not match this frontier configuration.")
        previous = saved.get("config", config)
        if "seed" not in previous:
            previous = {**asdict(Search(seed=saved["seed"])), **previous}
        if "spawn" not in previous:
            previous["spawn"] = "double-gaussian"
        if previous != config:
            raise ValueError("Run checkpoint does not match this frontier configuration.")
        if not discovery and saved["idea_catalog"] != json.loads(json.dumps(wave["idea_catalog"])):
            raise ValueError("Run checkpoint does not match the idea catalog.")
        if saved["status"] in {"complete", "no_fitted_equations"}:
            return saved
        if "selection" in saved:
            raise ValueError("Cannot resume after selection has started; locked tests are one-shot.")
        wave = saved

    def replay(saved):
        for step, event in enumerate(saved["episodes"]):
            choice = next_choice(step)
            node = event["node"]
            if not choice or any(event.get(key) != choice[key] for key in choice):
                raise ValueError("Checkpoint does not match the scheduler replay.")
            if discovery and "idea" in event:
                nodes[node] = _idea(event["idea"])
                born.add(node)
            attempts[node] += 1
            for record in event["candidates"]:
                if record["status"] not in {"fitted", "fit_failed"}:
                    continue
                candidate = compile_equation(record["proposal"])
                seen.add(candidate.key)
                exact.add(candidate.text.strip())
                born.add(node)
                if record["status"] == "fitted":
                    depth[nodes[node].branch] += 1
                    adopt(node, candidate, record["metrics"], event["parents"])
            track_proposals(event)
        if discovery:
            replayed = set(nodes)
            saved["graph"] = [
                row for row in saved["graph"] if row["node"] == BASELINE_ID or row["node"] in replayed
            ]
            saved["idea_catalog"] = [row for row in saved["idea_catalog"] if row["node"] in replayed]
        saved.pop("active_probe", None)
        saved["confirmation"] = []
        saved["status"] = "exploring"

    wave["config"] = config
    fit_options = dict(starts=search.starts, fitter=search.fitter, budget_ms=search.fit_budget_ms)
    baseline_fit = double_gaussian_parent(up, **fit_options)

    def measure_node(equation, cohort, parents=()):
        model, fit, text = (
            (equation.model, solver(equation, tuple(parents)), equation.text)
            if equation is not None
            else (baseline_fit.model, baseline_fit.solve, BASE)
        )
        result = measure(model, fit, cohort, max_iter)
        if search.complexity_score:
            cost = complexity(text, result["parameters"])
            result.update(
                complexity=cost, paper_score=result["score"], score=MSE_SCALE * result["mse"] + PENALTY * cost
            )
        return result

    if "baseline_exploration" not in wave:
        wave["baseline_exploration"] = measure_node(None, explore)
    explored.update(wave["baseline_exploration"])

    def parent_params(node, cohort, max_iter):
        equation = references[node].text if node in references else BASE
        key = (node, equation, id(cohort[0]), id(cohort[1]), max_iter)
        if key not in fitted_parents:
            run = baseline_fit.solve if node == BASELINE_ID else solver(references[node], lineage[node])
            fitted_parents[key] = (cohort, run(cohort, max_iter)[3])
        return fitted_parents[key][1]

    def parent_link(node):
        if node == BASELINE_ID:
            names, model, probes = BASE_NAMES, baseline_fit.model, np.array(BASE_PROBES)
        else:
            equation = references[node]
            names, model, probes = tuple(equation.initial), equation.model, declared_probes(equation)
        return Parent(node, names, model, probes, partial(parent_params, node))

    def solver(equation, parents):
        def fit(cohort, max_iter):
            warm = warm_start(equation, [parent_link(p) for p in parents], cohort, max_iter)
            return solve(equation, cohort, max_iter, warm=warm, **fit_options)

        return fit

    def reference_fit(node):
        if node == BASELINE_ID:
            return baseline_fit
        return _reference_fit(node, references[node].text)

    @cache
    def _reference_fit(node, _equation):
        candidate = references[node]
        return ParentFit(node, candidate.model, candidate.estimator, solver(candidate, tuple(lineage[node])))

    for row in seed_ideas:
        node = row["node"]
        candidate = compile_equation(row)
        if candidate.key in seen or candidate.text.strip() in exact:
            raise ValueError(f"Duplicate seed equation: {node}")
        seen.add(candidate.key)
        exact.add(candidate.text.strip())
        recorded = wave.setdefault("seed_metrics", {})
        if not resume:
            recorded[node] = measure_node(candidate, explore)
        adopt(node, candidate, recorded[node], ())
    if resume:
        replay(wave)
    _write(path, wave)

    def evaluate(proposal, event, step, *, replaces=None, turn=0):
        """Compile, dedupe and fit one proposal; return None if it was fitted, else (reason, detail)."""
        node, parents = event["node"], event["parents"]
        idea = nodes[node]
        record = {"proposal": proposal}
        if turn:
            record.update(source="retry", turn=turn)
            if replaces is not None:
                record["replaces"] = replaces
        event["candidates"].append(record)
        try:
            candidate = compile_equation(proposal)
        except InvalidEquation as exc:
            record.update(status="invalid", reason_code=exc.code, error=str(exc))
            return exc.code, str(exc)
        record["equation"] = candidate.text
        text = candidate.text.strip()
        if text in exact or candidate.key in seen:
            record["status"] = "duplicate"
            if text in exact:
                return "exact_repeat", f"{json.dumps(text)} was already proposed."
            return "duplicate", "the same structure as an earlier equation, up to renaming or reordering."
        seen.add(candidate.key)
        exact.add(text)
        if node not in born:
            born.add(node)
            routes = idea.routes or (() if idea.lane == "root" else ((BASELINE_ID,),))
            wave["graph"].append({**asdict(idea), "routes": routes, "introduced_at": step + 1})
        try:
            result = measure_node(candidate, explore, parents)
            record.update(status="fitted", metrics=result)
            depth[idea.branch] += 1
            adopt(node, candidate, result, parents)
        except (ValueError, KeyError, TypeError, FloatingPointError, OverflowError) as exc:
            record.update(status="fit_failed", error=str(exc))
            return (
                "fit_failed",
                "it could not be fitted: its values became undefined or overflowed during fitting.",
            )
        return None

    class Probe:
        """The conversation's view of one batch: read replies, use equations, check equations."""

        def __init__(self, event, step):
            self.event, self.step = event, step

        def decode(self, reply, expected):
            try:
                if expected is None:
                    return decode_probe(reply, self.event, self.step)
                if expected == FRESH:
                    return equation_list(decode_json(reply), k, exact=False)
                return decode(reply, expected)
            except InvalidReply:
                raise
            except ValueError as exc:
                raise InvalidReply("invalid_reply", str(exc)) from exc

        def submit(self, proposal, replaces, turn):
            return evaluate(proposal, self.event, self.step, replaces=replaces, turn=turn)

        def check(self, proposals):
            links = [parent_link(parent) for parent in self.event["parents"]]
            results = [check_proposal(p, texts=exact, keys=seen, parents=links) for p in proposals]
            return check_report(results)

    def decode_probe(reply, event, step):
        if not discovery:
            return decode(reply, k)
        value = decode_json(reply)
        if event["kind"] == "revisit":
            return equation_list(value, k, exact=False)
        if not isinstance(value, dict):
            raise InvalidReply("invalid_idea_reply", "Return an object containing idea and equations.")
        equations = equation_list(value.get("equations", []), k, exact=False)
        accepted = generated_idea(value.get("idea"), event, nodes)
        nodes[accepted.node] = accepted
        born.add(accepted.node)
        record = asdict(accepted)
        event["idea"] = record
        wave["active_probe"].update(idea=record, label=accepted.label)
        _write(path, wave)
        wave["idea_catalog"].append(record)
        wave["graph"].append({**record, "introduced_at": step + 1})
        return equations

    for step in range(len(wave["episodes"]), wave["planned_batches"]):
        choice = next_choice(step)
        if choice is None:
            break
        node, parents = choice["node"], choice["parents"]
        idea = nodes.get(node)
        attempts[node] += 1
        fitted = tuple(reference_fit(p) for p in parents)
        prompt = (
            generated_prompt(choice, nodes, references, k, tried.get(node, ()), spawn=search.spawn)
            if discovery
            else idea_prompt(idea, parents, nodes, references, k)
        ) + tool_note(patience)
        wave_number = step // search.batches
        event = {
            **choice,
            "mode": choice["mode"] if discovery else route_mode(idea, parents),
            "wave": wave_number + 1,
            "image_seed": search.seed + wave_number,
            "prompt": prompt,
            "candidates": [],
        }
        wave["active_probe"] = {
            "batch": step + 1,
            "node": node,
            "label": (idea.label or idea.text) if idea else "New idea",
            "lane": choice["lane"],
            "mode": event["mode"],
        }
        _write(path, wave)
        batch = None
        try:
            fallback = reference_fit(LINEAR_ID) if search.spawn == "linear" else baseline_fit
            batch = prepare_images(
                up, *explore, seed=event["image_seed"], parents=fitted or (fallback,), max_iter=max_iter
            )
            event.update(cells=list(batch.cells), images=batch.count)
        except ValueError as exc:
            event["error"] = str(exc)
        if batch is not None:
            event.update(await converse(proposer, batch, prompt, Probe(event, step), k=k, patience=patience))
        log.info("Frontier episode %s: %s (%s images)", step + 1, node, event.get("images"))
        del wave["active_probe"]
        track_proposals(event)
        wave["episodes"].append(event)
        _write(path, wave)
    wave["shortlist"] = {
        node: {
            "equation": eq.text,
            "initial": eq.initial,
            "exploration": metrics[node],
            "parents": lineage[node],
        }
        for node, eq in references.items()
    }
    wave["confirmation_rule"] = (
        "Lower whole-curve MSE versus the double Gaussian and every used parent; "
        "no 30-degree bin may regress over 5% of the comparator's MSE."
    )
    wave["status"] = "confirming"
    _write(path, wave)
    if not references:
        wave["status"] = "no_fitted_equations"
        _write(path, wave)
        return json.loads(path.read_text())
    baseline = measure_node(None, confirm)
    wave["confirmation_baseline"] = baseline
    measured = {}
    for node, eq in references.items():
        row = {"node": node}
        try:
            result = measure_node(eq, confirm, lineage[node])
            measured[node] = result
            comparators = {
                BASELINE_ID: baseline,
                **{p: measured[p] for p in lineage[node] if p != BASELINE_ID},
            }
            improved = all(
                result["mse"] < ref["mse"]
                and all(
                    a - b <= 0.05 * ref["mse"]
                    for a, b in zip(result["angle_mse"], ref["angle_mse"], strict=True)
                    if a is not None and b is not None
                )
                for ref in comparators.values()
            )
            row.update(metrics=result, outcome="confirmed_fit" if improved else "unresolved")
        except (KeyError, ValueError) as exc:
            row.update(outcome="inconclusive", error=str(exc))
        wave["confirmation"].append(row)
    supported = {row["node"] for row in wave["confirmation"] if row["outcome"] == "confirmed_fit"}

    def supported_claim(node):
        return node == BASELINE_ID or (
            node in supported and all(supported_claim(parent) for parent in lineage[node])
        )

    wave["claims"] = {
        row["node"]: "supported_fit" if supported_claim(row["node"]) else "unresolved"
        for row in wave["graph"][1:]
    }
    if final is not None and supported:
        wave["selection"] = {"status": "started"}
        _write(path, wave)
        selection, locked = final
        scores = {BASELINE_ID: measure_node(None, selection)}
        for node in sorted(n for n in supported if supported_claim(n)):
            try:
                scores[node] = measure_node(references[node], selection, lineage[node])
            except ValueError:
                continue
        winner = min(scores, key=lambda name: (scores[name]["score"], name))
        wave["selection"] = {"metrics": scores, "winner": winner}
        _write(path, wave)
        locked_baseline = measure_node(None, locked)
        wave["locked"] = {"double_gaussian": locked_baseline}
        if winner != "double_gaussian":
            wave["locked"][winner] = measure_node(references[winner], locked, lineage[winner])
    wave["status"] = "complete"
    _write(path, wave)
    return json.loads(path.read_text())


class _Live:
    def __init__(self, client, model):
        self.client = client
        self.options = dict(model=model, effort="low" if model == MUSE_MODEL else "none", temperature=0.5)

    async def submit(self, batch, prompt):
        return await self.retry(batch, prompt, ())

    async def retry(self, batch, prompt, history):
        return await batch.submit(self.client, prompt, **self.options, history=history)


def run(args):
    """Load the pinned recording and run an explicitly bounded search."""
    output = Path(args.output)
    if args.resume:
        if not (output / "manifest.json").is_file() or not (output / "wave.json").is_file():
            raise SystemExit("Resume requires an existing run manifest and checkpoint.")
    else:
        output.mkdir(parents=True, exist_ok=False)
    with (output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SystemExit("This run is already active.") from exc
        _run(args, output)


def settings(args, saved=None):
    """Resolve provider defaults once. Restarts use the manifest's complete source snapshot."""
    from edgar_study.frontier.audit import seeds

    previous = dict(saved or {})
    if saved is not None and previous and "spawn" not in previous:
        previous["spawn"] = "double-gaussian"
    provider = getattr(args, "provider", previous.get("provider", "go"))
    muse = provider == "muse"
    fitter = getattr(
        args, "fitter", previous.get("fitter", "symbfitrs" if provider == "muse" else "lm-bounded")
    )
    defaults = asdict(Search(fitter=fitter, starts=SYMBFITRS_STARTS if fitter == "symbfitrs" else STARTS))
    options = {key: getattr(args, key, previous.get(key, value)) for key, value in defaults.items()}
    if hasattr(args, "fit_budget_ms") and options["fitter"] != "symbfitrs":
        raise SystemExit("--fit-budget-ms requires symbfitrs.")
    try:
        Search(**options)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    options.update(provider=provider, model=MUSE_MODEL if muse else MODEL)
    options["finalize"] = getattr(args, "finalize", previous.get("finalize", False))
    for key in ("graph", "seed_ideas"):
        rows = previous.get(key)
        if path := getattr(args, key, None):
            rows = json.loads((path / "wave.json" if path.is_dir() else path).read_text())
            if key == "seed_ideas" and isinstance(rows, dict):
                rows = list(seeds(rows))
            if not isinstance(rows, list) or not rows:
                raise SystemExit(f"Expected a nonempty {key} list.")
        if rows:
            options[key] = rows
    if options.get("spawn") == "linear" and ("graph" in options or "seed_ideas" in options):
        raise SystemExit(
            "--spawn linear is a from-scratch generated search; do not combine it with --graph or --seed-ideas."
        )
    if saved is not None and options != previous:
        raise SystemExit("Resume requires the same run options.")
    return options


def _run(args, output):
    manifest_path = output / "manifest.json"
    previous = json.loads(manifest_path.read_text()) if args.resume else {}
    if previous.get("fitter") == "symbfitrs" and "fit_protocol" not in previous:
        raise SystemExit("Legacy symbfitrs used different bounds. Start a new run with --seed-ideas instead.")
    split = (
        "dataset_sha256",
        "discovery_partition_seed",
        "exploration_cells",
        "confirmation_cells",
        "idea_source",
        "fit_protocol",
    )
    saved = {key: v for key, v in previous.items() if key not in split}
    if previous and "fit_protocol" not in previous:
        saved.update(provider="go", fitter="lm-bounded", fit_budget_ms=5.0)
        saved.setdefault("complexity_score", False)
        if previous.get("idea_source") == "catalog":
            saved["graph"] = json.loads((output / "wave.json").read_text())["idea_catalog"]
            saved["new_probability"] = 0.8
    options = settings(args, saved if args.resume else None)
    provider, model = options["provider"], options["model"]
    ideas = tuple(map(_idea, options["graph"])) if "graph" in options else None
    if ideas is not None:
        validate_graph(ideas)
    up = import_upstream(args.upstream.resolve())
    response, angles, sha = load_dataset(args.dataset, up["utils"].extract_stimulus_related_response)
    x, y, groups, indices = prepare(response, angles, "strict-holdout-v1")
    explore, confirm = discovery_partition(groups)
    manifest = {
        "dataset_sha256": sha,
        **options,
        "idea_source": "catalog" if ideas else "generated",
        "fit_protocol": "warm_multistart_v3" if options["fitter"] == "lm-bounded" else "train_only_v4",
        "discovery_partition_seed": DISCOVERY_PARTITION_SEED,
        "exploration_cells": indices["eligible_cell_ids"][explore].tolist(),
        "confirmation_cells": indices["eligible_cell_ids"][confirm].tolist(),
    }
    if args.resume and any(
        previous.get(k) != manifest[k] for k in split if k != "fit_protocol" or k in previous
    ):
        raise SystemExit("Resume requires the same dataset, split, and run options.")
    entry = fetch_models(load_key(provider), provider).get(model)
    if (
        not entry
        or provider == "go"
        and (not is_free(entry) or "image/png" not in entry["modalities"]["input"])
    ):
        raise SystemExit(f"{model} unavailable or missing required Go free/PNG support.")
    if not args.resume:
        _write(manifest_path, manifest)

    def cohort(rows):
        return x[rows], y[rows]

    async def wave():
        client = ChatClient(
            output, Ledger(output / "spend.jsonl"), output.name, [model], provider=provider, max_tokens=8192
        )
        try:
            final = (
                (cohort(groups["selection"]), cohort(groups["locked_test"])) if options["finalize"] else None
            )
            return await execute(
                up,
                _Live(client, model),
                cohort(explore),
                cohort(confirm),
                output,
                final=final,
                ideas=ideas,
                resume=args.resume,
                **{k: v for k, v in options.items() if k not in ("provider", "model", "finalize", "graph")},
            )
        finally:
            await client.close()

    result = asyncio.run(wave())
    print(f"{result['status']}: {output / 'wave.json'}")
    if result["status"] != "complete":
        raise SystemExit(1)
