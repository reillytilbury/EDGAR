"""Run a score-blind HY4 frontier wave and confirm a frozen shortlist."""

import asyncio
import fcntl
import json
import logging
from collections import Counter
from dataclasses import asdict
from functools import cache, partial
from pathlib import Path
from typing import Any

import numpy as np

from edgar_study import fitting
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
from edgar_study.frontier.seed import BASE, BASE_NAMES, BASE_PROBES, BASELINE_ID, baseline_node
from edgar_study.frontier.warm import Parent, declared_probes, warm_start
from edgar_study.go_client import GoClient, Ledger, fetch_models, is_free, load_key
from edgar_study.upstream import MSE_SCALE, PENALTY, import_upstream

MODEL = "hy4-flash-free"
log = logging.getLogger(__name__)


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
    batches=6,
    k=4,
    seed=0,
    max_iter=2000,
    final=None,
    waves=1,
    resume=False,
    new_probability=0.8,
    starts=STARTS,
    patience=PATIENCE,
    temperature=None,
    rank_bias=None,
    complexity_score=False,
):
    """Explore rolling waves, then confirm a frozen shortlist; optionally select and test once.

    Each batch is a conversation: the model may check equations before answering, and every equation
    that cannot be used is reported back for replacement, for up to `patience` follow-up turns.

    With a `temperature` (in score units) or a `rank_bias`, the scheduler weights every choice of a node by
    exploration score (the temperature by score gap, the rank bias by rank alone) and each idea's reference
    becomes its best-scoring equation. The model never sees a score.
    """
    discovery = ideas is None
    ideas = () if discovery else ideas
    validate_graph(ideas)
    if not 0 <= new_probability <= 1:
        raise ValueError("New-idea probability must be between zero and one.")
    if min(batches, k, waves, starts) < 1:
        raise ValueError("Wave count, batch count, equations per batch and starts must be positive.")
    if patience < 0:
        raise ValueError("Patience must be zero or more follow-up turns.")
    if temperature is not None and not temperature > 0:
        raise ValueError("Temperature must be positive.")
    if rank_bias is not None and (temperature is not None or not rank_bias >= 0):
        raise ValueError("Rank bias must be zero or more and cannot be combined with a temperature.")
    guided = temperature is not None or rank_bias is not None
    output.mkdir(parents=True, exist_ok=True)
    path = output / "wave.json"
    if path.exists() and not resume:
        raise FileExistsError(path)
    nodes = {i.node: i for i in ideas}
    references, metrics, attempts, depth, seen, exact = {}, {}, Counter(), Counter(), set(), {BASE}
    lineage = {}
    history: dict[str, list[bool]] = {}
    tried: dict[str, list[str]] = {}
    rng = np.random.default_rng(seed)
    born = set()
    wave: dict[str, Any] = {
        "version": 4,
        "seed": seed,
        "fit_protocol": "warm_multistart_v3",
        "idea_source": "generated" if discovery else "catalog",
        "idea_catalog": [asdict(i) for i in ideas],
        "graph": [baseline_node()],
        "planned_batches": batches * waves,
        "episodes": [],
        "confirmation": [],
        "status": "exploring",
    }
    config = {
        "batches": batches,
        "waves": waves,
        "k": k,
        "max_iter": max_iter,
        "starts": starts,
        "patience": patience,
        "finalize": final is not None,
    }
    if discovery:
        config["new_probability"] = new_probability
    if temperature is not None:
        config["temperature"] = temperature
    if rank_bias is not None:
        config["rank_bias"] = rank_bias
    if complexity_score:
        config["complexity_score"] = True
    explored: dict[str, Any] = {}
    fitted_parents: dict[tuple, tuple] = {}

    def next_choice(step):
        guide = None
        if discovery and guided or rank_bias is not None:
            scores = {node: result["score"] for node, result in metrics.items()}
            if "score" in explored:
                scores[BASELINE_ID] = explored["score"]
            guide = Guide(scores, temperature, rank_bias)
        if discovery:
            return draw_generated(nodes, references, history, rng, new_probability, step, guide)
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
            not (guided or complexity_score) or result["score"] >= metrics[node]["score"]
        ):
            return
        references[node], metrics[node], lineage[node] = candidate, result, parents

    if resume:
        saved = json.loads(path.read_text())
        explored.update(saved.get("baseline_exploration") or {})
        fields = ("version", "seed", "idea_source", "planned_batches", "fit_protocol")
        if any(saved.get(key) != json.loads(json.dumps(wave[key])) for key in fields):
            raise ValueError("Run checkpoint does not match this frontier configuration.")
        if saved.get("config", config) != config:
            raise ValueError("Run checkpoint does not match this frontier configuration.")
        if not discovery and saved["idea_catalog"] != json.loads(json.dumps(wave["idea_catalog"])):
            raise ValueError("Run checkpoint does not match the idea catalog.")
        if saved["status"] in {"complete", "no_fitted_equations"}:
            return saved
        if "selection" in saved:
            raise ValueError("Cannot resume after selection has started; locked tests are one-shot.")
        for step, event in enumerate(saved["episodes"]):
            choice = next_choice(step)
            node = event["node"]
            if not choice or any(event.get(key) != choice[key] for key in choice):
                raise ValueError("Checkpoint does not match the scheduler replay.")
            if discovery and "idea" in event:
                value = event["idea"]
                nodes[node] = Idea(
                    node,
                    value["branch"],
                    value["mechanism"],
                    value["text"],
                    tuple(map(tuple, value["routes"])),
                    value["lane"],
                    value["label"],
                )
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
            replayed = {event["node"] for event in saved["episodes"]}
            saved["graph"] = [
                row for row in saved["graph"] if row["node"] == BASELINE_ID or row["node"] in replayed
            ]
            saved["idea_catalog"] = [row for row in saved["idea_catalog"] if row["node"] in replayed]
        wave = saved
        wave.pop("active_probe", None)
        wave["confirmation"] = []
        wave["status"] = "exploring"
    wave["config"] = config
    _write(path, wave)
    baseline_fit = double_gaussian_parent(up, starts)

    def measure_node(equation, cohort, parents=()):
        model, fit, text = (
            (equation.model, solver(equation, tuple(parents)), equation.text)
            if equation is not None
            else (baseline_fit.model, baseline_fit.solve, BASE)
        )
        result = measure(model, fit, cohort, max_iter)
        if complexity_score:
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
            return solve(equation, cohort, max_iter, starts=starts, warm=warm)

        return fit

    def reference_fit(node):
        if node == BASELINE_ID:
            return baseline_fit
        return _reference_fit(node, references[node].text)

    @cache
    def _reference_fit(node, _equation):
        candidate = references[node]
        return ParentFit(node, candidate.model, candidate.estimator, solver(candidate, tuple(lineage[node])))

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

    for step in range(len(wave["episodes"]), batches * waves):
        choice = next_choice(step)
        if choice is None:
            break
        node, parents = choice["node"], choice["parents"]
        idea = nodes.get(node)
        attempts[node] += 1
        fitted = tuple(reference_fit(p) for p in parents)
        prompt = (
            generated_prompt(choice, nodes, references, k, tried.get(node, ()))
            if discovery
            else idea_prompt(idea, parents, nodes, references, k)
        ) + tool_note(patience)
        wave_number = step // batches
        event = {
            **choice,
            "mode": choice["mode"] if discovery else route_mode(idea, parents),
            "wave": wave_number + 1,
            "image_seed": seed + wave_number,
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
            batch = prepare_images(up, *explore, seed=event["image_seed"], parents=fitted, max_iter=max_iter)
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
    def __init__(self, client):
        self.client = client

    async def submit(self, batch, prompt):
        return await batch.submit(self.client, prompt, effort="none", temperature=0.5)

    async def retry(self, batch, prompt, history):
        return await batch.submit(self.client, prompt, effort="none", temperature=0.5, history=history)


def run(args):
    """Load the pinned recording and run one explicitly bounded, free-model wave."""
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


def _run(args, output):
    if min(args.waves, args.batches, args.k, args.starts) < 1 or args.seed < 0 or args.patience < 0:
        raise SystemExit("Use positive waves, batches, K and starts, and a nonnegative seed and patience.")
    ideas = None
    if args.graph is not None:
        ideas = tuple(
            Idea(
                node=row["node"],
                branch=row["branch"],
                mechanism=row["mechanism"],
                text=row["text"],
                routes=tuple(tuple(route) for route in row.get("routes", ())),
                lane=row.get("lane", "frontier"),
                label=row.get("label", ""),
            )
            for row in json.loads(args.graph.read_text())
        )
    if ideas is not None:
        validate_graph(ideas)
    if not 0 <= args.new_probability <= 1:
        raise SystemExit("--new-probability must be between zero and one.")
    if args.temperature is not None and not args.temperature > 0:
        raise SystemExit("--temperature must be positive.")
    if args.rank_bias is not None and (args.temperature is not None or not args.rank_bias >= 0):
        raise SystemExit("--rank-bias must be zero or more and cannot be combined with --temperature.")
    entry = fetch_models(load_key()).get(MODEL)
    if not entry or not is_free(entry) or "image/png" not in entry["modalities"]["input"]:
        raise SystemExit(f"{MODEL} is not confirmed free with PNG support.")
    up = import_upstream(args.upstream.resolve())
    fitting.install(up["hypothesis_engine"], "lm-bounded")
    response, angles, sha = load_dataset(args.dataset, up["utils"].extract_stimulus_related_response)
    x, y, groups, indices = prepare(response, angles, "strict-holdout-v1")
    explore, confirm = discovery_partition(groups)
    manifest = {
        "dataset_sha256": sha,
        "model": MODEL,
        "seed": args.seed,
        "discovery_partition_seed": DISCOVERY_PARTITION_SEED,
        "exploration_cells": indices["eligible_cell_ids"][explore].tolist(),
        "confirmation_cells": indices["eligible_cell_ids"][confirm].tolist(),
        "batches": args.batches,
        "k": args.k,
        "starts": args.starts,
        "patience": args.patience,
        "temperature": args.temperature,
        "rank_bias": args.rank_bias,
        "waves": args.waves,
        "finalize": args.finalize,
        "idea_source": "generated" if ideas is None else "catalog",
        "new_probability": args.new_probability if ideas is None else None,
    }
    manifest_path = output / "manifest.json"
    if args.complexity_score:
        manifest["complexity_score"] = True
    if args.resume:
        if json.loads(manifest_path.read_text()) != manifest:
            raise SystemExit("Resume requires the same dataset, split, and run options.")
    else:
        _write(manifest_path, manifest)

    def cohort(rows):
        return x[rows], y[rows]

    async def wave():
        go = GoClient(output, Ledger(output / "spend.jsonl"), output.name, [MODEL], max_tokens=8192)
        try:
            final = (cohort(groups["selection"]), cohort(groups["locked_test"])) if args.finalize else None
            return await execute(
                up,
                _Live(go),
                cohort(explore),
                cohort(confirm),
                output,
                batches=args.batches,
                k=args.k,
                seed=args.seed,
                final=final,
                waves=args.waves,
                ideas=ideas,
                new_probability=args.new_probability,
                starts=args.starts,
                patience=args.patience,
                temperature=args.temperature,
                rank_bias=args.rank_bias,
                complexity_score=args.complexity_score,
                resume=args.resume,
            )
        finally:
            await go.close()

    result = asyncio.run(wave())
    print(f"{result['status']}: {output / 'wave.json'}")
    if result["status"] != "complete":
        raise SystemExit(1)
