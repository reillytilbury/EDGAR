"""Interpret fitted frontier equations in neuroscience terms with the Muse model.

Reads a live (or finished) ``wave.json``, takes every fitted equation that has not been
interpreted yet, and appends one JSON record per equation to a JSONL file.
"""

import argparse
import asyncio
import json
from pathlib import Path

from edgar_study.frontier.grammar import InvalidEquation, compile_equation
from edgar_study.frontier.replies import InvalidReply, decode_json
from edgar_study.go_client import ChatClient, Ledger

PROMPT = """You are a computational neuroscientist studying orientation tuning curves of visual cortex neurons.
The stimulus angle is theta in radians; each equation predicts a cell's response.

Equation: {equation}
Declared parameters and their starting values: {initial}
Fitted parameters (mean over cells): {fitted}
Free parameters after fitting: {count}
Held-out mean squared error: {mse:.5f} (the double-Gaussian baseline on this cohort is {baseline:.5f}; lower is better)

For each parameter say, in one short sentence, what it could mean in a neuroscience sense
(for example preferred orientation, spontaneous rate, peak gain, tuning width, baseline).
Then say what this equation family claims about the neuron, and whether the fitted values look
biologically plausible. If a parameter looks degenerate (two parameters trading off), say so.

Return only a JSON object with keys:
"family": a short name for the equation family,
"parameters": an object mapping each parameter name to its interpretation,
"summary": two sentences on what the family claims and how plausible it is.
"""


def fitted_candidates(wave):
    """Every fitted equation in the wave's episodes, one per distinct equation text.

    Equations from nodes whose fit was confirmed come first, so a limited interpretation
    budget spends itself on the supported families.
    """
    seen = {}
    for event in wave.get("episodes", []):
        for record in event.get("candidates", []):
            if record.get("status") != "fitted":
                continue
            proposal = record.get("proposal") or {}
            text = proposal.get("equation")
            if not text or text in seen:
                continue
            seen[text] = {
                "node": event.get("node"),
                "wave": event.get("wave"),
                "equation": text,
                "initial": proposal.get("initial") or {},
                "metrics": record.get("metrics") or {},
            }
    supported = {node for node, claim in (wave.get("claims") or {}).items() if claim == "supported_fit"}
    return sorted(seen.values(), key=lambda row: row["node"] not in supported)


def structure_key(text, initial):
    try:
        return compile_equation({"equation": text, "initial": initial or {"a": 1.0}}).key
    except (InvalidEquation, ValueError):
        return None


def read_done(path):
    """Equations that already have an interpretation; an unreadable reply is retried later."""
    if not path.exists():
        return set()
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {row["equation"] for row in rows if row.get("interpretation")}


def parse_reply(reply):
    try:
        value = decode_json(reply)
    except InvalidReply:
        start, end = (reply or "").find("{"), (reply or "").rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            value = json.loads(reply[start : end + 1])
        except ValueError:
            return None
    if not isinstance(value, dict):
        return None
    parameters = value.get("parameters")
    return {
        "family": str(value.get("family") or ""),
        "parameters": {str(k): str(v) for k, v in parameters.items()} if isinstance(parameters, dict) else {},
        "summary": str(value.get("summary") or ""),
    }


async def interpret(run, output, model, limit):
    wave = json.loads((run / "wave.json").read_text())
    baseline = float((wave.get("baseline_exploration") or {}).get("mse") or float("nan"))
    output.parent.mkdir(parents=True, exist_ok=True)
    done = read_done(output)
    rows = [row for row in fitted_candidates(wave) if row["equation"] not in done]
    rows = rows[:limit]
    if not rows:
        print("No new fitted equations to interpret.")
        return 0
    client = ChatClient(
        run, Ledger(run / "spend.jsonl"), f"interpret-{model}", [model], max_tokens=8192, provider="muse"
    )
    written = 0
    try:
        for row in rows:
            metrics = row["metrics"]
            mean = metrics.get("mean_parameters")
            prompt = PROMPT.format(
                equation=row["equation"],
                initial=json.dumps(row["initial"]),
                fitted=(
                    json.dumps(
                        {name: round(value, 4) for name, value in zip(row["initial"], mean, strict=False)}
                    )
                    if mean
                    else "not recorded"
                ),
                count=metrics.get("parameters", "unknown"),
                mse=float(metrics.get("mse") or float("nan")),
                baseline=baseline,
            )
            reply = await client.chat(model, prompt, temperature=0.3, effort="low")
            parsed = parse_reply(reply)
            record = {
                "node": row["node"],
                "wave": row["wave"],
                "equation": row["equation"],
                "key": structure_key(row["equation"], row["initial"]),
                "mse": metrics.get("mse"),
                "score": metrics.get("score"),
                "parameters": metrics.get("parameters"),
                "interpretation": parsed,
                "reply": None if parsed else reply,
            }
            with output.open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            written += 1
    finally:
        await client.close()
    print(f"Interpreted {written} equations into {output}.")
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="muse-ember-1.1")
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args(argv)
    asyncio.run(interpret(args.run, args.output, args.model, args.limit))


if __name__ == "__main__":
    main()
