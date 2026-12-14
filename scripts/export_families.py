"""Group a frontier run's fitted equations into families and write a readable report.

Reads a live (or finished) ``wave.json`` plus the interpretation JSONL written by
``scripts/interpret_wave.py`` and writes ``families.jsonl``, ``families.md`` and ``status.md``.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from edgar_study.frontier.grammar import InvalidEquation, compile_equation


def rows_from_wave(wave):
    rows, seen = [], set()
    for event in wave.get("episodes", []):
        for record in event.get("candidates", []):
            if record.get("status") != "fitted":
                continue
            proposal = record.get("proposal") or {}
            text, initial = proposal.get("equation"), proposal.get("initial") or {}
            if not text or text in seen:
                continue
            seen.add(text)
            try:
                key = compile_equation({"equation": text, "initial": initial}).key
            except (InvalidEquation, ValueError):
                key = None
            metrics = record.get("metrics") or {}
            rows.append(
                {
                    "node": event.get("node"),
                    "wave": event.get("wave"),
                    "key": key,
                    "equation": text,
                    "initial": initial,
                    "mse": metrics.get("mse"),
                    "score": metrics.get("score"),
                    "parameters": metrics.get("parameters"),
                    "angle_mse": metrics.get("angle_mse"),
                }
            )
    return rows


def read_interpretations(path):
    if not path.exists():
        return {}
    found = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("interpretation"):
            found[row["equation"]] = row["interpretation"]
    return found


def family_table(rows):
    families = defaultdict(list)
    for row in rows:
        families[row["key"] or row["equation"]].append(row)
    table = []
    for key, members in families.items():
        best = min(members, key=lambda row: row["mse"] if row["mse"] is not None else math.inf)
        table.append(
            {
                "key": key,
                "members": len(members),
                "best_mse": best["mse"],
                "best_score": best["score"],
                "parameters": best["parameters"],
                "best_equation": best["equation"],
                "equations": [member["equation"] for member in members],
            }
        )
    table.sort(key=lambda family: family["best_mse"] if family["best_mse"] is not None else math.inf)
    return table


def write_jsonl(path, rows):
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def pareto(table):
    """Families no other family beats on both held-out MSE and parameter count."""
    front = []
    for family in table:
        if family["best_mse"] is None:
            continue
        dominated = any(
            other["best_mse"] is not None
            and other["best_mse"] <= family["best_mse"]
            and other["parameters"] <= family["parameters"]
            and (other["best_mse"] < family["best_mse"] or other["parameters"] < family["parameters"])
            for other in table
        )
        if not dominated:
            front.append(family)
    return front


def write_markdown(path, table, interpretations, limit=40):
    lines = ["# Equation families", "", "## Accuracy and complexity front", ""]
    for family in pareto(table):
        lines.append(
            f"- MSE {family['best_mse']:.5f}, score {family['best_score']:.4f}, "
            f"{family['parameters']} parameters: `{family['best_equation']}`"
        )
    lines.append("")
    for position, family in enumerate(table[:limit], start=1):
        meaning = interpretations.get(family["best_equation"])
        lines.append(
            f"## {position}. MSE {family['best_mse']:.5f} · {family['parameters']} parameters · "
            f"{family['members']} equation(s)"
        )
        lines.append("")
        lines.append(f"`{family['best_equation']}`")
        lines.append("")
        if meaning:
            lines.append(f"**Family:** {meaning.get('family') or 'unnamed'}")
            lines.append("")
            if meaning.get("summary"):
                lines.append(meaning["summary"])
                lines.append("")
            for name, text in (meaning.get("parameters") or {}).items():
                lines.append(f"- `{name}`: {text}")
            lines.append("")
    path.write_text("\n".join(lines) + "\n")


def write_status(path, wave, table, interpretations, run):
    planned = wave.get("planned_batches")
    done = len(wave.get("episodes", []))
    baseline = wave.get("baseline_exploration") or {}
    mechanisms = {row.get("mechanism") for row in wave.get("idea_catalog", []) if row.get("mechanism")}
    counts = {}
    for family in table:
        counts[family["parameters"]] = counts.get(family["parameters"], 0) + 1
    best = min((family["best_score"] for family in table if family["best_score"] is not None), default=None)
    lines = [
        "# Frontier session status",
        "",
        f"- Run: `{run}`",
        f"- Episodes: {done} of {planned} planned",
        f"- Status: {wave.get('status')}",
        f"- Distinct fitted equations: {sum(len(family['equations']) for family in table)}",
        f"- Families: {len(table)}",
        f"- Distinct idea mechanisms: {len(mechanisms)}",
        f"- Families per parameter count: {dict(sorted(counts.items()))}",
        f"- Interpreted equations: {len(interpretations)}",
    ]
    if best is not None and baseline.get("score") is not None:
        lines.append(f"- Best family score: {best:.4f} (double-Gaussian baseline {baseline['score']:.4f})")
    lines += ["", "## Best equations", ""]
    for family in table[:15]:
        lines.append(
            f"- MSE {family['best_mse']:.5f}, {family['parameters']} parameters: `{family['best_equation']}`"
        )
    lines.append("")
    confirmation = wave.get("confirmation") or []
    if confirmation:
        confirmed = [row for row in confirmation if row.get("outcome") == "confirmed_fit"]
        lines += [
            f"Confirmed fits: {len(confirmed)} of {len(confirmation)}.",
            "",
            "## Confirmed equations",
            "",
        ]
        shortlist = wave.get("shortlist") or {}
        for row in sorted(confirmed, key=lambda row: row["metrics"]["mse"]):
            metrics = row["metrics"]
            lines.append(
                f"- MSE {metrics['mse']:.5f}, {metrics['parameters']} parameters "
                f"(`{row['node']}`): `{shortlist.get(row['node'], {}).get('equation', '')}`"
            )
        lines.append("")
    if baseline:
        lines.append(f"Double-Gaussian baseline MSE: {baseline.get('mse'):.5f}")
        lines.append("")
    path.write_text("\n".join(lines) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interpretations", type=Path, default=None)
    args = parser.parse_args(argv)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    wave = json.loads((args.run / "wave.json").read_text())
    interpretations = read_interpretations(args.interpretations or output / "interpretations.jsonl")
    rows = rows_from_wave(wave)
    table = family_table(rows)
    write_jsonl(output / "families.jsonl", table)
    write_markdown(output / "families.md", table, interpretations)
    write_status(output / "status.md", wave, table, interpretations, args.run)
    print(f"{len(rows)} fitted equations, {len(table)} families -> {output}")


if __name__ == "__main__":
    main()
