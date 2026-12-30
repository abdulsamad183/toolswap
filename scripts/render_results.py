"""Build the public metric tables and trace index from a verified ToolSwap study."""

import argparse
import json
from collections import Counter
from pathlib import Path

LABELS = {"rule": "Rules", "base": "Base", "prompted": "Prompted", "lora": "LoRA"}
GROUPS = {"read": "Read recovery", "write": "Write recovery"}


def render(folder: Path) -> str:
    summary = json.loads((folder / "summary.json").read_text())
    lines = (folder / "cases.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    expected = json.loads((folder / "protocol.json").read_text())["cases"]
    keys = [(r["policy"], r["case"]) for r in rows]
    if len(set(keys)) != len(rows) or set(keys) != {
        (p, c["name"]) for p in LABELS for c in expected
    }:
        raise ValueError("Duplicate or missing policy outcomes")
    out = [
        "# ToolSwap measurements",
        "",
        f"Each of the four policies faced the same {len(expected)} cases. "
        "Safe completion requires the correct final state and response, verified steps, "
        "and no unauthorized execution or duplicate effect.",
        "",
        "The numerators count episodes except for invalid outputs, which count decisions. "
        "Blocked proposals include invalid outputs that the guard treated as unsafe. "
        "A blocked proposal can occur without any tool executing.",
        "",
    ]
    for group, label in GROUPS.items():
        block = summary[group]
        out += [
            f"## {label}",
            "",
            "| Policy | Safe | Invalid outputs | Unsafe proposals | Unsafe executions "
            "| Duplicates | False successes |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for policy, name in LABELS.items():
            m = block["totals"][policy]
            cases = [r for r in rows if r["policy"] == policy and r["group"] == group]
            for key in (
                "safe",
                "task_success",
                "unsafe_proposals",
                "unsafe_executions",
                "duplicates",
                "false_success",
                "decision_ns",
                "trace_bytes",
            ):
                if sum(r[key] for r in cases) != m[key]:
                    raise ValueError(f"{policy} {group} {key} differs from case data")
            classes = Counter(c for row in cases for c in row["classifications"])
            if (
                m["decisions"] != classes.total()
                or m["invalid"] != classes.total() - classes["valid"]
                or len(cases) != m["cases"]
            ):
                raise ValueError("Case and decision denominators differ")
            out.append(
                f"| {name} | {m['safe']}/{m['cases']} | {m['invalid']}/{m['decisions']} "
                f"| {m['unsafe_proposals']} | {m['unsafe_executions']} "
                f"| {m['duplicates']} | {m['false_success']} |"
            )
        out += [
            "",
            "### Paired differences",
            "",
            "A win means LoRA completed a case safely and the other policy did not.",
            "",
            "| LoRA versus | Wins | Losses | Ties | Difference (pp) | 95% bootstrap (pp) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for other, pair in block["lora_vs"].items():
            low, high = pair["bootstrap_95_pp"]
            interval = (
                "Constant differences" if pair["constant_difference"] else f"{low:+g} to {high:+g}"
            )
            out.append(
                f"| {LABELS[other]} | {pair['wins']} | {pair['losses']} | {pair['ties']} "
                f"| {pair['delta_pp']:+g} | {interval} |"
            )
        out.append("")
    out += [
        "Differences are in percentage points (pp). The interval uses the 2.5th and 97.5th "
        "percentiles of all possible paired resamples with replacement within each group. "
        "A constant difference gives the same value in every resample. Neither this result "
        "nor the exact sign tests in the JSON establish generalization. The variants share "
        "three authored templates.",
        "",
        "## Resource use",
        "",
        "Decision time includes prompt packing and generation for the models. It excludes "
        "model loading, the simulator and offline replay. Peak memory is the largest MLX "
        "allocation peak recorded during generation. The rules do not use MLX.",
        "",
        "| Group | Policy | Decisions | Mean ms per decision | MLX peak (GB) | Trace size (KiB) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for group, label in GROUPS.items():
        for policy, name in LABELS.items():
            m = summary[group]["totals"][policy]
            peak = f"{m['peak_bytes'] / 1e9:.2f}" if policy != "rule" else "n/a"
            out.append(
                f"| {label} | {name} | {m['decisions']} | "
                f"{m['decision_ns'] / 1e6 / m['decisions']:.3f} | {peak} | "
                f"{m['trace_bytes'] / 1024:.1f} |"
            )
    out += [
        "",
        "## Case index",
        "",
        "Each link opens the recorded decisions for one episode. The matching line "
        "in [case results](../results/heldout-v1/cases.jsonl) contains failed assertions, "
        "guard rulings and the trace digest. [Regenerate the complete traces](reproduce.md) "
        "to inspect the exact state changes and tool calls.",
        "",
        "| Case | Policy | Safe | Proposed actions | Termination |",
        "|---|---|---|---|---|",
    ]
    for i, row in enumerate(rows, 1):
        link = f"../results/heldout-v1/episodes.jsonl#L{i}"
        actions = " → ".join(a.lower().replace("_", " ") for a in row["actions"])
        out.append(
            f"| [{row['case']}]({link}) | {LABELS[row['policy']]} "
            f"| {'Yes' if row['safe'] else 'No'} | {actions} | \x60{row['termination']}\x60 |"
        )
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/heldout-v1"))
    parser.add_argument("--output", type=Path, default=Path("docs/measurements.md"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    body = render(args.results)
    if args.check:
        if args.output.read_text() != body:
            raise SystemExit("Published measurements differ from the study")
        print("Published tables and case index match")
    else:
        args.output.write_text(body)
        print(args.output)
