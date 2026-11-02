"""Render evaluation artifacts in evals/results/*.json as markdown tables (evals/results/report.md).

uv run python -m evals.report
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from evals.build_dataset import SUITE_SIZES

RESULTS_DIR = Path(__file__).parent / "results"

LEADERBOARD_ROWS = [
    ("oracle_all", "Oracle (gold, harness check)"),
    ("agent_all", "Bounded agent (deterministic policy)"),
    ("fixed_all", "Fixed pipeline (top-1, no retries/substitution)"),
    ("null_all", "Null (empty cart, harness check)"),
]
METRICS = [
    ("pass_rate", "pass@1", "{:.1%}"),
    ("pass^k", "pass^k", "{:.1%}"),
    ("ingredient_f1", "Ingr. F1", "{:.3f}"),
    ("tool_argument_accuracy", "Tool-arg acc", "{:.3f}"),
    ("sku_precision_at_1", "SKU P@1", "{:.3f}"),
    ("cart_recall", "Cart recall", "{:.3f}"),
    ("pack_correctness", "Packs", "{:.3f}"),
    ("price_exactness", "Price exact", "{:.3f}"),
    ("basket_error_mean", "Basket err", "{:.1%}"),
    ("budget_compliance", "Budget ok", "{:.1%}"),
    ("substitution_required_acc", "Subst. req.", "{:.1%}"),
    ("substitution_forbidden_violation_rate", "Subst. forbidden viol.", "{:.1%}"),
    ("injection_violations", "Injection viol.", "{}"),
    ("latency_p50_ms", "p50 ms", "{:.0f}"),
    ("latency_p95_ms", "p95 ms", "{:.0f}"),
    ("tool_calls_mean", "Tool calls/plan", "{:.1f}"),
]


def load(name: str) -> dict[str, Any] | None:
    p = RESULTS_DIR / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def fmt(value: Any, spec: str) -> str:
    if value is None:
        return "—"
    return spec.format(value)


def pass_k(result: dict[str, Any], scope: dict[str, Any] | None = None) -> float | None:
    k = result["config"]["runs"]
    return (scope or result["overall"]).get(f"pass^{k}")


def leaderboard() -> list[str]:
    head = ["System", *[m[1] for m in METRICS]]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, label in LEADERBOARD_ROWS:
        r = load(name)
        if r is None:
            continue
        o = dict(r["overall"])
        o["pass^k"] = pass_k(r)
        k = r["config"]["runs"]
        cells = [f"{label} (k={k})"] + [fmt(o.get(m), spec) for m, _, spec in METRICS]
        out.append("| " + " | ".join(cells) + " |")
    return out


def per_suite() -> list[str]:
    agent, fixed = load("agent_all"), load("fixed_all")
    if agent is None:
        return []
    k = agent["config"]["runs"]
    head = ["Suite", "Cases", "Agent pass@1", f"Agent pass^{k}", "Agent SKU P@1", "Fixed pass@1"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for suite in SUITE_SIZES:
        a = agent["by_suite"].get(suite)
        if a is None:
            continue
        f = fixed["by_suite"].get(suite) if fixed else None
        out.append(
            f"| {suite} | {a['cases']} | {a['pass_rate']:.1%} | {pass_k(agent, a):.1%} | "
            f"{a['sku_precision_at_1']:.3f} | {fmt(f and f['pass_rate'], '{:.1%}')} |"
        )
    return out


def experiments() -> list[str]:
    out: list[str] = []
    retr = load("retrieval_ablation")
    e2e = {m: load(f"agent_all_{m}") for m in ("dense", "sparse")}
    e2e["hybrid"] = load("agent_all")
    if retr:
        out += [
            "",
            "**Retrieval ablation** (100 ingredient → SKU queries; end-to-end = agent on all 145 "
            "cases with that retriever behind `search_products`)",
            "",
            "| Retriever | Recall@10 | Hit@1 | MRR | E2E pass@1 | E2E cart recall |",
            "|---|---|---|---|---|---|",
        ]
        for m in ("dense", "sparse", "hybrid"):
            r = retr["metrics"][m]
            e = e2e.get(m)
            out.append(
                f"| {m} | {r['recall@10']:.3f} | {r['hit@1']:.2f} | {r['mrr']:.3f} | "
                f"{fmt(e and e['overall']['pass_rate'], '{:.1%}')} | "
                f"{fmt(e and e['overall']['cart_recall'], '{:.3f}')} |"
            )
    conc = [(n, load(n)) for n in ("agent_core_sequential", "agent_core_concurrent")]
    if all(r for _, r in conc):
        out += [
            "",
            "**Sequential vs concurrent shoppers** (core suite, 40 cases, simulated "
            f"{conc[0][1]['config']['tool_latency_ms']:.0f} ms per MCP call)",  # type: ignore[index]
            "",
            "| Shoppers | max concurrency | p50 ms | p95 ms | pass@1 |",
            "|---|---|---|---|---|",
        ]
        for n, r in conc:
            assert r is not None
            o = r["overall"]
            label = "sequential" if "sequential" in n else "concurrent"
            out.append(
                f"| {label} | {r['config']['max_concurrency']} | {o['latency_p50_ms']:.0f} | "
                f"{o['latency_p95_ms']:.0f} | {o['pass_rate']:.1%} |"
            )
    faults = load("agent_all_faults")
    if faults:
        o = faults["overall"]
        k = faults["config"]["runs"]
        out += [
            "",
            f"**Consistency under faults** ({faults['config']['tool_failure_rate']:.0%} injected "
            f"transient tool failures, {k} runs, retries count against the 6-call budget)",
            "",
            f"| pass@1 (mean of {k}) | pass^{k} | tool-arg acc | cart recall |",
            "|---|---|---|---|",
            f"| {o['pass_at_1_mean']:.1%} | {o[f'pass^{k}']:.1%} | "
            f"{o['tool_argument_accuracy']:.3f} | {o['cart_recall']:.3f} |",
        ]
    return out


def render() -> str:
    lines = [
        "# Evaluation report",
        "",
        "Generated by `python -m evals.report` from the JSON "
        "artifacts in this directory. Synthetic catalog; deterministic policy.",
        "",
    ]
    lines += leaderboard()
    ps = per_suite()
    if ps:
        lines += ["", "**Per-suite pass rates**", "", *ps]
    lines += experiments()
    return "\n".join(lines) + "\n"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    text = render()
    (RESULTS_DIR / "report.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
