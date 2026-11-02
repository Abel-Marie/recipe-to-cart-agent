"""Ablations and experiments (run after ``make eval``), then re-render the report.

    uv run python -m evals.experiments

1. Retrieval: offline Recall@10 (dense / sparse / hybrid) and the agent end-to-end on all 145
   cases with dense-only and sparse-only retrieval behind ``search_products``.
2. Sequential vs concurrent shoppers on the core suite with a simulated 20 ms per MCP call
   (in-process calls take ~2-3 ms, which would hide the effect of concurrency).
3. Consistency: 3 runs of all 145 cases with 5 % injected transient tool failures → pass^3.
"""

from __future__ import annotations

from evals import report
from evals.run import main as run
from recipe_to_cart_agent.catalog import retrieval_eval

SIMULATED_LATENCY_MS = "20"


def main() -> None:
    retrieval_eval.main([])
    for mode in ("dense", "sparse"):
        run(
            [
                "--suite",
                "all",
                "--agent",
                "agent",
                "--retrieval",
                mode,
                "--name",
                f"agent_all_{mode}",
            ]
        )
    for name, conc in (("sequential", "1"), ("concurrent", "8")):
        run(
            [
                "--suite",
                "core",
                "--agent",
                "agent",
                "--concurrency",
                conc,
                "--tool-latency-ms",
                SIMULATED_LATENCY_MS,
                "--name",
                f"agent_core_{name}",
            ]
        )
    run(
        [
            "--suite",
            "all",
            "--agent",
            "agent",
            "--runs",
            "3",
            "--failure-rate",
            "0.05",
            "--name",
            "agent_all_faults",
        ]
    )
    report.main()


if __name__ == "__main__":
    main()
