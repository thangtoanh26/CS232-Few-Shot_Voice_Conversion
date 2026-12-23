"""Aggregate per-pair metrics into mean ± 95% CI markdown tables."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from fsvc.eval.metrics import mean_ci95

NUMERIC_METRICS = [
    "wer",
    "cer",
    "secs_tgt",
    "secs_src",
    "f0_corr",
    "vde",
    "f0_rmse_cents",
    "energy_corr",
    "emo_match",
    "emo_cosine",
    "esd_acc",
    "ast_out_prob",
    "utmos",
]


def _to_float(val: Any) -> float:
    try:
        return float(val)
    except Exception:
        return float("nan")


def _fmt(mean: float, ci: float) -> str:
    if not math.isfinite(mean):
        return "—"
    return f"{mean:.3f}±{ci:.3f}"


def aggregate_rows(
    rows: list[dict[str, Any]],
    group_by: tuple[str, ...] = ("method",),
    metrics: list[str] | None = None,
) -> list[dict[str, Any]]:
    ms = metrics or NUMERIC_METRICS
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        key = tuple(str(r.get(k, "")) for k in group_by)
        groups[key].append(r)

    summary: list[dict[str, Any]] = []
    for key in sorted(groups.keys()):
        g_rows = groups[key]
        rec: dict[str, Any] = {k: v for k, v in zip(group_by, key)}
        rec["n"] = len(g_rows)
        for m in ms:
            vals = [_to_float(r.get(m)) for r in g_rows]
            mu, ci = mean_ci95(vals)
            rec[m] = _fmt(mu, ci)
        summary.append(rec)
    return summary


def to_markdown_table(summary: list[dict[str, Any]]) -> str:
    if not summary:
        return "_No results found._"
    cols = list(summary[0].keys())
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in summary]
    return "\n".join([header, sep] + body)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate VC evaluation CSVs to markdown.")
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--group-by", nargs="+", default=["method"])
    parser.add_argument("--out", type=Path, default=Path("results/summary.md"))
    args = parser.parse_args()

    all_rows: list[dict[str, Any]] = []
    for csv_p in sorted(args.results_root.glob("*/metrics.csv")):
        with open(csv_p, "r", encoding="utf-8", newline="") as f:
            all_rows.extend(csv.DictReader(f))

    sections = [
        "# Tổng hợp kết quả đánh giá\n",
        "## Theo nhóm: `" + " × ".join(args.group_by) + "`\n",
        to_markdown_table(aggregate_rows(all_rows, tuple(args.group_by))),
        "\n## Theo `method × category`\n",
        to_markdown_table(aggregate_rows(all_rows, ("method", "category"))),
        "\n## Theo `method × gender_combo`\n",
        to_markdown_table(aggregate_rows(all_rows, ("method", "gender_combo"))),
        "\n## Theo `method × ref_len_s`\n",
        to_markdown_table(aggregate_rows(all_rows, ("method", "ref_len_s"))),
    ]
    text = "\n".join(sections) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
