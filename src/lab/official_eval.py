"""Official evaluation: write a run file, call the benchmark's own evaluate.py, tabulate.

PES rule R10: numbers that are reported come from the benchmark's evaluate.py, never from
a re-implementation. (`src/models/metrics.py` is for fast decisions with confidence intervals.)
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

# (table label, key inside report["overall"]) in the order the comparison table shows them
ROWS = [
    ("nDCG@10", "nDCG@10"),
    ("Recall@10", "Recall@10"),
    ("MRR@10", "MRR@10"),
    ("Success@10 (HitRate)", "Success@10"),
    ("Precision@10", "Precision@10"),
    ("nDCG@50", "nDCG@50"),
    ("Recall@50", "Recall@50"),
]


def write_run_file(path, query_ids, ranked_ids) -> None:
    """One JSON line per query: {"query_id": ..., "retrieved": [{"item_id": ...}, ...]} (best first)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for qid, items in zip(query_ids, ranked_ids):
            line = {"query_id": str(qid), "retrieved": [{"item_id": str(i)} for i in items]}
            f.write(json.dumps(line, ensure_ascii=False) + "\n")


def call_evaluate(evaluate_py, run_path, data_dir, report_path, cutoffs=(10, 20, 50),
                  per_query: bool = False) -> dict:
    """Runs the benchmark's evaluate.py as a subprocess and returns its JSON report.

    With `per_query=True` the script is called with `--per-query`, so the report also holds
    `report["per_query"]`: one entry per scored query (see `compact_per_query`).
    """
    cmd = [
        sys.executable, str(evaluate_py),
        "--run", str(run_path),
        "--data-dir", str(data_dir),
        "--k", *[str(k) for k in cutoffs],
        "--output", str(report_path),
    ]
    if per_query:
        cmd.append("--per-query")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"evaluate.py failed:\n{proc.stderr[-2000:]}")
    with open(report_path, encoding="utf-8") as f:
        return json.load(f)


def compact_per_query(per_query, metrics=None) -> dict[str, dict[str, float]]:
    """Keeps only {query_id: {metric: value}} from the per-query part of an evaluate.py report.

    The official script returns a list with one dict per scored query (metric keys such as
    "nDCG@10", plus "query_id", the query text and diagnostics); a dict keyed by query id is
    accepted too. Texts and nested diagnostics are dropped so the file stays small.

    Args:
        per_query: the value of report["per_query"].
        metrics: metric names to keep; None keeps every numeric entry except bookkeeping keys.

    Raises:
        ValueError: if the structure is not recognised or a query id is repeated.
    """
    skip = {"query_id", "query", "retrieved_count"}
    if isinstance(per_query, dict):
        items = [{"query_id": qid, **row} for qid, row in per_query.items()]
    elif isinstance(per_query, list):
        items = per_query
    else:
        raise ValueError(f"unrecognised per_query structure: {type(per_query).__name__}")
    out: dict[str, dict[str, float]] = {}
    for row in items:
        if not isinstance(row, dict) or "query_id" not in row:
            raise ValueError("every per-query entry must be a dict with a 'query_id'")
        qid = str(row["query_id"])
        if qid in out:
            raise ValueError(f"query_id {qid!r} appears twice in the per-query report")
        keep = metrics if metrics is not None else [
            k for k, v in row.items() if k not in skip and isinstance(v, (int, float))
            and not isinstance(v, bool)]
        missing = [k for k in keep if k not in row]
        if missing:
            raise KeyError(f"metrics {missing} not in the per-query entry of {qid!r}")
        out[qid] = {k: float(row[k]) for k in keep}
    return out


def report_table(base: dict, other: dict | None = None,
                 base_label: str = "Base", other_label: str = "Fine-tuned") -> pd.DataFrame:
    """Metric | Base | <other> | Δ | Relative, built from evaluate.py reports."""
    for rep in (base, other):
        if rep is None:
            continue
        missing = [key for _, key in ROWS if key not in rep["overall"]]
        if missing:
            raise KeyError(f"Not in report: {missing}. Available: {list(rep['overall'])}")
    rows = []
    for label, key in ROWS:
        b = base["overall"][key]
        row = {"Metric": label, base_label: round(b, 4)}
        if other is not None:
            o = other["overall"][key]
            row[other_label] = round(o, 4)
            row["Δ"] = f"{o - b:+.4f}"
            row["Relative"] = f"{(o - b) / b * 100:+.1f}%" if b else "n/a"
        rows.append(row)
    return pd.DataFrame(rows)
