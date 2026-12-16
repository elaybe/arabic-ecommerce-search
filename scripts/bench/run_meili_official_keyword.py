"""Reproduce the official Meilisearch keyword-only baseline on the full benchmark.

Everything is the benchmark's own: raw corpus and queries (no preprocessing), the published scripts in
`examples/meilisearch/` run unmodified with `--mode keyword` (no embedder), and the official
`evaluate.py`. Only the Meilisearch binary version is ours to pick.

Result (2026-11-30, Meilisearch v1.15.2): nDCG@10 0.6458, Recall@10 0.5169, MRR@10 0.7706, Recall@50 0.7031.

Usage:
    python scripts/bench/run_meili_official_keyword.py --workdir /tmp/meili-official --meili-version v1.15.2
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BENCH_REPO = "prestoai/arabic-ecom-search-bench"
BENCH_FILES = [
    "data/corpus.jsonl", "data/queries.jsonl", "data/qrels.tsv", "data/candidates.jsonl", "data/meta.json",
    "evaluate.py", "examples/meilisearch/generate_results.py",
    "examples/meilisearch/sync_meilisearch_documents.py",
]
MEILI_URL = "https://github.com/meilisearch/meilisearch/releases/download/{v}/meilisearch-linux-amd64"
INDEX = "bench_keyword"


def fetch(url: str, dest: Path) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dest)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--workdir", type=Path, required=True)
    p.add_argument("--meili-version", default="v1.15.2")
    p.add_argument("--port", type=int, default=7711)
    a = p.parse_args()

    bench = a.workdir / "bench"
    for f in BENCH_FILES:
        fetch(f"https://huggingface.co/datasets/{BENCH_REPO}/resolve/main/{f}", bench / f)
    binary = a.workdir / f"meilisearch-{a.meili_version}"
    fetch(MEILI_URL.format(v=a.meili_version), binary)
    binary.chmod(0o755)

    url = f"http://127.0.0.1:{a.port}"
    server = subprocess.Popen([str(binary), "--db-path", str(a.workdir / "meili.db"),
                               "--http-addr", f"127.0.0.1:{a.port}", "--no-analytics"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(3)
        ex = bench / "examples" / "meilisearch"
        run_file = a.workdir / "meili_official_keyword_run.jsonl"
        report = a.workdir / "meili_official_keyword_report.json"
        steps = [
            [sys.executable, "-I", str(ex / "sync_meilisearch_documents.py"), "--url", url, "--index", INDEX,
             "--corpus", str(bench / "data" / "corpus.jsonl"), "--chunk-size", "10000"],
            [sys.executable, "-I", str(ex / "generate_results.py"), "--url", url, "--index", INDEX,
             "--queries", str(bench / "data" / "queries.jsonl"), "--mode", "keyword", "--output", str(run_file)],
            [sys.executable, "-I", str(bench / "evaluate.py"), "--run", str(run_file),
             "--data-dir", str(bench / "data"), "--output", str(report)],
        ]
        for cmd in steps:
            subprocess.run(cmd, check=True)
        overall = json.loads(report.read_text())["overall"]
        print({k: overall[k] for k in ["nDCG@10", "Recall@10", "MRR@10", "Recall@50"]})
    finally:
        server.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
