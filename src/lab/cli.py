"""Command line for the lab (PES rule R8). Wrapped by `run_experiment.py` at the repo root.

    python run_experiment.py run configs/baseline_qwen3_level0.yaml
    python run_experiment.py run configs/baseline_qwen3_level0.yaml --set preprocess=level1 --name level1
    python run_experiment.py compare base level1
    python run_experiment.py results
    python run_experiment.py splits
"""

from __future__ import annotations

import argparse
import sys

import yaml

from src.data.splits import split_sizes
from src.lab.config import load_config


def _parse_overrides(pairs: list[str]) -> dict:
    out = {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"--set expects field=value, got {pair!r}")
        key, value = pair.split("=", 1)
        out[key] = yaml.safe_load(value)  # "20" -> 20, "null" -> None, "[10,20]" -> list
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="run_experiment", description=__doc__.split("\n")[0])
    parser.add_argument("--out-dir", help="experiments directory (default: ./experiments)")
    parser.add_argument("--bench-dir", help="local benchmark folder (default: download)")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run one experiment from a config file")
    run.add_argument("config")
    run.add_argument("--name", help="run name (default: the name in the config)")
    run.add_argument("--set", dest="overrides", nargs="*", default=[], metavar="FIELD=VALUE")
    run.add_argument("--final", action="store_true", help="required for the test split")

    cmp_ = sub.add_parser("compare", help="compare two recorded runs")
    cmp_.add_argument("base")
    cmp_.add_argument("other", nargs="?")

    sub.add_parser("results", help="list all recorded runs")

    spl = sub.add_parser("splits", help="show query split sizes for a config")
    spl.add_argument("config", nargs="?", default=None)

    args = parser.parse_args(argv)

    from src.lab.lab import Lab

    if args.command == "splits":
        cfg = load_config(args.config) if args.config else None
        if cfg is None:
            from src.lab.config import ExperimentConfig
            cfg = ExperimentConfig(name="splits")
        lab = Lab(cfg, out_dir=args.out_dir, bench_dir=args.bench_dir)
        print(split_sizes(lab.split_labels(cfg)))
        return 0

    base = load_config(args.config) if args.command == "run" else None
    if base is None:
        from src.lab.config import ExperimentConfig
        base = ExperimentConfig(name="compare")
    lab = Lab(base, out_dir=args.out_dir, bench_dir=args.bench_dir)

    if args.command == "run":
        name = args.name or base.name
        lab.run(name, final=args.final, **_parse_overrides(args.overrides))
    elif args.command == "compare":
        shown = lab.compare(args.base, args.other)
        print((shown.data if hasattr(shown, "data") else shown).to_string(index=False))
    elif args.command == "results":
        print(lab.results().to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
