"""Entry point for the preprocessing ablation (see src/models/ablation_cli.py).

Usage:
    python run_ablation.py --catalog <catalog.csv> --queries <dev_queries.csv>
"""

from src.models.ablation_cli import main

if __name__ == "__main__":
    raise SystemExit(main())
