"""Main entry point: runs the full cleaning pipeline.

Usage:
    python run_pipeline.py
"""

from src.cleaning.pipeline import run_cleaning_pipeline

if __name__ == "__main__":
    run_cleaning_pipeline()
