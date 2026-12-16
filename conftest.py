"""Pytest root marker.

Having a conftest.py at the repository root makes pytest add this directory to
sys.path, so `from src... import ...` works with a plain `pytest tests/` run.
"""
