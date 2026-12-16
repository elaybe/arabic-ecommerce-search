"""Tests for the run display: fixed-width tables printed row by row.

Nothing here decides anything, but a run that prints a broken table for three hours is unreadable
afterwards, and the dev curve is the only window into a long training run.

Run: pytest tests/test_display.py
"""

import io

from src.lab.display import Table, format_value, progress_bars, summary


def test_format_value_reads_metrics_and_counts_differently():
    assert format_value(0.58413) == "0.5841"      # a metric keeps four places
    assert format_value(1686) == "1,686"          # a count gets separators
    assert format_value(2651.0) == "2,651"        # a large float is a count, not a metric
    assert format_value(True) == "yes"
    assert format_value(None) == "-"
    assert format_value("model") == "model"


def test_table_prints_a_header_once_then_one_line_per_row():
    out = io.StringIO()
    table = Table({"step": 6, "nDCG@10": 8}, title="dev curve", stream=out)

    table.row({"step": 250, "nDCG@10": 0.5841})
    table.row({"step": 500, "nDCG@10": 0.6166})
    table.close()

    lines = out.getvalue().splitlines()
    assert lines[1] == "dev curve"
    assert lines[2].split() == ["step", "nDCG@10"]
    assert lines[3] == "-" * table.width
    assert lines[4].split() == ["250", "0.5841"]
    assert lines[5].split() == ["500", "0.6166"]
    assert lines[6] == "-" * table.width


def test_every_row_has_the_same_width():
    out = io.StringIO()
    table = Table({"metric": 10, "before": 8, "after": 8}, stream=out)
    table.row({"metric": "nDCG@10", "before": 0.4697, "after": 0.5092})
    table.row({"metric": "Recall@50", "before": 0.6239, "after": 0.6630})
    table.close()

    body = [line for line in out.getvalue().splitlines() if line and not set(line) == {"-"}]
    assert len({len(line) for line in body}) == 1, "a ragged table is unreadable in a notebook"


def test_a_missing_value_leaves_the_column_blank():
    out = io.StringIO()
    table = Table({"step": 6, "note": 10}, stream=out)
    table.row({"step": 1})
    assert out.getvalue().splitlines()[-1].strip() == "1"


def test_close_without_rows_prints_nothing():
    out = io.StringIO()
    Table({"step": 6}, title="unused", stream=out).close()
    assert out.getvalue() == ""


def test_summary_prints_every_pair(capsys):
    summary("run finished", {"steps": 1686, "minutes": 44.2, "weights merged": True})
    text = capsys.readouterr().out
    assert "run finished" in text
    assert "1,686" in text and "44.2" in text and "44.2000" not in text and "yes" in text


def test_progress_bars_toggle_the_environment():
    progress_bars(False)
    import os

    assert os.environ["TQDM_DISABLE"] == "1"
    progress_bars(True)
    assert os.environ["TQDM_DISABLE"] == ""


def test_summary_keeps_a_gap_after_the_longest_label(capsys):
    summary("x", {"share of Train queries": "100.0%", "seed": 42})
    lines = [l for l in capsys.readouterr().out.splitlines() if "100.0%" in l]
    assert lines[0].startswith("share of Train queries  "), "the value must not touch the label"


def test_summary_prints_a_metric_and_a_duration_differently(capsys):
    summary("x", {"nDCG@10": 0.5841, "minutes": 178.4, "peak GPU (GiB)": 13.8})
    text = capsys.readouterr().out
    assert "0.5841" in text and "178.4" in text and "13.8" in text
    assert "178.4000" not in text and "13.8000" not in text
