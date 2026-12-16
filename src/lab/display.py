"""Readable progress for long runs: one table instead of a wall of nested progress bars.

A training run prints three kinds of thing: what it is about to do, how it is going, and what came
out. Nested tqdm bars from the trainer and from every `encode` call bury all three, and a notebook
that has scrolled for three hours is unreadable afterwards. These helpers print fixed-width tables
that stay legible in the saved notebook.

Nothing here decides anything; it only formats. `progress_bars(False)` silences the library bars.
"""

from __future__ import annotations

import os
import sys

PAD = 2


def progress_bars(show: bool) -> None:
    """Turns the libraries' own progress bars on or off (tqdm, transformers, datasets).

    The lab prints its own progress, so the bars are off by default during a lab run. They are
    worth turning back on while debugging a single slow step.
    """
    os.environ["TQDM_DISABLE"] = "" if show else "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "0" if show else "1"
    try:
        from transformers.utils import logging as hf_logging

        hf_logging.enable_progress_bar() if show else hf_logging.disable_progress_bar()
    except Exception:
        pass
    try:
        import datasets

        datasets.enable_progress_bars() if show else datasets.disable_progress_bars()
    except Exception:
        pass


def _cell(value, width: int, align: str) -> str:
    text = value if isinstance(value, str) else format_value(value)
    return text.rjust(width) if align == "r" else text.ljust(width)


def format_value(value) -> str:
    """Numbers the way this lab reads them: metrics to four places, counts with separators."""
    if isinstance(value, bool) or value is None:
        return {True: "yes", False: "no", None: "-"}[value]
    if isinstance(value, float):
        return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.4f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


class Table:
    """A fixed-width table printed row by row, so a long run shows progress as it goes.

    The header is printed on the first row, each row as it arrives, and `close()` draws the rule
    underneath. Column widths come from the headers and are not adjusted later, so earlier rows
    never need reprinting.

        t = Table({"step": 6, "nDCG@10": 8, "note": 20})
        t.row({"step": 250, "nDCG@10": 0.5841, "note": "small exam"})
        t.close()
    """

    def __init__(self, columns: dict[str, int], title: str = "", align: str | None = None,
                 stream=None):
        self.columns = columns
        self.align = align or ("l" + "r" * (len(columns) - 1))
        self.title = title
        self.stream = stream or sys.stdout
        self._started = False

    @property
    def width(self) -> int:
        return sum(self.columns.values()) + PAD * (len(self.columns) - 1)

    def _write(self, line: str) -> None:
        self.stream.write(line + "\n")
        self.stream.flush()

    def header(self) -> None:
        if self._started:
            return
        self._started = True
        if self.title:
            self._write("")
            self._write(self.title)
        gap = " " * PAD
        self._write(gap.join(_cell(name, w, a)
                             for (name, w), a in zip(self.columns.items(), self.align)))
        self._write("-" * self.width)

    def row(self, values: dict) -> None:
        self.header()
        gap = " " * PAD
        self._write(gap.join(_cell(values.get(name, ""), w, a)
                             for (name, w), a in zip(self.columns.items(), self.align)))

    def close(self) -> None:
        if self._started:
            self._write("-" * self.width)


def _compact(value) -> str:
    """Like `format_value`, but without a metric's fixed four places: 178.4, not 178.4000.

    A summary block mixes metrics with minutes, gigabytes and counts, and nothing has to line up
    with the row below, so each number is printed at its own natural precision.
    """
    if isinstance(value, float) and not isinstance(value, bool):
        return f"{value:,.4f}".rstrip("0").rstrip(".") if abs(value) < 1 else f"{value:,g}"
    return format_value(value)


def summary(title: str, pairs: dict, label_width: int | None = None) -> None:
    """A short label/value block for the start or the end of a run."""
    width = label_width or max(len(label) for label in pairs) + PAD
    print(f"\n{title}")
    print("-" * (width + 26))
    for label, value in pairs.items():
        print(f"{label.ljust(width)}{_compact(value)}")
