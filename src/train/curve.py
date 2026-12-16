"""Dev curve: a small Dev exam run every N training steps, for DISPLAY ONLY.

It answers "is training still improving the search, or has it stopped?" while the run is going.
It is built from a subset of Dev, so nothing may be chosen with it: no best step, no early stop
(that would turn Dev into a selection set). The final, full-exam numbers are the ones that count.

`DevCurve.measure` is plain Python and tested without a GPU; `as_callback` wraps it in a
transformers callback (imported lazily).
"""

from __future__ import annotations

from src.lab.display import Table
from src.lab.internal_eval import evaluate_exam

NOTE = "subset of Dev, display only: never used to choose a step or stop training"


class DevCurve:
    def __init__(self, exam, encoder_factory, every: int):
        if every < 1:
            raise ValueError("every must be >= 1")
        self.exam = exam
        self.every = every
        self._encoder_factory = encoder_factory
        self.points: list[dict] = []
        self._table = Table({"step": 7, "nDCG@10": 9, "Recall@10": 10, "MRR@10": 8, "seen@10": 8},
                            title="dev curve (subset of Dev, display only - never selects a step)")

    def measure(self, step: int, model) -> dict:
        """Scores `model` on the small exam and keeps the point; training mode is restored."""
        was_training = getattr(model, "training", None)
        try:
            result = evaluate_exam(self._encoder_factory(model), self.exam)
        finally:
            if was_training and hasattr(model, "train"):
                model.train(True)
        means = result.means()["realistic"]
        point = {"step": int(step), "nDCG@10": float(means["nDCG@10"]),
                 "Recall@10": float(means["Recall@10"]), "MRR@10": float(means["MRR@10"]),
                 "seen@10": float(result.seen_share_at_10.mean())}
        self.points.append(point)
        self._table.row(point)
        return point

    def summary(self) -> dict:
        self._table.close()
        return {"note": NOTE, "exam_fingerprint": self.exam.fingerprint,
                "n_queries": self.exam.n_queries, "every": self.every, "points": self.points}

    def as_callback(self):
        """A transformers TrainerCallback that calls `measure` at step 0 and every `every` steps."""
        from transformers import TrainerCallback

        curve = self

        class _DevCurveCallback(TrainerCallback):
            def on_train_begin(self, args, state, control, model=None, **kwargs):
                if model is not None:
                    curve.measure(0, model)

            def on_step_end(self, args, state, control, model=None, **kwargs):
                if model is not None and state.global_step % curve.every == 0:
                    curve.measure(state.global_step, model)

        return _DevCurveCallback()
