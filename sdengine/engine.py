"""The decision engine: prompt -> one forward pass -> calibrated distribution.

Design notes worth keeping in mind when reading this file:

* **No parsing.** The answer is a probability vector over a list the caller
  already had. There is no JSON to decode and no retry loop, because there is
  no way for the model to produce something off-schema.
* **Confidence is a margin, not a maximum.** ``p_top`` alone is misleading when
  two options split the mass; ``p_top - p_second`` is what tells you whether the
  decision was actually made.
* **An escape hatch is mandatory.** A restricted softmax always sums to one, so
  a state that matches none of the options still yields a confident-looking
  answer. Every question should carry an ``other``/``escalate`` option, and
  :meth:`DecisionEngine.decide` warns when one is missing.
"""

from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Sequence

from .client import ScoringClient
from .labels import LabelPlan, plan_labels
from .schema import DecisionRequest, Question, Scale

ESCAPE_HATCHES = {"other", "escalate", "unknown", "none", "unclear", "abstain"}


@dataclass(frozen=True)
class Answer:
    """One question's result."""

    name: str
    choice: str
    probabilities: Dict[str, float]
    confidence: float  # margin between the top two options
    expected_value: float | None = None  # ordered scales only

    @property
    def top_probability(self) -> float:
        return self.probabilities[self.choice]

    def accept(self, threshold: float) -> bool:
        """Whether this answer clears a confidence gate.

        Thresholds belong in your data, not in this library: run the decision in
        shadow mode, plot accuracy against ``confidence``, and read the cut-off
        off that curve.
        """
        return self.confidence >= threshold


@dataclass
class Decision:
    """Everything returned for one request."""

    answers: Dict[str, Answer] = field(default_factory=dict)

    def __getitem__(self, name: str) -> Answer:
        return self.answers[name]


class DecisionEngine:
    def __init__(self, client: ScoringClient, warn_without_escape_hatch: bool = True) -> None:
        self.client = client
        self.warn_without_escape_hatch = warn_without_escape_hatch
        self._plans: Dict[str, LabelPlan] = {}

    # ------------------------------------------------------------- internals
    def _plan_for(self, question: Question) -> LabelPlan:
        """Label ids depend only on the option count, so cache per count."""
        key = f"{len(question.options)}"
        if key not in self._plans:
            self._plans[key] = plan_labels(self.client, question)
        cached = self._plans[key]
        return LabelPlan(
            letters=cached.letters,
            token_ids=cached.token_ids,
            letter_to_option=question.letter_to_option,
            variant=cached.variant,
        )

    def _check_escape_hatch(self, question: Question) -> None:
        if not self.warn_without_escape_hatch:
            return
        if not any(option.lower() in ESCAPE_HATCHES for option in question.options):
            warnings.warn(
                f"question {question.name!r} has no 'other'/'escalate' option. "
                "A restricted softmax must place all mass on the options given, "
                "so out-of-scope inputs will be answered confidently and wrongly.",
                stacklevel=3,
            )

    def _answer_one(self, state: str, question: Question) -> Answer:
        self._check_escape_hatch(question)
        plan = self._plan_for(question)
        scores = self.client.score(question.render(state), plan.token_ids)
        probabilities = plan.distribution(scores)

        ranked = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
        choice, top = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0

        expected = (
            question.expected_value(probabilities) if isinstance(question, Scale) else None
        )
        return Answer(
            name=question.name,
            choice=choice,
            probabilities=probabilities,
            confidence=top - second,
            expected_value=expected,
        )

    # ------------------------------------------------------------------- api
    def decide(self, request: DecisionRequest, max_workers: int = 8) -> Decision:
        """Answer every question about ``request.state``.

        Questions are independent, so they go out concurrently. Anything that
        depends on another answer belongs in a second ``decide`` call.
        """
        questions: Sequence[Question] = request.questions
        if len(questions) == 1:
            answers = [self._answer_one(request.state, questions[0])]
        else:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(questions))) as pool:
                answers = list(
                    pool.map(lambda q: self._answer_one(request.state, q), questions)
                )
        return Decision(answers={answer.name: answer for answer in answers})

    def ask(self, state: str, question: Question) -> Answer:
        """Convenience wrapper for the single-question case."""
        return self._answer_one(state, question)


def calibration_table(
    pairs: Sequence[tuple[Answer, str]], bins: int = 5
) -> List[Dict[str, float]]:
    """Bucket (answer, ground truth) pairs by confidence and report accuracy.

    This is the only honest way to pick a threshold: a model whose confidence
    tracks its accuracy will show a rising accuracy column. One that does not is
    telling you the decision is not yet safe to automate.
    """
    buckets: List[List[bool]] = [[] for _ in range(bins)]
    for answer, truth in pairs:
        index = min(int(answer.confidence * bins), bins - 1)
        buckets[index].append(answer.choice == truth)

    table = []
    for index, hits in enumerate(buckets):
        table.append(
            {
                "confidence_low": index / bins,
                "confidence_high": (index + 1) / bins,
                "count": float(len(hits)),
                "accuracy": (sum(hits) / len(hits)) if hits else float("nan"),
            }
        )
    return table


def as_dict(decision: Decision) -> Dict[str, Mapping[str, object]]:
    """JSON-friendly view, handy for logging a decision for later replay."""
    return {
        name: {
            "choice": answer.choice,
            "probabilities": answer.probabilities,
            "confidence": answer.confidence,
            "expected_value": answer.expected_value,
        }
        for name, answer in decision.answers.items()
    }
