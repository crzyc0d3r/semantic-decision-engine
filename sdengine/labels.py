"""Turn a question's options into token ids that can be scored.

The restricted softmax reads exactly one logit per label, so every label must
be exactly one token. A whole word like ``"technical support"`` spans several
tokens and cannot be probed this way, which is why options are addressed by
single capital letters and the real wording lives in the prompt.

Leading whitespace matters: for most tokenizers ``"A"`` and ``" A"`` are
different tokens, and which one the model actually emits depends on how the
prompt ends. ``plan_labels`` tries the bare form first, falls back to the
space-prefixed form, and refuses anything that will not tokenize to one token.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

from .client import ScoringClient
from .schema import Question


class LabelTokenizationError(RuntimeError):
    """A label does not reduce to a single token on this model."""


@dataclass(frozen=True)
class LabelPlan:
    """Resolved mapping from option name to the token id that stands for it."""

    letters: List[str]
    token_ids: List[int]
    letter_to_option: Dict[str, str]
    variant: str  # "bare" or "space-prefixed"

    @property
    def options(self) -> List[str]:
        return [self.letter_to_option[letter] for letter in self.letters]

    def distribution(self, scores: Sequence[float]) -> Dict[str, float]:
        """Attach option names to the scores, in label order."""
        return dict(zip(self.options, (float(s) for s in scores)))


def _single_token(client: ScoringClient, text: str) -> int | None:
    ids = client.tokenize(text)
    return ids[0] if len(ids) == 1 else None


def plan_labels(client: ScoringClient, question: Question) -> LabelPlan:
    """Resolve and validate the token id for each of ``question``'s letters."""
    letters = question.letters

    for variant, render in (("bare", lambda c: c), ("space-prefixed", lambda c: f" {c}")):
        ids = [_single_token(client, render(letter)) for letter in letters]
        if all(i is not None for i in ids):
            return LabelPlan(
                letters=letters,
                token_ids=[int(i) for i in ids],  # type: ignore[arg-type]
                letter_to_option=question.letter_to_option,
                variant=variant,
            )

    bad = [
        letter
        for letter in letters
        if _single_token(client, letter) is None
        and _single_token(client, f" {letter}") is None
    ]
    raise LabelTokenizationError(
        f"question {question.name!r}: labels {bad} do not tokenize to a single "
        "token on this model. Use fewer options, or a model whose vocabulary "
        "contains the bare capital letters."
    )
