"""Question primitives.

Every question declares the shape of its answer *before* the model runs. That is
what makes a single forward pass sufficient: the set of admissible answers is
known, so the model never has to invent tokens, only to rank a fixed list.

Three primitives cover the useful cases:

* ``Choice``  -- pick exactly one option from a list.
* ``Scale``   -- place the input on an ordered scale (an ordered ``Choice``).
* ``Boolean`` -- probability that a yes/no statement holds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Sequence

# Letters are used as the on-the-wire labels because a single capital letter is
# reliably one token in every common vocabulary. The *meaning* lives in the
# per-option description inside the prompt; the letter is only a probe used to
# read one logit.
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class SchemaError(ValueError):
    """Raised when a question cannot be expressed as a restricted softmax."""


@dataclass(frozen=True)
class Question:
    """Base class. ``options`` is the ordered list of admissible answers."""

    name: str
    prompt: str
    options: Sequence[str]
    descriptions: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise SchemaError("question needs a name")
        if len(self.options) < 2:
            raise SchemaError(f"{self.name}: need at least two options")
        if len(set(self.options)) != len(self.options):
            raise SchemaError(f"{self.name}: duplicate options")
        if len(self.options) > len(LETTERS):
            raise SchemaError(
                f"{self.name}: {len(self.options)} options exceeds the "
                f"{len(LETTERS)} single-letter labels available"
            )

    @property
    def letters(self) -> List[str]:
        return list(LETTERS[: len(self.options)])

    @property
    def letter_to_option(self) -> Dict[str, str]:
        return dict(zip(self.letters, self.options))

    def render_options(self) -> str:
        lines = []
        for letter, option in zip(self.letters, self.options):
            described = self.descriptions.get(option)
            lines.append(f"{letter} = {described}" if described else f"{letter} = {option}")
        return "\n".join(lines)

    def render(self, state: str) -> str:
        """Build the prompt. It ends at ``Label:`` so the next position is the
        one whose logits we read."""
        return (
            f"{self.prompt}\n\n"
            f"Input:\n{state.strip()}\n\n"
            f"Allowed labels:\n{self.render_options()}\n\n"
            f"Return only the label.\n\nLabel:"
        )


@dataclass(frozen=True)
class Choice(Question):
    """Pick one option. Order carries no meaning."""

    ordered: bool = False


@dataclass(frozen=True)
class Scale(Question):
    """Ordered options, e.g. ``["low", "medium", "high"]``.

    Ordering lets callers compute an expected value across the distribution
    rather than only reading the arg-max.
    """

    ordered: bool = True

    def expected_value(self, probabilities: Mapping[str, float]) -> float:
        """Probability-weighted position on the scale, normalised to [0, 1]."""
        n = len(self.options) - 1
        return sum(
            probabilities.get(option, 0.0) * (i / n)
            for i, option in enumerate(self.options)
        )


def Boolean(name: str, prompt: str) -> Choice:  # noqa: N802 - reads as a type
    """A yes/no question. ``probabilities['yes']`` is the probability it holds."""
    return Choice(
        name=name,
        prompt=prompt,
        options=("yes", "no"),
        descriptions={
            "yes": "the statement is true of the input",
            "no": "the statement is not true of the input",
        },
    )


@dataclass(frozen=True)
class DecisionRequest:
    """State plus the questions to answer about it.

    Questions are independent and are evaluated concurrently. A decision that
    depends on another decision's answer must be issued as a second request.
    """

    state: str
    questions: Sequence[Question]

    def __post_init__(self) -> None:
        names = [q.name for q in self.questions]
        if len(set(names)) != len(names):
            raise SchemaError("question names must be unique within a request")
