"""Tests run without an inference server: the client is stubbed.

What is being verified is the part that is actually ours -- prompt shape, label
resolution, restricted-softmax bookkeeping, confidence as a margin, and the
parser in the comparison lane.
"""

from __future__ import annotations

import math
import warnings

import pytest

from sdengine import Choice, DecisionEngine, DecisionRequest, Scale
from sdengine.engine import as_dict, calibration_table
from sdengine.labels import LabelTokenizationError, plan_labels
from sdengine.schema import Boolean, SchemaError

VOCAB = {chr(code): 32 + i for i, code in enumerate(range(ord("A"), ord("Z") + 1))}


class StubClient:
    """Stands in for an SGLang server. Scores are supplied by the test."""

    def __init__(self, scores=None, multi_token=(), model="stub"):
        self.scores = scores or [0.68, 0.31, 0.01]
        self.multi_token = set(multi_token)
        self.model = model
        self.queries = []

    def tokenize(self, text):
        if text in self.multi_token:
            return [1, 2]
        bare = text.strip()
        if bare in VOCAB:
            return [VOCAB[bare]]
        return [1, 2, 3]

    def score(self, query, label_token_ids):
        self.queries.append(query)
        return list(self.scores)[: len(label_token_ids)]

    def generate(self, prompt, max_tokens=32):  # pragma: no cover - unused here
        return "A"


ROUTE = Choice(
    name="team",
    prompt="Route the ticket.",
    options=("billing", "technical support", "other"),
    descriptions={"billing": "payment problems"},
)


def test_prompt_ends_at_the_scored_position():
    rendered = ROUTE.render("charged twice")
    assert rendered.endswith("Label:")
    assert "A = payment problems" in rendered
    assert "B = technical support" in rendered


def test_labels_resolve_to_single_tokens():
    plan = plan_labels(StubClient(), ROUTE)
    assert plan.token_ids == [VOCAB["A"], VOCAB["B"], VOCAB["C"]]
    assert plan.variant == "bare"


def test_space_prefixed_fallback():
    client = StubClient(multi_token={"A", "B", "C"})
    client.tokenize = lambda text: [7] if text.startswith(" ") else [1, 2]
    plan = plan_labels(client, ROUTE)
    assert plan.variant == "space-prefixed"


def test_multi_token_labels_are_rejected():
    client = StubClient()
    client.tokenize = lambda text: [1, 2]
    with pytest.raises(LabelTokenizationError):
        plan_labels(client, ROUTE)


def test_distribution_is_named_and_ordered():
    answer = DecisionEngine(StubClient([0.68, 0.31, 0.01])).ask("charged twice", ROUTE)
    assert answer.choice == "billing"
    assert answer.probabilities == {
        "billing": 0.68,
        "technical support": 0.31,
        "other": 0.01,
    }
    assert math.isclose(sum(answer.probabilities.values()), 1.0, abs_tol=1e-6)


def test_confidence_is_the_margin_not_the_maximum():
    """0.52 looks decisive until you see 0.46 sitting behind it."""
    split = DecisionEngine(StubClient([0.52, 0.46, 0.02])).ask("ambiguous", ROUTE)
    clear = DecisionEngine(StubClient([0.91, 0.06, 0.03])).ask("obvious", ROUTE)
    assert split.top_probability > 0.5
    assert split.confidence < 0.1
    assert clear.confidence > 0.8
    assert not split.accept(0.3) and clear.accept(0.3)


def test_missing_escape_hatch_warns():
    no_hatch = Choice(name="t", prompt="p", options=("a", "b"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        DecisionEngine(StubClient([0.9, 0.1])).ask("state", no_hatch)
    assert any("escalate" in str(w.message) for w in caught)


def test_scale_expected_value():
    risk = Scale(
        name="risk",
        prompt="How risky is this tool call?",
        options=("read-only", "reversible", "destructive"),
    )
    engine = DecisionEngine(StubClient([0.1, 0.2, 0.7]), warn_without_escape_hatch=False)
    answer = engine.ask("DROP TABLE users", risk)
    assert answer.choice == "destructive"
    assert math.isclose(answer.expected_value, 0.8, abs_tol=1e-6)


def test_boolean_primitive():
    question = Boolean("resolved", "Did the agent finish the task?")
    engine = DecisionEngine(StubClient([0.77, 0.23]), warn_without_escape_hatch=False)
    answer = engine.ask("trace ...", question)
    assert answer.probabilities["yes"] == 0.77


def test_request_answers_every_question():
    request = DecisionRequest(state="charged twice", questions=[ROUTE, Boolean("urgent", "Urgent?")])
    decision = DecisionEngine(StubClient([0.7, 0.2, 0.1]), warn_without_escape_hatch=False).decide(request)
    assert set(decision.answers) == {"team", "urgent"}
    assert set(as_dict(decision)["team"]) == {
        "choice",
        "probabilities",
        "confidence",
        "expected_value",
    }


def test_duplicate_question_names_rejected():
    with pytest.raises(SchemaError):
        DecisionRequest(state="s", questions=[ROUTE, ROUTE])


def test_too_few_options_rejected():
    with pytest.raises(SchemaError):
        Choice(name="t", prompt="p", options=("only",))


def test_calibration_table_bins_by_confidence():
    engine = DecisionEngine(StubClient([0.95, 0.03, 0.02]), warn_without_escape_hatch=False)
    confident = engine.ask("s", ROUTE)
    engine = DecisionEngine(StubClient([0.40, 0.39, 0.21]), warn_without_escape_hatch=False)
    unsure = engine.ask("s", ROUTE)
    table = calibration_table([(confident, "billing"), (unsure, "technical support")], bins=5)
    assert table[-1]["accuracy"] == 1.0
    assert table[0]["accuracy"] == 0.0
