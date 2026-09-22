"""The generation lane needs a parser. These cases are why that is a cost."""

from __future__ import annotations

from benchmark.questions import SUPPORT
from benchmark.run import _parse, _percentile, _summarise


def test_bare_letter():
    assert _parse("A", SUPPORT) == "billing"


def test_letter_with_punctuation_and_prose():
    assert _parse("B. This looks like a product fault.", SUPPORT) == "technical support"


def test_spelled_out_option():
    assert _parse("The right team is account access.", SUPPORT) == "account access"


def test_ambiguous_text_is_unparsable():
    assert _parse("Could be billing or technical support.", SUPPORT) is None


def test_empty_output_is_unparsable():
    assert _parse("   ", SUPPORT) is None


def test_summary_shape():
    summary = _summarise("scoring", [0.01, 0.02, 0.03], [True, True, False])
    assert summary["cases"] == 3
    assert abs(summary["accuracy"] - 2 / 3) < 1e-9
    assert summary["p50_ms"] > 0


def test_percentile_edges():
    assert _percentile([1.0], 0.95) == 1.0
    assert _percentile([], 0.5) != _percentile([], 0.5)  # nan
