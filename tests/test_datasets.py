from __future__ import annotations

from collections import Counter

from datasets import CASES, load


def test_every_dataset_has_100_balanced_cases():
    for name in CASES:
        rows = load(name)
        assert len(rows) == 100
        counts = Counter(row["label"] for row in rows)
        assert len(counts) == 3
        assert max(counts.values()) - min(counts.values()) <= 1


def test_rows_have_state_and_label():
    for row in load("expense_review"):
        assert row["state"].strip()
        assert row["label"] in {"approve", "query", "reject"}
