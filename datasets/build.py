"""Generate three 100-case labelled datasets.

They are synthetic on purpose: the point of the benchmark is to compare two
inference paths on identical inputs, not to claim a task accuracy number. Swap
in your own traffic before trusting any threshold you derive here.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).parent
CASES = ("support_routing", "candidate_screening", "expense_review")

_SUPPORT = {
    "billing": [
        "I was charged twice for the same subscription.",
        "My invoice shows a plan I never upgraded to.",
        "Please explain the proration on last month's bill.",
        "The refund from three weeks ago has not landed.",
        "Card was declined but the order still went through.",
    ],
    "technical support": [
        "The export button throws a 500 error on large reports.",
        "Webhooks stopped firing after the last release.",
        "The mobile app crashes when I open the settings tab.",
        "Search returns no results even for exact titles.",
        "CSV upload silently drops the final row.",
    ],
    "account access": [
        "The password reset email never arrives.",
        "My SSO login loops back to the sign-in page.",
        "I am locked out after too many 2FA attempts.",
        "A former colleague still has admin on our workspace.",
        "I cannot change the email address on my account.",
    ],
}

_SCREENING = {
    "advance": [
        "Eight years building distributed systems in Go, led a team of six.",
        "Maintains a widely used open-source scheduler; five years backend.",
        "Ran the payments platform at a fintech for four years.",
    ],
    "hold": [
        "Two years of backend work, mostly CRUD, keen to learn.",
        "Strong frontend background, one backend side project.",
        "Career changer, bootcamp plus a year of internal tooling.",
    ],
    "reject": [
        "Applying for a graphic design role, no engineering history.",
        "Resume lists only unrelated retail management experience.",
        "No technical experience described anywhere in the application.",
    ],
}

_EXPENSE = {
    "approve": [
        "Train ticket, 48 EUR, client visit, receipt attached.",
        "Team lunch for four, 96 EUR, receipt attached, within policy.",
        "Conference ticket, 320 EUR, pre-approved by the manager.",
    ],
    "query": [
        "Taxi, 140 EUR, no receipt attached, late-night airport run.",
        "Software licence, 600 EUR, purpose field left blank.",
        "Hotel, 410 EUR per night, above the city cap, no note.",
    ],
    "reject": [
        "Personal gym membership, 90 EUR, claimed as wellbeing.",
        "Duplicate of an expense already reimbursed last month.",
        "Alcohol-only bar tab, 210 EUR, no attendees listed.",
    ],
}

_SOURCES: Dict[str, Dict[str, List[str]]] = {
    "support_routing": _SUPPORT,
    "candidate_screening": _SCREENING,
    "expense_review": _EXPENSE,
}


def build(name: str, n: int = 100, seed: int = 7) -> List[Dict[str, str]]:
    """Sample ``n`` (state, label) pairs, balanced across labels."""
    source = _SOURCES[name]
    rng = random.Random(seed)
    labels = sorted(source)
    rows = []
    for i in range(n):
        label = labels[i % len(labels)]
        rows.append({"state": rng.choice(source[label]), "label": label})
    rng.shuffle(rows)
    return rows


def build_all(n: int = 100, seed: int = 7) -> Dict[str, Path]:
    """Write every dataset to ``datasets/<name>.json`` and return the paths."""
    written = {}
    for name in CASES:
        path = HERE / f"{name}.json"
        path.write_text(json.dumps(build(name, n=n, seed=seed), indent=2), "utf-8")
        written[name] = path
    return written


def load(name: str) -> List[Dict[str, str]]:
    """Read a dataset, generating it first if it is not on disk."""
    path = HERE / f"{name}.json"
    if not path.exists():
        build_all()
    return json.loads(path.read_text("utf-8"))


if __name__ == "__main__":
    for name, path in build_all().items():
        print(f"{name}: {path}")
