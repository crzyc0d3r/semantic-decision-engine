"""One question per dataset, shared by both lanes so the task is identical."""

from __future__ import annotations

from sdengine import Choice

SUPPORT = Choice(
    name="team",
    prompt="Route the support ticket into exactly one category.",
    options=("billing", "technical support", "account access"),
    descriptions={
        "billing": "billing questions and payment problems",
        "technical support": "product errors and technical failures",
        "account access": "login, password, and account access problems",
    },
)

SCREENING = Choice(
    name="decision",
    prompt="Decide how to progress this candidate application.",
    options=("advance", "hold", "reject"),
    descriptions={
        "advance": "clearly meets the bar for a senior backend role",
        "hold": "plausible but not clearly qualified, needs a human look",
        "reject": "not a fit for an engineering role at all",
    },
)

EXPENSE = Choice(
    name="decision",
    prompt="Review this expense claim against company policy.",
    options=("approve", "query", "reject"),
    descriptions={
        "approve": "within policy, documented, clearly reimbursable",
        "query": "possibly valid but missing documentation or over a cap",
        "reject": "outside policy or not a business expense",
    },
)

BY_DATASET = {
    "support_routing": SUPPORT,
    "candidate_screening": SCREENING,
    "expense_review": EXPENSE,
}
