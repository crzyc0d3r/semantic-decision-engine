#!/usr/bin/env python3
"""Minimal walkthrough: route one support ticket in a single forward pass.

    python decide.py --model Qwen/Qwen2.5-0.5B-Instruct

Requires an SGLang server on http://127.0.0.1:30000 (see the README).
"""

from __future__ import annotations

import argparse
import json

from sdengine import Choice, DecisionEngine, ScoringClient, ScoringClientError

TICKET = "I was charged twice for the same subscription."

ROUTE = Choice(
    name="team",
    prompt="Route the support ticket into exactly one category.",
    options=("billing", "technical support", "account access", "other"),
    # The descriptions do the semantic work. The letters in the prompt are only
    # handles used to read one logit each.
    descriptions={
        "billing": "billing questions and payment problems",
        "technical support": "product errors and technical failures",
        "account access": "login, password, and account access problems",
        "other": "anything that does not clearly fit the categories above",
    },
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument("--ticket", default=TICKET)
    parser.add_argument("--show-prompt", action="store_true")
    args = parser.parse_args()

    client = ScoringClient(base_url=args.base_url, model=args.model)
    engine = DecisionEngine(client)

    if args.show_prompt:
        print(ROUTE.render(args.ticket))
        print("-" * 60)

    try:
        answer = engine.ask(args.ticket, ROUTE)
    except ScoringClientError as exc:
        print(f"error: {exc}")
        return 1

    print(json.dumps(
        {
            "choice": answer.choice,
            "probabilities": {k: round(v, 4) for k, v in answer.probabilities.items()},
            "confidence": round(answer.confidence, 4),
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
