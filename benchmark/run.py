#!/usr/bin/env python3
"""Run both lanes over the same cases against one server and compare.

    python -m benchmark.run --dataset support_routing --model Qwen/Qwen3-4B-Instruct-2507

Two worker threads are held at a barrier and released together, so both lanes
contend for the same server under the same conditions. Running them one after
the other would flatter whichever went second, once the weights are warm.

What the numbers mean, and what they do not: latency here is end-to-end wall
time per case from one client on one machine. It is a like-for-like comparison
of two inference paths, not a capacity measurement.
"""

from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
from typing import Callable, Dict, List

from sdengine import DecisionEngine, ScoringClient, ScoringClientError
from sdengine.engine import calibration_table
from datasets import load

from .questions import BY_DATASET


def _percentile(values: List[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = min(int(q * len(ordered)), len(ordered) - 1)
    return ordered[index]


def _summarise(name: str, latencies: List[float], hits: List[bool]) -> Dict[str, float]:
    return {
        "lane": name,
        "cases": len(latencies),
        "accuracy": sum(hits) / len(hits) if hits else float("nan"),
        "mean_ms": statistics.fmean(latencies) * 1000 if latencies else float("nan"),
        "p50_ms": _percentile(latencies, 0.50) * 1000,
        "p95_ms": _percentile(latencies, 0.95) * 1000,
        "total_s": sum(latencies),
    }


def scoring_lane(engine: DecisionEngine, question, rows) -> Dict[str, object]:
    latencies, hits, pairs = [], [], []
    for row in rows:
        start = time.perf_counter()
        answer = engine.ask(row["state"], question)
        latencies.append(time.perf_counter() - start)
        hits.append(answer.choice == row["label"])
        pairs.append((answer, row["label"]))
    summary = _summarise("scoring", latencies, hits)
    summary["calibration"] = calibration_table(pairs)
    return summary


def generation_lane(client: ScoringClient, question, rows) -> Dict[str, object]:
    """The lane this replaces: generate text, then parse it back into a label."""
    latencies, hits, unparsable = [], [], 0
    options = list(question.options)
    for row in rows:
        prompt = question.render(row["state"])
        start = time.perf_counter()
        try:
            text = client.generate(prompt, max_tokens=32)
        except ScoringClientError:
            text = ""
        latencies.append(time.perf_counter() - start)

        parsed = _parse(text, question)
        if parsed is None:
            unparsable += 1
            # A real system retries here, which is exactly the cost being
            # measured; we count it as a miss rather than hiding it.
            hits.append(False)
        else:
            hits.append(parsed == row["label"])

    summary = _summarise("generation", latencies, hits)
    summary["unparsable"] = unparsable
    summary["options"] = options
    return summary


def _parse(text: str, question) -> str | None:
    """Recover a label from free text. This step is what the scoring lane removes."""
    cleaned = text.strip()
    if not cleaned:
        return None
    head = cleaned.split()[0].strip(".,:;\"'*`")
    mapping = question.letter_to_option
    if head.upper() in mapping:
        return mapping[head.upper()]
    lowered = cleaned.lower()
    matches = [option for option in question.options if option.lower() in lowered]
    return matches[0] if len(matches) == 1 else None


def _barrier_run(tasks: Dict[str, Callable[[], Dict[str, object]]]) -> Dict[str, object]:
    barrier = threading.Barrier(len(tasks))
    results: Dict[str, object] = {}
    errors: Dict[str, str] = {}

    def wrap(name: str, fn: Callable[[], Dict[str, object]]) -> None:
        barrier.wait()
        try:
            results[name] = fn()
        except Exception as exc:  # noqa: BLE001 - reported, not swallowed
            errors[name] = f"{type(exc).__name__}: {exc}"

    threads = [threading.Thread(target=wrap, args=(n, f)) for n, f in tasks.items()]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        results["errors"] = errors
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="support_routing", choices=sorted(BY_DATASET))
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    rows = load(args.dataset)[: args.limit]
    question = BY_DATASET[args.dataset]

    client = ScoringClient(base_url=args.base_url, model=args.model)
    engine = DecisionEngine(client, warn_without_escape_hatch=False)

    try:
        engine.ask(rows[0]["state"], question)  # warm-up, outside the timings
    except ScoringClientError as exc:
        print(f"error: {exc}")
        return 1

    results = _barrier_run(
        {
            "scoring": lambda: scoring_lane(engine, question, rows),
            "generation": lambda: generation_lane(client, question, rows),
        }
    )
    report = {"dataset": args.dataset, "model": args.model, **results}
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
