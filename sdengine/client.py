"""Thin HTTP client for an SGLang server.

Only three endpoints matter here:

``POST /tokenize``   - turn a string into token ids (used to prove a label is
                       exactly one token).
``POST /v1/score``   - run one forward pass over ``query`` and return, for the
                       next position, a softmax restricted to
                       ``label_token_ids``.
``POST /v1/chat/completions``
                     - ordinary autoregressive generation, used only by the
                       benchmark as the comparison lane.

Nothing outside this module knows the server exists.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Dict, List, Sequence

DEFAULT_BASE_URL = "http://127.0.0.1:30000"


class ScoringClientError(RuntimeError):
    """Any failure talking to the inference server."""


class ScoringClient:
    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        model: str = "Qwen/Qwen2.5-0.5B-Instruct",
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    # ------------------------------------------------------------------ http
    def _post(self, path: str, payload: Dict[str, Any]) -> Any:
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:  # pragma: no cover - server-side
            detail = exc.read().decode("utf-8", "replace")[:500]
            raise ScoringClientError(f"POST {path} -> HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise ScoringClientError(
                f"cannot reach the inference server at {self.base_url}: {exc.reason}. "
                "Start it first (see the README)."
            ) from exc

    # ------------------------------------------------------------- endpoints
    def tokenize(self, text: str) -> List[int]:
        """Token ids for ``text`` with no special tokens added."""
        result = self._post("/tokenize", {"text": text, "add_special_tokens": False})
        if isinstance(result, dict):
            for key in ("tokens", "token_ids", "input_ids"):
                if key in result:
                    return list(result[key])
            raise ScoringClientError(f"unexpected /tokenize response keys: {sorted(result)}")
        return list(result)

    def score(self, query: str, label_token_ids: Sequence[int]) -> List[float]:
        """One forward pass; softmax restricted to ``label_token_ids``.

        ``items`` is deliberately empty: we score the continuation of ``query``
        itself rather than a set of candidate completions.
        """
        result = self._post(
            "/v1/score",
            {
                "model": self.model,
                "query": query,
                "items": [],
                "label_token_ids": list(label_token_ids),
                "apply_softmax": True,
            },
        )
        scores = result["scores"] if isinstance(result, dict) else result
        # Some builds nest one row per item; with no items we get a single row.
        if scores and isinstance(scores[0], (list, tuple)):
            scores = scores[0]
        if len(scores) != len(label_token_ids):
            raise ScoringClientError(
                f"server returned {len(scores)} scores for "
                f"{len(label_token_ids)} labels"
            )
        return [float(value) for value in scores]

    def generate(self, prompt: str, max_tokens: int = 32) -> str:
        """Ordinary generation. Only the benchmark's comparison lane uses this."""
        result = self._post(
            "/v1/chat/completions",
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
            },
        )
        return result["choices"][0]["message"]["content"]
