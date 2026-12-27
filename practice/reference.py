"""Independent target-only reference outputs.

This module deliberately does not import the engine (`two_clocks`): it is a
separate, minimal implementation of the official oracle rule, so a candidate
engine is never checked against itself.

Rule: each request runs alone. Its prompt is fed in consecutive 128-token
chunks through one KV cache; the first output token is the greedy argmax of
the final chunk's last logits row; each later token feeds the previous one.
Ties resolve to the lowest token ID; EOS is an ordinary token; exactly
`output_tokens` tokens are produced.

Outputs can be stored and reused. An entry is reused only if the target,
revision, precision, reference implementation (source hash), device and
library versions recorded in the store match, and the request's prompt tokens
and output budget hash to the same key.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch

REFERENCE_IMPL = "target-only/chunk128/greedy-first-max/v1"
CHUNK = 128


@torch.inference_mode()
def reference_generate(model: Any, prompt_ids: list[int], output_tokens: int,
                       device: str, chunk: int = CHUNK) -> list[int]:
    dev = torch.device(device)
    cache = None
    logits = None
    for start in range(0, len(prompt_ids), chunk):
        ids = torch.tensor([prompt_ids[start:start + chunk]], dtype=torch.long, device=dev)
        out = model(input_ids=ids, past_key_values=cache, use_cache=True)
        cache, logits = out.past_key_values, out.logits[0, -1]
    tokens: list[int] = []
    while True:
        token = int(torch.argmax(logits).item())   # first maximal index = lowest ID on ties
        tokens.append(token)
        if len(tokens) == output_tokens:
            return tokens
        out = model(input_ids=torch.tensor([[token]], dtype=torch.long, device=dev),
                    past_key_values=cache, use_cache=True)
        cache, logits = out.past_key_values, out.logits[0, -1]


def request_key(prompt_ids: list[int], output_tokens: int) -> str:
    payload = json.dumps([[int(t) for t in prompt_ids], int(output_tokens)], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def implementation_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def reference_meta(env: dict) -> dict:
    """Everything that must match for stored outputs to be reused."""
    return {"reference_impl": REFERENCE_IMPL, "reference_impl_sha256": implementation_sha256(),
            "chunk": CHUNK, "target": env.get("target"), "target_revision": env.get("target_revision"),
            "dtype": env.get("dtype"), "gpu": env.get("gpu"), "torch": env.get("torch"),
            "transformers": env.get("transformers")}


class ReferenceStore:
    """JSON-backed cache of reference outputs, invalidated wholesale on any meta change."""

    def __init__(self, path: Path | None, meta: dict):
        self.path = path
        self.meta = meta
        self.entries: dict[str, list[int]] = {}
        self.hits = 0
        self.misses = 0
        self.invalidated = False
        if path is not None and path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("meta") == meta:
                self.entries = data.get("entries", {})
            else:
                self.invalidated = True

    def outputs(self, model: Any, device: str, fixture: list[dict]) -> dict[str, list[int]]:
        result = {}
        for r in fixture:
            key = request_key(r["prompt_ids"], r["output_tokens"])
            if key in self.entries:
                self.hits += 1
            else:
                self.misses += 1
                self.entries[key] = reference_generate(model, r["prompt_ids"],
                                                       r["output_tokens"], device)
            result[r["request_id"]] = list(self.entries[key])
        return result

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"meta": self.meta, "entries": self.entries}) + "\n",
                             encoding="utf-8")
