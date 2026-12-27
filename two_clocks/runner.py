"""Model execution: the only module that touches the target model.

The baseline runner executes exactly one request per forward pass, with that
request's own KV cache. Future runners (batched decode, speculative verify)
can be added alongside without changing the scheduler/engine contract.
"""
from __future__ import annotations

from typing import Any

import torch


def greedy_argmax(logits: torch.Tensor) -> int:
    """Exact greedy choice over a 1-D logits row; ties resolve to the lowest ID.

    torch.argmax is documented to return the index of the first maximal value,
    which is exactly the lowest-ID tie-break the oracle requires. `.item()`
    synchronises with the device, so the returned int is host-ready.
    """
    return int(torch.argmax(logits, dim=-1).item())


class TargetRunner:
    """Runs single-request forwards against a Hugging Face causal LM.

    `forward(cache, token_ids)` appends `token_ids` to the request's cache and
    returns (greedy next token after the last input position, updated cache).
    """

    def __init__(self, model: Any, device: str):
        self.model = model
        self.device = torch.device(device)
        self.forwards = 0
        self.tokens_processed = 0

    @torch.inference_mode()
    def forward(self, cache: Any, token_ids: list[int]) -> tuple[int, Any]:
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        # past_key_values=None on the first chunk lets Transformers create a
        # fresh DynamicCache; later calls extend it. Positions are inferred
        # from the cache length, and with no padding the mask is plain causal.
        out = self.model(input_ids=input_ids, past_key_values=cache, use_cache=True)
        token = greedy_argmax(out.logits[0, -1])
        self.forwards += 1
        self.tokens_processed += len(token_ids)
        return token, out.past_key_values
