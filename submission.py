from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM

# Make the engine package importable however the judge loads this file.
_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from two_clocks.variants import build_engine  # noqa: E402


class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int


def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> Engine:
    """Return a fresh engine with empty queue and KV state.

    Supported variants: "optimized", "ablation" (judge contract) and "baseline"
    (practice reference). In this phase all three run the reference baseline.
    context.eos_id is deliberately unused: EOS never ends a request early.
    """
    return build_engine(context, variant)
