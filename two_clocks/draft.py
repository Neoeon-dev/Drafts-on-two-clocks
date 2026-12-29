"""Draft model provisioning for speculative variants (M6).

The judge Context exposes only `target`, `device`, `eos_id` and `max_active`;
there is no draft attribute. Variants that speculate therefore load the
approved draft themselves:

  * checkpoint Qwen/Qwen2.5-0.5B at the pinned revision below, loaded through
    the same Transformers class and attention implementation as the target,
    in the target's dtype (FP16 on the judge T4), on the target's device, in
    eval mode with gradients disabled;
  * loaded on the first `make_engine` call of a speculative variant (the judge
    and the practice driver call the factory for warmup before any timed
    replay), then kept for the life of the process: the weights are immutable,
    which the adapter contract allows ("You may keep immutable weights ... in
    the worker process"). Request caches and engine state are never cached;
  * before first use, the target and draft tokenizers (each at its pinned
    revision) are compared token by token. Equal vocabulary sizes alone are
    not accepted as evidence; a mismatch raises VocabMismatch.

No other variant imports a model here, and `describe_variant` never triggers a
load. Setting TWO_CLOCKS_DRAFT_PATH points the loader at a local checkpoint
directory (debugging only; recorded as the draft source, so results and resume
fingerprints show it).

Draft token IDs are only ever *proposals*: every emitted token is a target
argmax, so even an incompatible draft could cost speed, never correctness.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable

DRAFT = "Qwen/Qwen2.5-0.5B"
DRAFT_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
PATH_ENV = "TWO_CLOCKS_DRAFT_PATH"


class VocabMismatch(RuntimeError):
    """Target and draft tokenizers do not map the same strings to the same IDs."""


@dataclass
class DraftHandle:
    model: Any
    identity: dict = field(default_factory=dict)


def static_identity() -> dict:
    """What a speculative variant will load; needs no model (used for config fingerprints)."""
    path = os.environ.get(PATH_ENV)
    return {"model": DRAFT, "revision": DRAFT_REVISION, "source": path or "hub",
            "dtype": "same_as_target", "attn_implementation": "sdpa"}


def vocab_fingerprint(vocab: dict[str, int]) -> str:
    return hashlib.sha256(json.dumps(sorted(vocab.items()), separators=(",", ":")).encode()).hexdigest()


def check_vocab_compatible(target_tok: Any, draft_tok: Any, target_vocab_size: int,
                           draft_vocab_size: int) -> dict:
    """Token-by-token compatibility check; returns a summary or raises VocabMismatch."""
    tv, dv = target_tok.get_vocab(), draft_tok.get_vocab()
    problems = []
    if tv != dv:
        diff = sum(1 for k in set(tv) | set(dv) if tv.get(k) != dv.get(k))
        problems.append(f"token->id maps differ in {diff} entries ({len(tv)} vs {len(dv)} tokens)")
    if sorted(target_tok.all_special_ids) != sorted(draft_tok.all_special_ids):
        problems.append("special token IDs differ")
    for attr in ("eos_token_id", "pad_token_id", "bos_token_id"):
        if getattr(target_tok, attr, None) != getattr(draft_tok, attr, None):
            problems.append(f"{attr} differs")
    max_id = max(tv.values()) if tv else -1
    if target_vocab_size <= max_id or draft_vocab_size <= max_id:
        problems.append(f"embedding rows ({target_vocab_size}, {draft_vocab_size}) do not cover id {max_id}")
    if problems:
        raise VocabMismatch("; ".join(problems))
    return {"tokens": len(tv), "vocab_sha256": vocab_fingerprint(tv),
            "target_vocab_size": int(target_vocab_size), "draft_vocab_size": int(draft_vocab_size)}


def load_pretrained(context: Any) -> DraftHandle:
    """Load the pinned draft next to context.target (same device and dtype)."""
    from transformers import AutoTokenizer, Qwen2ForCausalLM

    target = context.target
    dtype = next(target.parameters()).dtype
    path = os.environ.get(PATH_ENV)
    src, kwargs = (path, {}) if path else (DRAFT, {"revision": DRAFT_REVISION})
    model = Qwen2ForCausalLM.from_pretrained(src, dtype=dtype, attn_implementation="sdpa", **kwargs)
    model.to(context.device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    target_src = getattr(target.config, "_name_or_path", None) or TARGET
    target_kwargs = {"revision": TARGET_REVISION} if target_src == TARGET else {}
    vocab = check_vocab_compatible(AutoTokenizer.from_pretrained(target_src, **target_kwargs),
                                   AutoTokenizer.from_pretrained(src, **kwargs),
                                   target.config.vocab_size, model.config.vocab_size)
    identity = dict(static_identity(), dtype=str(dtype).replace("torch.", ""),
                    device=str(context.device), vocab_check=vocab,
                    parameters=sum(p.numel() for p in model.parameters()))
    return DraftHandle(model, identity)


_loader: Callable[[Any], DraftHandle] = load_pretrained
_cache: dict[tuple, DraftHandle] = {}
loads = 0                      # how many times a loader actually ran (tests, diagnostics)


def get_draft(context: Any) -> DraftHandle:
    """The process-wide draft for this target and device, loading it on first use."""
    global loads
    key = (id(context.target), str(context.device))
    if key not in _cache:
        _cache[key] = _loader(context)
        loads += 1
    return _cache[key]


def release_cached() -> None:
    """Drop cached drafts (e.g. before measuring a variant that does not use one)."""
    _cache.clear()


@contextlib.contextmanager
def use_loader(loader: Callable[[Any], DraftHandle]):
    """Temporarily replace the loader (tests); the cache is cleared on entry and exit."""
    global _loader
    old = _loader
    _loader = loader
    _cache.clear()
    try:
        yield
    finally:
        _loader = old
        _cache.clear()
