"""Real Transformers Qwen2 path (random tiny weights, float32). Skipped without transformers.

Checks that chunked prefill + per-request DynamicCache + decode reproduces a
no-cache full-sequence greedy recomputation, and that concurrency matches
running each request alone.
"""
from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    from transformers import Qwen2Config, Qwen2ForCausalLM
except ImportError:  # pragma: no cover
    Qwen2ForCausalLM = None

from practice.oracle import oracle_tokens  # noqa: E402
from submission import make_engine  # noqa: E402


@unittest.skipIf(Qwen2ForCausalLM is None, "transformers not installed")
class TestTinyQwen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=256, hidden_size=64, intermediate_size=128,
                          num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                          max_position_embeddings=2048, attn_implementation="sdpa")
        cls.model = Qwen2ForCausalLM(cfg).eval()
        cls.ctx = SimpleNamespace(target=cls.model, device="cpu", eos_id=0, max_active=8)

    def test_matches_full_recompute_and_isolation(self):
        rng = random.Random(1)
        reqs = [{"request_id": f"r{i}", "arrival_ms": 0, "output_tokens": rng.randint(1, 12),
                 "prompt_ids": [rng.randrange(256) for _ in range(n)]}
                for i, n in enumerate([1, 130, 256, 9, 300])]
        ref = oracle_tokens(lambda: make_engine(self.ctx, "baseline"), reqs)
        with torch.inference_mode():
            for r in reqs:
                hist = list(r["prompt_ids"])
                for _ in range(r["output_tokens"]):
                    logits = self.model(input_ids=torch.tensor([hist])).logits[0, -1]
                    hist.append(int(torch.argmax(logits)))
                self.assertEqual(ref[r["request_id"]], hist[len(r["prompt_ids"]):])
        engine = make_engine(self.ctx, "baseline")
        got, steps = {}, 0
        engine.step(reqs, lambda rid, t: got.setdefault(rid, []).append(t))
        while not engine.idle and steps < 1000:
            engine.step([], lambda rid, t: got.setdefault(rid, []).append(t))
            steps += 1
        self.assertEqual(got, ref)


if __name__ == "__main__":
    unittest.main()
