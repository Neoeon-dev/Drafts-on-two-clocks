"""Real Transformers Qwen2 path (random tiny weights, float32). Skipped without transformers.

* Engine variants vs the independent reference (practice/reference.py) and a
  no-cache full-sequence recomputation.
* Batched decode on real DynamicCaches with different context lengths:
  logits and scattered K/V must match single-request decode numerically.
* Dynamic admission (staggered arrivals, > 8 requests) and completion inside a batch.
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

from practice.reference import reference_generate  # noqa: E402
from submission import make_engine  # noqa: E402
from two_clocks.runner import TargetRunner, cache_layers  # noqa: E402


def tiny_model(attn: str):
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=256, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=2048, attn_implementation=attn)
    return Qwen2ForCausalLM(cfg).eval()


def run_engine(engine, schedule, max_steps=5000):
    got = {}
    for i in range(max_steps):
        engine.step(schedule.get(i, []), lambda rid, t: got.setdefault(rid, []).append(t))
        if engine.idle and i >= max(schedule):
            return got
    raise AssertionError("did not finish")


@unittest.skipIf(Qwen2ForCausalLM is None, "transformers not installed")
class TestTinyQwen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = tiny_model("sdpa")
        cls.ctx = SimpleNamespace(target=cls.model, device="cpu", eos_id=0, max_active=8)

    def requests(self, seed, lengths):
        rng = random.Random(seed)
        return [{"request_id": f"r{i}", "arrival_ms": 0, "output_tokens": rng.randint(1, 14),
                 "prompt_ids": [rng.randrange(256) for _ in range(n)]}
                for i, n in enumerate(lengths)]

    def test_reference_matches_full_recompute(self):
        with torch.inference_mode():
            for r in self.requests(1, [1, 130, 256, 9, 300]):
                ref = reference_generate(self.model, r["prompt_ids"], r["output_tokens"], "cpu")
                hist = list(r["prompt_ids"])
                for _ in range(r["output_tokens"]):
                    logits = self.model(input_ids=torch.tensor([hist])).logits[0, -1]
                    hist.append(int(torch.argmax(logits)))
                self.assertEqual(ref, hist[len(r["prompt_ids"]):])

    def test_variants_match_reference_dynamic(self):
        reqs = self.requests(2, [1, 130, 256, 9, 300, 64, 129, 2, 17, 400, 5])  # 11 > max_active
        reqs[3]["output_tokens"] = 1                                             # finishes at prefill
        ref = {r["request_id"]: reference_generate(self.model, r["prompt_ids"],
                                                   r["output_tokens"], "cpu") for r in reqs}
        schedule = {0: reqs[:3], 2: reqs[3:6], 5: reqs[6:9], 30: reqs[9:]}
        for variant in ("baseline", "batched_decode"):
            engine = make_engine(self.ctx, variant)
            self.assertEqual(run_engine(engine, schedule), ref, variant)
        c = engine.final_counters()
        self.assertGreater(c["max_decode_batch"], 1)
        self.assertLess(c["decode_batches"], c["decoded_tokens"])

    def test_batched_logits_and_cache_match_single(self):
        for attn in ("sdpa", "eager"):
            model = tiny_model(attn)
            runner = TargetRunner(model, "cpu")
            prompts = [[3] * 1, list(range(1, 140)), [7, 8, 9] * 50, list(range(200, 256))]
            caches_b, caches_s, last, lens = [], [], [], []
            for p in prompts:
                tok, c1 = runner.forward(None, p)
                _, c2 = runner.forward(None, p)          # identical copy for the single path
                caches_b.append(c1)
                caches_s.append(c2)
                last.append(tok)
                lens.append(len(p))
            for _ in range(3):                           # several steps: growing, ragged caches
                pending = runner.decode_batch(caches_b, last, lens)
                single_logits, single_tokens = [], []
                with torch.inference_mode():
                    for b, c in enumerate(caches_s):
                        out = model(input_ids=torch.tensor([[last[b]]]), past_key_values=c,
                                    use_cache=True)
                        single_logits.append(out.logits[0, -1])
                        single_tokens.append(int(torch.argmax(out.logits[0, -1])))
                torch.testing.assert_close(pending.logits, torch.stack(single_logits),
                                           atol=1e-4, rtol=1e-4, msg=attn)
                self.assertEqual(pending.tokens, single_tokens, attn)
                runner.scatter(pending, [True] * len(prompts))
                for cb, cs, n in zip(caches_b, caches_s, lens):
                    self.assertEqual(cb.get_seq_length(), n + 1)
                    for (kb, vb), (ks, vs) in zip(cache_layers(cb), cache_layers(cs)):
                        self.assertEqual(kb.shape, ks.shape)            # no padding kept
                        torch.testing.assert_close(kb, ks, atol=1e-5, rtol=1e-5)
                        torch.testing.assert_close(vb, vs, atol=1e-5, rtol=1e-5)
                last = pending.tokens
                lens = [n + 1 for n in lens]

    def test_finished_request_left_out_of_scatter(self):
        runner = TargetRunner(self.model, "cpu")
        _, c1 = runner.forward(None, [1, 2, 3])
        _, c2 = runner.forward(None, list(range(50)))
        pending = runner.decode_batch([c1, c2], [4, 5], [3, 50])
        runner.scatter(pending, [False, True])
        self.assertEqual((c1.get_seq_length(), c2.get_seq_length()), (3, 51))


if __name__ == "__main__":
    unittest.main()
