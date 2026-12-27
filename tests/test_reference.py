"""Independent reference path and its on-disk store. CPU only."""
from __future__ import annotations

import ast
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from practice import reference as ref  # noqa: E402
from tests.fake_model import FakeCausalLM  # noqa: E402

ENV = {"target": "Qwen/Qwen2.5-1.5B", "target_revision": "rev", "dtype": "float16",
       "gpu": "Tesla T4", "torch": "2.12.0+cu126", "transformers": "5.15.1"}


class CountingLM(FakeCausalLM):
    def __init__(self):
        super().__init__()
        self.n = 0

    def __call__(self, *a, **k):
        self.n += 1
        return super().__call__(*a, **k)


def fx(*specs):
    return [{"request_id": rid, "prompt_ids": p, "output_tokens": n} for rid, p, n in specs]


class TestReference(unittest.TestCase):
    def test_independent_of_engine(self):
        tree = ast.parse(Path(ref.__file__).read_text(encoding="utf-8"))
        mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        mods |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        self.assertFalse(any(m and m.startswith(("two_clocks", "submission")) for m in mods))

    def test_chunking_forward_count(self):
        lm = CountingLM()
        ref.reference_generate(lm, list(range(1, 300)), 5, "cpu")    # 299 tokens -> 3 chunks
        self.assertEqual(lm.n, 3 + 4)
        self.assertEqual([c[1] for c in lm.calls[:3]], [128, 128, 43])

    def test_store_reuse_and_invalidation(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ref.json"
            fixture = fx(("a", [1, 2, 3], 4), ("b", [5] * 130, 6), ("c", [1, 2, 3], 2))
            lm = CountingLM()
            s1 = ref.ReferenceStore(path, ref.reference_meta(ENV))
            out1 = s1.outputs(lm, "cpu", fixture)
            s1.save()
            self.assertEqual((s1.hits, s1.misses), (0, 3))   # same prompt, other budget: miss

            lm2 = CountingLM()
            s2 = ref.ReferenceStore(path, ref.reference_meta(ENV))
            renamed = fx(("x", [1, 2, 3], 4), ("y", [5] * 130, 6), ("z", [1, 2, 4], 4))
            out2 = s2.outputs(lm2, "cpu", renamed)
            self.assertEqual((s2.hits, s2.misses), (2, 1))   # keyed by tokens, not request id
            self.assertEqual(out2["x"], out1["a"])

            for field, value in (("dtype", "float32"), ("target_revision", "other"),
                                 ("gpu", "cpu")):
                s3 = ref.ReferenceStore(path, ref.reference_meta({**ENV, field: value}))
                self.assertTrue(s3.invalidated, field)
                self.assertEqual(s3.entries, {})

            meta = ref.reference_meta(ENV)
            meta["reference_impl_sha256"] = "0" * 64                 # implementation changed
            self.assertTrue(ref.ReferenceStore(path, meta).invalidated)


if __name__ == "__main__":
    unittest.main()
