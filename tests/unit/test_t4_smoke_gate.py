"""Fake-model coverage for the T4 smoke gate helpers.

This host has no GPU and no ``llama_cpp``, so the live gates cannot run here.
The fake model below implements a simple KV cache: ``eval`` extends the state
and derives next-token logits from it, so an incremental prefill really has to
start from the prefix state to produce the same logits as the full eval.
"""

import importlib.util
import io
import json
import os
import types
import unittest
from contextlib import redirect_stderr

import m2support

_VOCAB = 16


def _t4():
    path = os.path.join(m2support.ROOT, "scripts", "t4_smoke_gate.py")
    spec = importlib.util.spec_from_file_location("t4_smoke_gate_fake_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeKvModel(object):
    """A tiny model with a real (list-backed) KV cache and greedy output.

    ``reuse=False`` simulates a broken cache: ``eval`` replaces the state
    instead of extending it, so an incremental prefill no longer sees the
    prefix.
    """

    def __init__(self, reuse=True, per_token=0.0):
        self.reuse = reuse
        self.per_token = per_token
        self.state = []
        self._scores = None
        self.resets = 0
        self.seeds = []
        self.cache = "installed"

    def tokenize(self, data):
        return list(data)

    def reset(self):
        self.state = []
        self._scores = None
        self.resets += 1

    def set_seed(self, seed):
        self.seeds.append(seed)

    def set_cache(self, cache):
        self.cache = cache

    def _logits(self):
        digest = 0
        for token in self.state:
            digest = (digest * 131 + token) % 1000003
        return [((digest + (index + 1) * 17) % 211) / 211.0 for index in range(_VOCAB)]

    def eval(self, tokens):
        if self.per_token:
            import time

            time.sleep(self.per_token * len(tokens))
        if self.reuse:
            self.state = self.state + list(tokens)
        else:
            self.state = list(tokens)
        self._scores = [self._logits()]

    def create_completion(self, prompt, **kwargs):
        # A real completion leaves prompt + generated tokens in the KV state.
        drafted = "ready" if not self.state else "continued"
        self.state = self.state + list(prompt.encode("utf-8"))
        self.state = self.state + list(drafted.encode("utf-8"))
        return {"choices": [{"text": drafted}]}


class GreedyGateTest(unittest.TestCase):
    def setUp(self):
        self.module = _t4()
        self.prompt = "the quick brown fox " * 4 + self.module._PROMPT_SUFFIX

    def test_reset_is_what_makes_the_two_calls_identical(self):
        leaky = _FakeKvModel()
        first = self.module._greedy_text(leaky, self.prompt)
        second = self.module._greedy_text(leaky, self.prompt)
        self.assertNotEqual(first, second)

        clean = _FakeKvModel()
        identical, first, second = self.module._greedy_gate(clean, self.prompt)
        self.assertTrue(identical)
        self.assertEqual(first, second)
        self.assertEqual(clean.resets, 2)
        self.assertEqual(clean.seeds, [0, 0])

    def test_mismatch_is_reported_with_tokens_and_fragments(self):
        class _Drifting(_FakeKvModel):
            def create_completion(self, prompt, **kwargs):
                drafted = "ready" if self.resets <= 1 else "thinking"
                return {"choices": [{"text": drafted}]}

        buffer = io.StringIO()
        with redirect_stderr(buffer):
            identical, _first, _second = self.module._greedy_gate(
                _Drifting(), self.prompt
            )
        self.assertFalse(identical)
        text = buffer.getvalue()
        self.assertIn("greedy output differs at token", text)
        self.assertIn("first_fragment=", text)
        self.assertIn("second_fragment=", text)


class PrefixReuseTest(unittest.TestCase):
    def setUp(self):
        self.module = _t4()
        self.prefix = "the quick brown fox jumps over the lazy dog " * 2
        self.suffix = self.module._PROMPT_SUFFIX

    def test_clean_cache_passes_both_gates(self):
        model = _FakeKvModel(per_token=0.001)
        self.module._disable_cache(model)
        self.assertIsNone(model.cache)
        values = self.module._measure_model(model, self.prefix, self.suffix)
        self.assertEqual(values["identical_greedy"], 1)
        self.assertTrue(values["reuse_verified"])
        self.assertIsNotNone(values["prefix_reuse_ratio"])
        self.assertLess(values["prefix_reuse_ratio"], 0.5)
        self.assertGreater(values["prefill_tokens_per_second"], 0)
        self.assertGreater(values["decode_tokens_per_second"], 0)
        self.assertTrue(self.module._passes("identical_greedy", values["identical_greedy"]))
        self.assertTrue(
            self.module._passes("prefix_reuse_ratio", values["prefix_reuse_ratio"])
        )
        values.update({"cuda_visible": 1, "load_seconds": 6.0, "peak_vram_gib": 7.5})
        self.assertTrue(self.module._gate_ok(values, values["reuse_verified"]))

    def test_broken_cache_fails_loudly_and_withholds_the_ratio(self):
        model = _FakeKvModel(reuse=False, per_token=0.001)
        buffer = io.StringIO()
        with redirect_stderr(buffer):
            values = self.module._measure_model(model, self.prefix, self.suffix)
        self.assertFalse(values["reuse_verified"])
        self.assertIsNone(values["prefix_reuse_ratio"])
        values.update({"cuda_visible": 1, "load_seconds": 6.0, "peak_vram_gib": 7.5})
        self.assertFalse(self.module._gate_ok(values, values["reuse_verified"]))
        text = buffer.getvalue()
        self.assertIn("prefix reuse verification failed", text)
        self.assertIn("full next token", text)
        self.assertIn("incremental next token", text)

    def test_unverifiable_logits_do_not_produce_a_ratio(self):
        model = _FakeKvModel(per_token=0.001)
        original_eval = model.eval

        def no_scores(tokens):
            original_eval(tokens)
            model._scores = None

        model.eval = no_scores
        buffer = io.StringIO()
        with redirect_stderr(buffer):
            values = self.module._measure_model(model, self.prefix, self.suffix)
        self.assertFalse(values["reuse_verified"])
        self.assertIsNone(values["prefix_reuse_ratio"])
        self.assertIn("cannot be verified", buffer.getvalue())

    def test_verify_next_token_compares_argmax_and_values(self):
        verify = self.module._verify_next_token
        self.assertIsNone(verify(None, [0.1, 0.2]))
        self.assertIsNone(verify([0.1, 0.2], None))
        self.assertTrue(verify([0.1, 0.9], [0.2, 0.8]))
        self.assertFalse(verify([0.1, 0.9], [0.9, 0.1]))
        self.assertFalse(verify([0.1], [0.1, 0.2]))

    def test_last_logits_reads_scores_property_and_context(self):
        model = types.SimpleNamespace(_scores=[[0.0, 0.0], [1.0, 2.0]])
        self.assertEqual(self.module._last_logits(model), [1.0, 2.0])
        property_model = types.SimpleNamespace(_scores=None, scores=[[5.0, 6.0]])
        self.assertEqual(self.module._last_logits(property_model), [5.0, 6.0])
        indexed = types.SimpleNamespace(
            n_tokens=2, scores=[[1.0, 1.0], [9.0, 9.0], [0.0, 0.0]]
        )
        self.assertEqual(self.module._last_logits(indexed), [9.0, 9.0])
        flat = types.SimpleNamespace(scores=[3.0, 4.0])
        self.assertEqual(self.module._last_logits(flat), [3.0, 4.0])
        ctx_model = types.SimpleNamespace(
            _ctx=types.SimpleNamespace(get_logits=lambda: [[3.0, 4.0]])
        )
        self.assertEqual(self.module._last_logits(ctx_model), [3.0, 4.0])
        self.assertIsNone(self.module._last_logits(types.SimpleNamespace()))
        self.assertIsNone(self.module._last_logits(types.SimpleNamespace(_scores=[])))


class RuntimeResetTest(unittest.TestCase):
    def test_reset_model_state_prefers_reset_then_seeds(self):
        from interviewer.llm import runtime

        model = _FakeKvModel()
        self.assertTrue(runtime.reset_model_state(model, seed=7))
        self.assertEqual(model.resets, 1)
        self.assertEqual(model.seeds, [7])

    def test_reset_model_state_falls_back_to_context_clear(self):
        from interviewer.llm import runtime

        cleared = []

        class _Ctx(object):
            def kv_cache_clear(self):
                cleared.append(True)

        model = types.SimpleNamespace(n_tokens=12, _ctx=_Ctx())
        model.set_seed = lambda seed: cleared.append(seed)
        self.assertTrue(runtime.reset_model_state(model, seed=0))
        self.assertEqual(cleared, [True, 0])
        self.assertEqual(model.n_tokens, 0)
        self.assertFalse(runtime.reset_model_state(None))

    def test_generate_resets_kv_before_each_generation(self):
        from interviewer.llm import runtime

        calls = []

        class _Model(object):
            def reset(self):
                calls.append("reset")

            def set_seed(self, seed):
                calls.append(("seed", seed))

            def create_chat_completion(self, **kwargs):
                calls.append("generate")
                return {
                    "choices": [{"message": {"content": json.dumps({"claims": []})}}]
                }

        backend = runtime.LLM("llama", _Model())
        backend.generate("claims", {"project": "p"})
        self.assertEqual(calls, ["reset", ("seed", 0), "generate"])


if __name__ == "__main__":
    unittest.main()
