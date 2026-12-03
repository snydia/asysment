"""Milestone 7 R1: deterministic code-surprisal probing.

The structural score must be pure and reproducible, ignore prose that lives in
comments or string literals, and never probe demoted (docs/demo/test) paths.
The llama path is tested only through injected fake logits so the suite needs
no GPU, no model file and no ``llama_cpp`` import.  Probe generation must be a
whole-token counterfactual that never fires inside a longer number, and the
question bank must only emit probes whose anchors resolve on ``main``.
"""

import builtins
import math
import os
import shutil
import tempfile
import types
import unittest
from unittest import mock

import m2support

from interviewer.analysis import surprisal
from interviewer.api import Session
from interviewer.util.deadline import Deadline


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _symbol(path, name, kind="function", start=1, end=3):
    return types.SimpleNamespace(
        path=path, name=name, kind=kind, start_line=start, end_line=end
    )


def _span(path="core.py", name="pack", start=1, end=3):
    return surprisal.SurprisalSpan(
        path=path,
        name=name,
        start_line=start,
        end_line=end,
        score=1.0,
        mode="structural",
        tokens=(),
    )


def _repo():
    folder = tempfile.mkdtemp(prefix="m7-surprisal-repo-")
    m2support.git(folder, ["init", "-b", "main"])
    m2support.git(folder, ["config", "user.email", "test@example.com"])
    m2support.git(folder, ["config", "user.name", "Test"])
    return folder


def _commit(folder, message, files):
    for path, content in files.items():
        full = os.path.join(folder, path)
        parent = os.path.dirname(full)
        if parent and not os.path.isdir(parent):
            os.makedirs(parent)
        with open(full, "w", encoding="utf-8") as handle:
            handle.write(content)
        m2support.git(folder, ["add", path])
    m2support.git(folder, ["commit", "-m", message])


def _session_for(folder):
    fixture = m2support.fixture("candidate_injection")
    session = Session()
    session.start(
        {"text_path": os.path.join(fixture, "resume.txt")},
        [{"name": "demo", "path": folder}],
        {"path": os.path.join(fixture, "job_description.md")},
        [],
        "copilot",
    )
    return session


def _log_row(*probabilities):
    return [math.log(value) for value in probabilities]


def _snapshot(spans):
    return dict(
        (
            name,
            [
                (
                    span.path,
                    span.name,
                    span.start_line,
                    span.end_line,
                    span.score,
                    span.mode,
                    span.tokens,
                )
                for span in ranked
            ],
        )
        for name, ranked in spans.items()
    )


# ---------------------------------------------------------------------------
# Structural scoring
# ---------------------------------------------------------------------------

class ScoreStructuralTest(unittest.TestCase):
    TEXT = (
        "def pack_bits(mask, flags):\n"
        "    while True:\n"
        "        try:\n"
        "            mask = (mask << 1) | flags\n"
        "        except Exception:\n"
        "            return mask\n"
        "        if mask > 4096:\n"
        "            continue\n"
        "    return mask\n"
    )

    def test_score_is_pure_and_reproducible(self):
        corpus = {"mask": 1.5, "flags": 0.75}
        frozen = dict(corpus)
        first = surprisal.score_structural(self.TEXT, corpus_idf=corpus, name="pack_bits")
        second = surprisal.score_structural(self.TEXT, corpus_idf=corpus, name="pack_bits")
        self.assertEqual(first, second)
        self.assertEqual(corpus, frozen)
        self.assertEqual(first, round(first, 6))
        self.assertIsInstance(first, float)

    def test_comments_do_not_change_the_score(self):
        plain = "def read_value(source):\n    return source.value\n"
        commented = (
            "def read_value(source):\n"
            "    # while True: try: except Exception: retry sleep(1)\n"
            "    return source.value\n"
        )
        self.assertEqual(
            surprisal.score_structural(plain),
            surprisal.score_structural(commented),
        )

    def test_string_literals_do_not_change_the_score(self):
        plain = "def label(source):\n    return source\n"
        noisy = (
            "def label(source):\n"
            '    """alpha beta gamma delta epsilon zeta eta theta"""\n'
            "    return source\n"
        )
        self.assertEqual(
            surprisal.score_structural(plain),
            surprisal.score_structural(noisy),
        )
        self.assertEqual(
            surprisal.score_structural('value = "0"\n'),
            surprisal.score_structural('value = ""\n'),
        )

    def test_rare_constructs_outweigh_plain_code(self):
        plain = "def add(left, right):\n    return left + right\n"
        rare = (
            "def pack_bits(mask, flags):\n"
            "    while True:\n"
            "        try:\n"
            "            mask = (mask << 1) | flags\n"
            "        except Exception:\n"
            "            return mask\n"
            "    return mask\n"
        )
        self.assertGreater(
            surprisal.score_structural(rare), surprisal.score_structural(plain)
        )


class RankSpansTest(unittest.TestCase):
    def _index(self):
        return types.SimpleNamespace(
            symbols=(
                _symbol("core.py", "pack_bits", start=1, end=7),
                _symbol("tests/test_core.py", "test_pack", start=1, end=5),
                _symbol("docs/guide.py", "GuideDemo", kind="class", start=1, end=3),
                _symbol("demo_app.py", "demo", start=1, end=3),
                _symbol("src/util.py", "unpack_bits", kind="method", start=2, end=6),
                _symbol("core.py", "MODULE_ATTR", kind="attribute", start=9, end=9),
            )
        )

    def _reader(self, _repo, path):
        return {
            "core.py": (
                "line one\n"
                "def pack_bits(mask, flags):\n"
                "    while True:\n"
                "        mask = mask & 3\n"
                "        if mask > 99:\n"
                "            break\n"
                "    return mask\n"
                "line eight\n"
            ),
            "tests/test_core.py": "def test_pack():\n    assert True\n",
            "docs/guide.py": "class GuideDemo:\n    pass\n",
            "demo_app.py": "def demo():\n    return 1\n",
            "src/util.py": (
                "padding\n"
                "def unpack_bits(mask):\n"
                "    try:\n"
                "        return mask ^ 7\n"
                "    except Exception:\n"
                "        return 0\n"
            ),
        }[path]

    def test_only_core_non_demoted_symbols_are_ranked(self):
        spans = surprisal.rank_spans(self._index(), self._reader, repo="demo")
        paths = [span.path for span in spans]
        self.assertEqual(sorted(paths), ["core.py", "src/util.py"])
        self.assertNotIn("tests/test_core.py", paths)
        self.assertNotIn("docs/guide.py", paths)
        self.assertNotIn("demo_app.py", paths)
        # Scores are descending and the ordering key is total.
        self.assertEqual(
            [span.score for span in spans],
            sorted((span.score for span in spans), reverse=True),
        )

    def test_ranking_is_reproducible_and_limit_applies(self):
        first = surprisal.rank_spans(self._index(), self._reader, repo="demo")
        second = surprisal.rank_spans(self._index(), self._reader, repo="demo")
        self.assertEqual(first, second)
        limited = surprisal.rank_spans(
            self._index(), self._reader, repo="demo", limit=1
        )
        self.assertEqual(len(limited), 1)
        self.assertEqual(limited[0], first[0])

    def test_missing_reader_text_is_skipped_not_raised(self):
        def reader(_repo, path):
            if path == "core.py":
                raise IOError("gone")
            return self._reader(_repo, path)

        spans = surprisal.rank_spans(self._index(), reader, repo="demo")
        self.assertEqual([span.path for span in spans], ["src/util.py"])


# ---------------------------------------------------------------------------
# token_surprisal: the fake-logits injection point
# ---------------------------------------------------------------------------

class TokenSurprisalTest(unittest.TestCase):
    def test_exact_negative_log_probability(self):
        logits_fn = lambda prefix: _log_row(0.2, 0.3, 0.5)
        values = surprisal.token_surprisal([0, 1, 2], logits_fn)
        self.assertEqual(len(values), 2)
        self.assertAlmostEqual(values[0], -math.log(0.3), places=6)
        self.assertAlmostEqual(values[1], -math.log(0.5), places=6)

    def test_two_dimensional_logits_use_the_position_row(self):
        matrix = [_log_row(0.1, 0.2, 0.7), _log_row(0.6, 0.3, 0.1)]
        values = surprisal.token_surprisal([0, 2, 1], lambda prefix: matrix)
        self.assertEqual(len(values), 2)
        self.assertAlmostEqual(values[0], -math.log(0.7), places=6)
        self.assertAlmostEqual(values[1], -math.log(0.3), places=6)

    def test_values_are_capped_to_zero_and_thirty(self):
        impossible = surprisal.token_surprisal([0, 1], lambda prefix: [0.0, -800.0])
        self.assertEqual(impossible, [30.0])
        certain = surprisal.token_surprisal([1, 0], lambda prefix: [0.0, -800.0])
        self.assertEqual(certain, [0.0])
        for value in impossible + certain:
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 30.0)

    def test_max_tokens_and_short_input(self):
        logits_fn = lambda prefix: _log_row(0.2, 0.3, 0.5)
        self.assertEqual(
            surprisal.token_surprisal([0, 1, 2], logits_fn, max_tokens=1),
            [round(-math.log(0.3), 6)],
        )
        self.assertEqual(surprisal.token_surprisal([0], logits_fn), [])
        self.assertEqual(surprisal.token_surprisal([], logits_fn), [])

    def test_no_llama_cpp_import_is_required(self):
        real_import = builtins.__import__

        def guarded(name, *args, **kwargs):
            if name == "llama_cpp" or name.startswith("llama_cpp."):
                raise AssertionError("token_surprisal imported llama_cpp")
            return real_import(name, *args, **kwargs)

        self.assertNotIn("llama_cpp", surprisal.__dict__)
        with mock.patch("builtins.__import__", side_effect=guarded):
            values = surprisal.token_surprisal(
                [0, 1, 2], lambda prefix: _log_row(0.2, 0.3, 0.5)
            )
        self.assertEqual(len(values), 2)


class LlamaSpanSurprisalTest(unittest.TestCase):
    def test_missing_model_or_methods_returns_empty(self):
        self.assertEqual(surprisal.llama_span_surprisal(None, "x"), [])
        self.assertEqual(
            surprisal.llama_span_surprisal(types.SimpleNamespace(), "x"), []
        )
        self.assertEqual(surprisal.llama_span_surprisal(object(), "x y"), [])
        self.assertEqual(surprisal.llama_span_surprisal(object(), "   "), [])

    def test_raising_model_never_propagates(self):
        def boom(*args, **kwargs):
            raise RuntimeError("no model")

        tokenize_boom = types.SimpleNamespace(tokenize=boom)
        self.assertEqual(surprisal.llama_span_surprisal(tokenize_boom, "x y"), [])

        eval_boom = types.SimpleNamespace(
            tokenize=lambda data, add_bos=False: [0, 1, 2], eval=boom
        )
        self.assertEqual(surprisal.llama_span_surprisal(eval_boom, "x y"), [])

        no_eval = types.SimpleNamespace(
            tokenize=lambda data, add_bos=False: [0, 1, 2]
        )
        self.assertEqual(surprisal.llama_span_surprisal(no_eval, "x y"), [])

    def test_single_token_or_expired_deadline_returns_empty(self):
        model = types.SimpleNamespace(tokenize=lambda data, add_bos=False: [7])
        self.assertEqual(surprisal.llama_span_surprisal(model, "x"), [])
        model = types.SimpleNamespace(
            tokenize=lambda data, add_bos=False: [0, 1, 2]
        )
        self.assertEqual(
            surprisal.llama_span_surprisal(model, "x y", deadline=Deadline(0)), []
        )

    def test_fake_model_scores_through_the_injected_rows(self):
        class FakeModel(object):
            def __init__(self):
                self.logits = None
                self.reset_calls = 0
                self.prefixes = []

            def tokenize(self, data, add_bos=False):
                return [0, 1, 2]

            def reset(self):
                self.reset_calls += 1

            def eval(self, tokens):
                self.prefixes.append(tuple(tokens))
                self.logits = _log_row(0.2, 0.3, 0.5)

        model = FakeModel()
        values = surprisal.llama_span_surprisal(model, "alpha beta gamma")
        self.assertEqual(len(values), 2)
        self.assertAlmostEqual(values[0], -math.log(0.3), places=6)
        self.assertAlmostEqual(values[1], -math.log(0.5), places=6)
        self.assertGreater(model.reset_calls, 0)
        self.assertEqual(model.prefixes[0], (0,))

    def test_n_tokens_selects_the_last_token_row(self):
        class FakeModel(object):
            def __init__(self):
                self.scores = None
                self.n_tokens = 0

            def tokenize(self, data, add_bos=False):
                return [0, 1, 2]

            def reset(self):
                self.scores = None
                self.n_tokens = 0

            def eval(self, tokens):
                self.n_tokens = len(tokens)
                # Row 0 is the prediction after one token, row 1 after two.
                self.scores = [
                    _log_row(0.2, 0.3, 0.5),
                    _log_row(0.7, 0.2, 0.1),
                ]

        values = surprisal.llama_span_surprisal(FakeModel(), "alpha beta gamma")
        self.assertEqual(len(values), 2)
        self.assertAlmostEqual(values[0], -math.log(0.3), places=6)
        self.assertAlmostEqual(values[1], -math.log(0.1), places=6)

    def test_all_zero_row_falls_back_to_the_structural_score(self):
        class ZeroModel(object):
            def __init__(self):
                self.scores = None

            def tokenize(self, data, add_bos=False):
                return [0, 1, 2]

            def reset(self):
                self.scores = None

            def eval(self, tokens):
                self.scores = [0.0, 0.0, 0.0]

        self.assertEqual(
            surprisal.llama_span_surprisal(ZeroModel(), "alpha beta gamma"), []
        )


# ---------------------------------------------------------------------------
# format_probe: deterministic mutation counterfactual
# ---------------------------------------------------------------------------

class FormatProbeTest(unittest.TestCase):
    def test_payload_is_deterministic_and_complete(self):
        span = _span(path="core.py", name="pack", start=10, end=12)
        text = "if depth <= max_depth:\n    depth = depth + 1\n"
        first = surprisal.format_probe(span, text)
        second = surprisal.format_probe(span, text)
        self.assertEqual(first, second)
        self.assertEqual(
            sorted(first),
            sorted(
                ["path", "name", "start_line", "end_line", "mutation", "concept"]
            ),
        )
        self.assertEqual(first["path"], "core.py")
        self.assertEqual(first["name"], "pack")
        self.assertEqual(first["start_line"], 10)
        self.assertEqual(first["end_line"], 12)

    def test_comparison_flip_records_the_absolute_line(self):
        payload = surprisal.format_probe(
            _span(start=10, end=12), "if depth <= max_depth:\n    depth = 0\n"
        )
        self.assertEqual(
            payload["mutation"], {"before": "<=", "after": "<", "line": 10}
        )

    def test_zero_inside_a_longer_number_never_fires(self):
        payload = surprisal.format_probe(_span(start=4, end=5), "limit = 10\nreturn limit\n")
        self.assertIsNone(payload["mutation"])

    def test_whole_token_zero_is_substituted(self):
        payload = surprisal.format_probe(_span(start=1, end=2), "count = 0\nreturn count\n")
        self.assertEqual(
            payload["mutation"], {"before": "0", "after": "1", "line": 1}
        )

    def test_none_fallback_when_no_candidate_applies(self):
        payload = surprisal.format_probe(
            _span(start=1, end=2), "result = ten\nreturn result\n"
        )
        self.assertIsNone(payload["mutation"])
        self.assertIn("concept", payload)

    def test_shift_operator_never_produces_a_comparison_mutation(self):
        payload = surprisal.format_probe(
            _span(start=1, end=1), "mask = (mask << 1) | flags\n"
        )
        self.assertNotEqual(
            payload["mutation"], {"before": "<", "after": "<=", "line": 1}
        )

    def test_standalone_comparison_still_produces_a_mutation(self):
        payload = surprisal.format_probe(_span(start=1, end=1), "if a < b:\n")
        self.assertEqual(
            payload["mutation"], {"before": "<", "after": "<=", "line": 1}
        )


# ---------------------------------------------------------------------------
# Question bank + api.start wiring
# ---------------------------------------------------------------------------

_CORE = '''"""Bit packing helpers."""


def pack_bits(mask, flags):
    while True:
        try:
            mask = (mask << 1) | flags
        except Exception:
            return mask
        if mask > 4096:
            continue
        if mask & 3:
            break
    return mask


def unpack_bits(mask):
    return [(mask >> shift) & 1 for shift in range(8)]
'''


class BuildBankProbeTest(unittest.TestCase):
    def test_probes_are_emitted_with_resolvable_anchors(self):
        folder = _repo()
        self.addCleanup(shutil.rmtree, folder, True)
        _commit(
            folder,
            "Add bit packing core",
            {"README.md": "Demo project.\n", "core.py": _CORE},
        )
        session = _session_for(folder)
        by_template = {}
        for candidate in session.question_bank:
            by_template.setdefault(candidate.template_id, []).append(candidate)

        for template_id in ("surprisal_probe", "mutation_probe", "commit_probe"):
            self.assertIn(template_id, by_template, template_id)
            for candidate in by_template[template_id]:
                self.assertTrue(candidate.quirk, candidate.id)
                self.assertTrue(candidate.answer_key, candidate.id)
                session.store.resolve(candidate.anchor)

        mutation = by_template["mutation_probe"][0]
        self.assertIn("became", mutation.question)
        self.assertIn("would change", mutation.question)
        surprisal_question = by_template["surprisal_probe"][0]
        self.assertIn("something unusual", surprisal_question.question)

    def test_second_build_of_the_same_repo_is_identical(self):
        folder = _repo()
        self.addCleanup(shutil.rmtree, folder, True)
        _commit(
            folder,
            "Add bit packing core",
            {"README.md": "Demo project.\n", "core.py": _CORE},
        )
        first = _session_for(folder)
        second = _session_for(folder)
        self.assertEqual(
            [(c.id, c.question, c.answer_key, c.anchor) for c in first.question_bank],
            [(c.id, c.question, c.answer_key, c.anchor) for c in second.question_bank],
        )


class ApiStartTemplateModeTest(unittest.TestCase):
    def test_start_is_deterministic_and_never_calls_the_model(self):
        with mock.patch.dict(os.environ, {"INTERVIEWER_LLM_BACKEND": "template"}):
            with mock.patch.object(
                surprisal,
                "llama_span_surprisal",
                side_effect=AssertionError("the model must not be called in template mode"),
            ):
                first, _params = m2support.new_session(
                    m2support.candidate("candidate_01")
                )
                second, _params = m2support.new_session(
                    m2support.candidate("candidate_01")
                )

        self.assertIsNone(first._surprisal_model())
        self.assertTrue(first.surprisal_spans, "no project was ranked")
        for ranked in first.surprisal_spans.values():
            for span in ranked:
                self.assertEqual(span.mode, "structural")
                self.assertGreaterEqual(span.score, 0.0)

        self.assertEqual(_snapshot(first.surprisal_spans), _snapshot(second.surprisal_spans))
        self.assertEqual(
            [(c.id, c.question) for c in first.question_bank],
            [(c.id, c.question) for c in second.question_bank],
        )


if __name__ == "__main__":
    unittest.main()
