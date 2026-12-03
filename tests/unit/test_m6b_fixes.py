"""Regression tests for the seven M6B defects.

Each class pins one concrete bug fixed in this change set, using the real
candidate bundles through ``m2support`` (the same ``start`` parameters the
harness produces) or a small deterministic fake.  Nothing here touches a GPU,
a network call or the model backend: the template path is the reference.
"""

import importlib.util
import os
import types
import unittest

import m2support
from interviewer.analysis.centrality import is_demoted
from interviewer.analysis.gitrepo import GitRepo
from interviewer.engine import grader
from interviewer.report import requirement_evidence as rev
from interviewer.util.text import clamp_sentences, complete_sentences

CANDIDATE_01 = m2support.candidate("candidate_01")
PLACEHOLDER = "Placeholder answer 1. Replace this with what the candidate said."
SENTENCE_END = (".", "!", "?")


def t4_module():
    path = os.path.join(m2support.ROOT, "scripts", "t4_smoke_gate.py")
    spec = importlib.util.spec_from_file_location("t4_smoke_gate_m6b", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeLLM(object):
    """A one-shot model that returns ``model`` for every generate call."""

    def __init__(self, model):
        self.model = model
        self.calls = 0

    def generate(self, kind, payload, deadline=None):
        self.calls += 1
        return self.model


def grade_turn(answer, answer_key, target_level=2):
    return types.SimpleNamespace(
        answer=answer,
        answer_key=tuple(answer_key),
        target_level=target_level,
        question="q",
        project="selfchat",
        area="understanding",
        anchor=None,
        requirement_ids=(),
    )


def evidence_kinds(items):
    kinds = []
    for item in items or ():
        if isinstance(item, dict):
            kinds.append(item.get("type"))
    return kinds


def requirement(text):
    return types.SimpleNamespace(id="r1", text=text, jd_quote=text)


# -- 1. T4 prefix reuse is behavioural (argmax), not a fixed tolerance ----------


class _DriftingKvModel(object):
    """A tiny model whose full and incremental logits drift but share an argmax.

    The first ``eval`` after a reset is the full-sequence prefill and returns
    ``full`` logits; every later ``eval`` (the cached continuation) returns
    ``incremental`` logits.  ``_reset_state`` is what separates the two paths.
    """

    def __init__(self, full, incremental):
        self.full = list(full)
        self.incremental = list(incremental)
        self.since_reset = 0

    def tokenize(self, data):
        return list(data)

    def reset(self):
        self.since_reset = 0

    def set_seed(self, seed):
        pass

    def eval(self, tokens):
        row = self.full if self.since_reset == 0 else self.incremental
        self.since_reset += 1
        self.scores = [list(row)]

    def create_completion(self, prompt, **kwargs):
        return {"choices": [{"text": "ready"}]}


class T4PrefixReuseTest(unittest.TestCase):
    def setUp(self):
        self.module = t4_module()
        self.prefix = "the quick brown fox jumps over the lazy dog " * 2
        self.suffix = self.module._PROMPT_SUFFIX

    def test_greedy_argmax_equivalence_survives_logit_drift(self):
        # Full [0.1, 9.0, 0.2] and incremental [3.2, 8.0, 1.7] both emit token 1
        # though the per-logit drift (3.1) is far past the old 0.5 tolerance.
        self.assertIs(
            self.module._verify_next_token([0.1, 9.0, 0.2], [3.2, 8.0, 1.7]),
            True,
        )

    def test_argmax_mismatch_and_length_mismatch_are_false(self):
        verify = self.module._verify_next_token
        self.assertIs(verify([0.1, 9.0, 0.2], [9.0, 0.1, 0.2]), False)
        self.assertIs(verify([0.1, 0.2], [0.1, 0.2, 0.3]), False)

    def test_missing_or_all_zero_rows_are_none(self):
        verify = self.module._verify_next_token
        self.assertIsNone(verify(None, [0.1, 0.2, 0.3]))
        self.assertIsNone(verify([0.1, 0.2, 0.3], None))
        self.assertIsNone(verify([], [0.1, 0.2, 0.3]))
        self.assertIsNone(verify([0.0, 0.0, 0.0], [0.1, 0.2, 0.3]))
        self.assertIsNone(verify([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]))

    def test_drifting_incremental_logits_still_verify_prefix_reuse(self):
        model = _DriftingKvModel([0.1, 9.0, 0.2], [3.2, 8.0, 1.7])
        reuse = self.module._measure_kv_reuse(model, self.prefix, self.suffix)
        self.assertIsNotNone(reuse)
        self.assertIs(reuse["verified"], True)
        self.assertIsNotNone(reuse["ratio"])

        model = _DriftingKvModel([0.1, 9.0, 0.2], [3.2, 8.0, 1.7])
        values = self.module._measure_model(model, self.prefix, self.suffix)
        self.assertIs(values["reuse_verified"], True)
        self.assertIsNotNone(values["prefix_reuse_ratio"])


# -- 2. Grader rejects hallucinated feedback -----------------------------------


class GraderRationaleTest(unittest.TestCase):
    def test_placeholder_answer_rejects_model_credit_claim(self):
        turn = grade_turn(
            "Placeholder answer 2/3", ("code", "test_say_then_log")
        )
        model = {
            "rationale": (
                "The answer mentions two key points: 'code' and "
                "'test_say_then_log'. The answer included all key points."
            )
        }
        result = grader.grade(turn, None, FakeLLM(model))
        self.assertEqual(result["matched_keys"], 0)
        self.assertEqual(result["level_shown"], 0)

        template = grader.template_grade(turn, turn.answer)
        rationale = result["rationale"]
        # The span gate is the source of truth: the fabricated claim is replaced
        # by the deterministic placeholder sentence, which names no key.
        self.assertEqual(rationale, template["rationale"])
        # It never repeats the model's credit claim or its key names.  The
        # deterministic sentence only uses the generic phrase "code key point".
        self.assertNotIn("test_say_then_log", rationale.casefold())
        self.assertNotIn("'code'", rationale.casefold())
        self.assertNotIn("mentions two key points", rationale.casefold())
        self.assertNotIn("included all key points", rationale.casefold())
        self.assertIn("The answer looked like a placeholder", rationale)

    def test_model_naming_an_uncredited_key_falls_back_to_template(self):
        answer = "I added test_say_then_log to the suite today."
        turn = grade_turn(answer, ("code", "test_say_then_log"))
        template = grader.template_grade(turn, answer)
        self.assertEqual(template["matched_keys"], 1)
        model = {
            "rationale": "The answer mentions code and explains the test helper well."
        }
        result = grader.grade(turn, None, FakeLLM(model))
        self.assertEqual(result["matched_keys"], 1)
        # "code" was not credited, so the model rationale is discarded.
        self.assertEqual(result["rationale"], template["rationale"])
        self.assertNotIn("explains the test helper", result["rationale"])


# -- 3. Commit walkthrough ignores the newest junk commit ----------------------


class CommitQuestionRankingTest(unittest.TestCase):
    def test_commit_walkthrough_skips_demo_packaging_commit(self):
        session, _params = m2support.new_session(CANDIDATE_01)
        candidates = [
            candidate
            for candidate in session.question_bank
            if candidate.template_id == "commit_walkthrough"
            and candidate.project == "selfchat"
        ]
        self.assertEqual(len(candidates), 1, [c.template_id for c in session.question_bank])
        picked = candidates[0]

        # Never the newest "demo.py, pyproject.toml, longer README" commit.
        self.assertNotIn("demo.py", picked.question)
        self.assertNotIn("pyproject.toml", picked.question)
        self.assertNotIn("longer README", picked.question)
        keys = [str(key).casefold() for key in picked.answer_key]
        self.assertTrue(keys, picked.answer_key)
        for forbidden in ("demo", "readme", "pyproject", "toml"):
            self.assertFalse(
                any(forbidden in key for key in keys),
                (forbidden, picked.answer_key),
            )

        # The anchor is a core-code commit that touches a non-demoted source file.
        anchor = picked.anchor
        self.assertIsNotNone(anchor)
        self.assertEqual(anchor.get("type"), "commit")
        self.assertEqual(anchor.get("repo"), "selfchat")
        path = m2support.clone_repo(CANDIDATE_01, "selfchat")
        git = GitRepo(path)
        commits = {commit.sha: commit for commit in git.commits()}
        self.assertIn(anchor["commit"], commits)
        junk = [
            commit.sha
            for commit in commits.values()
            if "demo.py, pyproject.toml" in getattr(commit, "subject", "")
        ]
        self.assertEqual(len(junk), 1, "expected the junk commit in selfchat history")
        self.assertNotEqual(anchor["commit"], junk[0])

        changes = git.numstat().get(anchor["commit"]) or []
        core = [
            change[0]
            for change in changes
            if change and isinstance(change[0], str)
            and change[0].lower().endswith((".py", ".js", ".ts"))
            and not is_demoted(change[0])
        ]
        self.assertTrue(core, (anchor["commit"], changes))


# -- 4. Rationales are clamped on sentence boundaries --------------------------


class SentenceClampTest(unittest.TestCase):
    FRAGMENT = (
        "The answer mentions two key points but never names any substantive"
    )
    FALLBACK = "No code key point matched the answer."

    def test_mid_sentence_fragment_returns_the_fallback(self):
        self.assertEqual(
            clamp_sentences(self.FRAGMENT, 25, fallback=self.FALLBACK),
            self.FALLBACK,
        )
        # Without a fallback, no fabricated period is invented.
        self.assertEqual(clamp_sentences(self.FRAGMENT, 25), "")

    def test_complete_sentences_closes_an_unterminated_sentence(self):
        result = complete_sentences("The answer mentions two key points")
        self.assertTrue(result.endswith("."), result)
        self.assertEqual(result, "The answer mentions two key points.")

    def test_placeholder_feedback_has_no_truncated_fragment(self):
        turn = grade_turn(PLACEHOLDER, ("code", "test_say_then_log"))
        # A model rationale cut inside the sentence must not be closed with a
        # fabricated full stop by the merge path.
        model = {
            "rationale": (
                "The answer mentions two key points but never names any substantive"
            )
        }
        result = grader.grade(turn, None, FakeLLM(model))
        template = grader.template_grade(turn, turn.answer)
        rationale = result["rationale"]
        self.assertEqual(rationale, template["rationale"])
        self.assertFalse(rationale.endswith("any substantive."), rationale)
        self.assertNotIn("any substantive.", rationale)
        self.assertTrue(rationale.endswith(SENTENCE_END), rationale)
        self.assertIn("The answer looked like a placeholder", rationale)


# -- 5. Notes label code-verified claims awaiting explanation -------------------


class NotesWordingTest(unittest.TestCase):
    CLAIM_PREFIX = (
        "Notes are stored in an append-only file with one JSON object per line"
    )
    PREFIX = "Code-verified, awaiting candidate explanation: "

    def _claim_text(self, notes):
        for item in notes["verified"]:
            text = item.get("text", "")
            if text.startswith(self.CLAIM_PREFIX):
                return text, item
        return None, None

    def test_before_any_answer_code_claims_stay_verified(self):
        session, _params = m2support.new_session(CANDIDATE_01)
        notes = session.notes()
        text, item = self._claim_text(notes)
        self.assertIsNotNone(text, [entry.get("text") for entry in notes["verified"]])
        self.assertIn("code", evidence_kinds(item.get("evidence")))
        self.assertFalse(
            any(entry.get("text", "").startswith(self.PREFIX) for entry in notes["verified"])
        )

    def test_placeholder_answer_labels_code_claims_in_unclear(self):
        session, _params = m2support.new_session(CANDIDATE_01)
        before_text, before_item = self._claim_text(session.notes())
        self.assertIsNotNone(before_text)

        suggestion = session.suggest()
        self.assertIsNotNone(suggestion.get("question"))
        session.asked(suggestion["question"])
        session.record(PLACEHOLDER)

        notes = session.notes()
        moved = [
            entry
            for entry in notes["unclear"]
            if entry.get("text", "").startswith(self.PREFIX + self.CLAIM_PREFIX)
        ]
        self.assertEqual(len(moved), 1, [e.get("text") for e in notes["unclear"]])
        moved_item = moved[0]
        self.assertEqual(moved_item["text"], self.PREFIX + before_text)
        # The code evidence travels with the labelled claim.
        self.assertIn("code", evidence_kinds(moved_item.get("evidence")))
        self.assertEqual(
            evidence_kinds(moved_item.get("evidence")),
            evidence_kinds(before_item.get("evidence")),
        )
        # It is no longer reported as plain verified.
        self.assertFalse(
            any(entry.get("text") == before_text for entry in notes["verified"])
        )


# -- 6. Inconclusive reports still explain themselves with resolving evidence --


class InconclusiveEvidenceTest(unittest.TestCase):
    def _assert_resolves(self, session, items):
        self.assertTrue(items, "Inconclusive evidence must not be empty")
        for item in items:
            session.store.resolve(item)

    def test_zero_turn_report_has_resolvable_repo_evidence(self):
        session, _params = m2support.new_session(CANDIDATE_01)
        report = session.report()
        self.assertEqual(report["verdict"], "Inconclusive")
        self._assert_resolves(session, report["evidence"])
        self.assertIn("code", evidence_kinds(report["evidence"]))
        self.assertTrue(report["projects"])
        for project in report["projects"]:
            self.assertEqual(project["verdict"], "Inconclusive")
            self._assert_resolves(session, project.get("evidence"))

    def test_one_recorded_answer_keeps_evidence_resolvable(self):
        session, _params = m2support.new_session(CANDIDATE_01)
        suggestion = session.suggest()
        self.assertIsNotNone(suggestion.get("question"))
        session.asked(suggestion["question"])
        session.record("I worked on this project and the code.")

        report = session.report()
        self.assertEqual(report["verdict"], "Inconclusive")
        self._assert_resolves(session, report["evidence"])
        kinds = evidence_kinds(report["evidence"])
        self.assertIn("code", kinds)
        self.assertIn("answer", kinds)
        for project in report["projects"]:
            self.assertEqual(project["verdict"], "Inconclusive")
            self._assert_resolves(session, project.get("evidence"))


# -- 7. Linux job-fit rule -----------------------------------------------------


class LinuxJobFitRuleTest(unittest.TestCase):
    def test_rule_for_and_explanation(self):
        for text in ("Linux systems programming", "POSIX and systemd", "Linux kernel"):
            with self.subTest(text=text):
                req = requirement(text)
                self.assertEqual(rev.rule_for(req).tag, "linux")
                self.assertIn("Linux", rev.explain(req))

    def test_anchor_proofs(self):
        req = requirement("Linux systems programming")
        # A shell script, a Dockerfile and a real OS call prove Linux.
        self.assertTrue(rev.anchor_proves(req, "deploy.sh", ""))
        self.assertTrue(rev.anchor_proves(req, "Dockerfile", ""))
        self.assertTrue(
            rev.anchor_proves(req, "scripts/setup.py", "os.chmod(path, 0o755)")
        )
        # Generic open()/write() storage code is ordinary Python, not Linux.
        storage = (
            "with open(path, 'w') as handle:\n"
            "    handle.write(line)\n"
        )
        self.assertFalse(rev.anchor_proves(req, "selfchat/store.py", storage))


if __name__ == "__main__":
    unittest.main()
