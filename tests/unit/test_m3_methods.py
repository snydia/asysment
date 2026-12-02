"""Milestone 3 protocol-method tests: all seven methods and determinism.

``start``, ``suggest``, ``asked``, ``record``, ``notes``, ``report`` and
``rank`` are exercised against the real candidate bundles.  Two in-process
sessions on the same script must produce byte-identical replies.
"""

import json
import os
import unittest

import m2support
from interviewer.api import Session


def _params(name="candidate_05", mode="copilot"):
    _run_dir, params = m2support.materialize(m2support.candidate(name), mode)
    return params


def _start(session, params, mode="copilot"):
    return session.start(
        params["resume"],
        params["repos"],
        params["job_description"],
        params["build_results"],
        mode,
    )


def _load_script():
    with open(os.path.join(m2support.ROOT, "tests", "scripts", "ten_questions.json"),
              encoding="utf-8") as handle:
        return json.load(handle)["turns"]


def _run_script(session, params, mode, turns):
    replies = [_start(session, params, mode)]
    for turn in turns:
        suggestion = session.suggest()
        replies.append(suggestion)
        if suggestion.get("question") is None:
            break
        session.asked(suggestion["question"])
        replies.append(session.record(turn["answer"]))
        replies.append(session.notes())
    replies.append(session.report())
    return replies


class SevenMethodsTest(unittest.TestCase):
    def test_start_returns_a_brief(self):
        session = Session()
        brief = _start(session, _params("candidate_01"))
        self.assertIn("summary", brief)
        self.assertIn("projects", brief)
        self.assertTrue(brief["projects"])

    def test_start_with_bad_parameters_returns_the_minimal_brief(self):
        session = Session()
        brief = session.start({}, [], {}, [], "copilot")
        self.assertIn("summary", brief)
        self.assertEqual(brief["projects"], [])

    def test_suggest_before_start_is_safe(self):
        reply = Session().suggest()
        self.assertIsNone(reply["question"])
        self.assertEqual(reply["evidence"], [])

    def test_suggest_returns_a_resolvable_question(self):
        session = Session()
        _start(session, _params("candidate_01"))
        reply = session.suggest()
        self.assertIsInstance(reply["question"], str)
        self.assertTrue(reply["question"])
        self.assertIsInstance(reply["reason"], str)
        for entry in reply["evidence"]:
            session.store.resolve(entry)

    def test_asked_records_the_turn(self):
        session = Session()
        _start(session, _params("candidate_01"))
        session.asked("Which files did you write?")
        self.assertEqual(len(session.turns), 1)
        self.assertEqual(session.turns[0].question, "Which files did you write?")
        self.assertEqual(session.turns[0].source, "interviewer")

    def test_record_returns_feedback_with_answer_evidence(self):
        session = Session()
        _start(session, _params("candidate_01"))
        suggestion = session.suggest()
        session.asked(suggestion["question"])
        feedback = session.record("I built the storage layer and the tests.")
        self.assertIn("assessment", feedback)
        self.assertIn("follow_up", feedback)
        for entry in feedback["evidence"]:
            session.store.resolve(entry)
            self.assertEqual(entry["type"], "answer")

    def test_notes_returns_the_three_groups(self):
        session = Session()
        _start(session, _params("candidate_01"))
        result = session.notes()
        self.assertEqual(set(result), {"verified", "contradicted", "unclear"})

    def test_report_has_the_engine_section(self):
        session = Session()
        _start(session, _params("candidate_01"))
        report = session.report()
        self.assertEqual(report["verdict"], "Inconclusive")
        self.assertIn("engine", report)
        for key in ("projects", "coverage", "best_eig", "questions_asked", "early_stop"):
            self.assertIn(key, report["engine"])

    def test_rank_lists_candidates_deterministically(self):
        session = Session()
        _start(session, _params("candidate_01"))
        reports = [{"candidate": "b", "report": {}}, {"candidate": "a", "report": {}}]
        first = session.rank("job description", reports)
        second = session.rank("job description", reports)
        self.assertEqual(
            [entry["candidate"] for entry in first["ranking"]], ["a", "b"]
        )
        self.assertEqual(
            json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True)
        )


class InterviewerQuestionTest(unittest.TestCase):
    def _session(self):
        session = Session()
        _start(session, _params("candidate_01"))
        return session

    def test_custom_question_locks_the_actual_text(self):
        session = self._session()
        project = [p for p in session.projects if p.repo][0]
        text = "How does the parser work in %s?" % project.repo
        session.asked(text)
        turn = session.turns[-1]
        self.assertEqual(turn.question, text)
        self.assertEqual(turn.source, "interviewer")
        self.assertEqual(turn.project, project.name)
        self.assertEqual(turn.area, "understanding")
        self.assertEqual(turn.target_level, 2)

    def test_custom_question_never_borrows_another_projects_anchor(self):
        session = self._session()
        repos = [p for p in session.projects if p.repo]
        self.assertGreaterEqual(len(repos), 2)
        target = repos[1]
        other_repos = {p.repo for p in repos if p.repo != target.repo}
        session.asked("How does the parser work in %s?" % target.repo)
        turn = session.turns[-1]
        self.assertEqual(turn.project, target.name)
        if turn.anchor is not None:
            self.assertIn(turn.anchor.get("repo"), {target.repo})
            self.assertNotIn(turn.anchor.get("repo"), other_repos)

    def test_suggested_question_keeps_the_candidate_metadata(self):
        session = self._session()
        suggestion = session.suggest()
        session.asked(suggestion["question"])
        turn = session.turns[-1]
        self.assertEqual(turn.source, "suggested")
        self.assertEqual(turn.question, suggestion["question"])
        self.assertIsNotNone(turn.anchor)


class DeterminismTest(unittest.TestCase):
    def test_two_in_process_sessions_are_byte_identical(self):
        params = _params("candidate_05", "copilot")
        turns = _load_script()
        first = _run_script(Session(), params, "copilot", turns)
        second = _run_script(Session(), params, "copilot", turns)
        self.assertEqual(
            json.dumps(first, ensure_ascii=False, sort_keys=True),
            json.dumps(second, ensure_ascii=False, sort_keys=True),
        )

    def test_ai_only_two_sessions_are_byte_identical(self):
        params = _params("candidate_05", "ai_only")
        turns = _load_script()
        first = _run_script(Session(), params, "ai_only", turns)
        second = _run_script(Session(), params, "ai_only", turns)
        self.assertEqual(
            json.dumps(first, ensure_ascii=False, sort_keys=True),
            json.dumps(second, ensure_ascii=False, sort_keys=True),
        )


if __name__ == "__main__":
    unittest.main()
