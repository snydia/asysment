"""Milestone 6 regression tests: the six defects observed on a real Kaggle T4 run.

Each class pins one acceptance point of ``/var/tmp/m6-brief.md`` against the real
candidate bundles, using the same ``start`` parameters the harness produces
(``m2support``).  The tests are deterministic and never touch a GPU, a network
call or the model backend: everything runs through the template path.

Acceptance points
-----------------
a. ``candidate_01`` SQL / relational-database job-fit rows stay ``level: null``
   with job-description evidence only, while ``candidate_03`` still earns a
   level for its ``sqlite3`` work.
b. The four named ``candidate_01`` resume claims verify, every returned code
   span resolves on ``main``, and no unmeasured claim becomes ``contradicted``.
c. The ``selfchat`` question bank and ``language_file`` pick ``store.py`` or
   ``cli.py``, never the demoted ``demo.py``.
d. A placeholder answer on an anchored ``selfchat`` turn credits nothing and
   the feedback closes on a sentence boundary.
e. Every non-passing answer gets a concrete follow-up that names the anchored
   path and line range; only a passing answer gets ``follow_up: null``.
f. ``report.heuristics`` keeps the decision-bearing rows and every old constant
   remains reachable through ``constant_value()``.
"""

import json
import os
import re
import types
import unittest
from dataclasses import replace

import m2support
from interviewer.engine.state import TurnRecord
from interviewer.heuristics import CONSTANTS, REGISTRY, chow_thresholds, constant_value
from interviewer.report.jobfit import job_fit

ROOT = m2support.ROOT
PLACEHOLDER = "Placeholder answer 1. Replace this with what the candidate said."
SENTENCE_END = re.compile(r"[.!?][\"')\]]?$")
DANGLING_TAIL = re.compile(
    r"\b(?:the|a|an|and|or|of|to|in|with|that|which|because|so|but|for|on|at|by)$",
    re.IGNORECASE,
)

FOUR_CLAIMS = (
    "Notes are stored in an append-only file with one JSON object per line",
    "added a Markdown export.",
    "Built a 2D canvas game in plain JavaScript with no libraries",
    "Used a fixed timestep of 1/60 second and a seeded random number generator",
)
EXPECTED_CLAIM_PATHS = {
    FOUR_CLAIMS[0]: "selfchat/store.py",
    FOUR_CLAIMS[1]: "selfchat/export.py",
    FOUR_CLAIMS[2]: "index.html",
    FOUR_CLAIMS[3]: "src/config.js",
}

# A concrete passing answer for the first anchored ``selfchat/store.py`` question.
PASSING_ANSWER = (
    "The store keeps every note as one line; _lines reads the lines and "
    "default_path returns the note path."
)


def script_turns():
    path = os.path.join(ROOT, "tests", "scripts", "ten_questions.json")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)["turns"]


def fresh_session(name):
    return m2support.new_session(m2support.candidate(name))[0]


def run_script(session, answers=None):
    """Drive the ten-question script; ``answers`` overrides the scripted text."""
    turns = script_turns()
    for index, turn in enumerate(turns):
        suggestion = session.suggest()
        if suggestion.get("question") is None:
            break
        session.asked(suggestion["question"])
        answer = turn["answer"] if answers is None else answers[index]
        session.record(answer)


def claims(session):
    return [claim for project in session.projects for claim in project.claims]


def claim_starting(session, prefix):
    matches = [claim for claim in claims(session) if claim.text.startswith(prefix)]
    assert len(matches) == 1, (prefix, [claim.text for claim in matches])
    return matches[0]


def project_named(session, name):
    matches = [project for project in session.projects if project.name == name]
    assert len(matches) == 1, name
    return matches[0]


def evidence_types(row):
    return [entry.get("type") for entry in row.get("evidence") or ()]


class JobFitSubstantiationTest(unittest.TestCase):
    """Acceptance point (a): a level needs the requirement's own evidence."""

    def test_candidate_01_sql_rows_are_null_after_a_full_interview(self):
        session = fresh_session("candidate_01")
        run_script(session)
        report = session.report()

        rows = [
            row
            for row in report["job_fit"]
            if row["requirement"].startswith(
                ("SQL:", "Experience with a relational database")
            )
        ]
        self.assertEqual(len(rows), 2, [row["requirement"] for row in report["job_fit"]])
        for row in rows:
            self.assertIsNone(row["level"], row["requirement"])
            self.assertEqual(evidence_types(row), ["job_description"], row)
            for entry in row["evidence"]:
                self.assertTrue(entry.get("quote", "").strip(), row)

        # The incompatible requirement is never attached to a candidate_01 turn.
        sql_ids = {
            requirement.id
            for requirement in session.requirements
            if requirement.text.startswith(
                ("SQL:", "Experience with a relational database")
            )
        }
        self.assertEqual(len(sql_ids), 2)
        for turn in session.turns:
            self.assertFalse(
                sql_ids.intersection(getattr(turn, "requirement_ids", ()) or ()),
                (turn.turn, list(getattr(turn, "requirement_ids", ()) or ())),
            )

    def test_sql_prose_without_a_sql_anchor_cannot_raise_a_level(self):
        # Adversarial: the candidate talks about SQL on every turn, but no
        # candidate_01 repository uses SQL, so the requirement still cannot be
        # attached or substantiated by the anchored code.
        session = fresh_session("candidate_01")
        sql_prose = (
            "I used SQL and PostgreSQL with relational database joins "
            "and SELECT queries every day."
        )
        run_script(session, [sql_prose] * 10)
        for row in session.report()["job_fit"]:
            if row["requirement"].startswith(
                ("SQL:", "Experience with a relational database")
            ):
                self.assertIsNone(row["level"], row["requirement"])
                self.assertEqual(evidence_types(row), ["job_description"], row)

    def test_attached_turn_without_sql_evidence_cannot_award_a_sql_level(self):
        # The exact T4 mechanism: the question bank attached the SQL requirement
        # to a storage turn and job_fit trusted the attachment.  The turn is
        # graded at level 2 and its anchor resolves, but neither the answer quote
        # nor the anchored text proves SQL, so the row must stay null.
        turn = TurnRecord(
            turn=1,
            question="Why is `selfchat/store.py` built this way?",
            area="understanding",
            project="selfchat",
            target_level=2,
            answer="The store keeps every note as one line and rebuilds the index.",
            answer_key=("line",),
            anchor={
                "type": "code",
                "repo": "selfchat",
                "path": "selfchat/store.py",
                "start_line": 1,
                "end_line": 20,
            },
            requirement_ids=("r1",),
        )
        turn = replace(
            turn,
            grade={
                "level_shown": 2,
                "target_level": 2,
                "quotes": [turn.answer],
            },
        )
        requirement = types.SimpleNamespace(
            id="r1",
            text="SQL: you can write queries with joins.",
            jd_quote="- SQL: you can write queries with joins.",
        )
        state = types.SimpleNamespace(turns=[turn], store=None, projects=[])
        rows = job_fit([requirement], state, facts={})
        self.assertEqual(len(rows), 1)
        self.assertIsNone(rows[0]["level"], rows[0])
        self.assertEqual(evidence_types(rows[0]), ["job_description"], rows[0])

    def test_candidate_03_sqlite_requirement_is_substantiated(self):
        session = fresh_session("candidate_03")
        run_script(session)
        rows = [
            row
            for row in session.report()["job_fit"]
            if row["requirement"].startswith("SQL:")
        ]
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertIsNotNone(row["level"], row)
        # The brief pins level 2 for the sqlite3 work; before M6 this row was
        # only level 1 because the level came from the attached template type.
        self.assertEqual(row["level"], 2, row)
        self.assertIn("code", evidence_types(row))
        self.assertIn("answer", evidence_types(row))
        code = [entry for entry in row["evidence"] if entry["type"] == "code"]
        self.assertTrue(code)
        self.assertEqual(code[0]["path"], "parceltrack/db.py", code)
        for entry in row["evidence"]:
            session.store.resolve(entry)


class ResumeClaimTest(unittest.TestCase):
    """Acceptance point (b): deep deterministic claim checks and resolving spans."""

    def test_four_named_claims_verify_with_resolving_code_spans(self):
        session = fresh_session("candidate_01")
        for prefix in FOUR_CLAIMS:
            claim = claim_starting(session, prefix)
            self.assertEqual(claim.status, "verified", claim.text)
            code = [item for item in claim.evidence if item.kind == "code"]
            self.assertTrue(code, claim.text)
            paths = [item.path for item in code]
            self.assertIn(EXPECTED_CLAIM_PATHS[prefix], paths, claim.text)
            for item in code:
                # Resolving through the session store proves the range fits on main.
                session.store.resolve(item.to_json())

    def test_every_verified_candidate_01_span_resolves_on_main(self):
        session = fresh_session("candidate_01")
        for claim in claims(session):
            if claim.status != "verified":
                continue
            for item in claim.evidence:
                if item.kind == "code":
                    session.store.resolve(item.to_json())

    def test_unmeasured_claims_are_not_contradicted(self):
        session = fresh_session("candidate_04")
        for prefix in (
            "Added a Redis caching layer for list and search requests",
            "Secured every endpoint with JWT authentication",
            "Packaged with Docker and deployed on Kubernetes",
        ):
            claim = claim_starting(session, prefix)
            self.assertNotEqual(claim.status, "contradicted", claim.text)
        self.assertEqual(
            claim_starting(session, "Packaged with Docker and deployed on Kubernetes").status,
            "unverifiable",
        )

        session = fresh_session("candidate_06")
        benchmark = claim_starting(session, "Benchmarked at 3.6 million reads/sec")
        self.assertNotEqual(benchmark.status, "contradicted", benchmark.text)
        self.assertEqual(benchmark.status, "unverifiable", benchmark.text)
        coverage = claim_starting(session, "100% unit test coverage")
        self.assertNotEqual(coverage.status, "contradicted", coverage.text)
        self.assertEqual(coverage.status, "unverifiable", coverage.text)

    def test_no_candidate_has_a_contradicted_claim(self):
        for name in (
            "candidate_01",
            "candidate_02",
            "candidate_03",
            "candidate_04",
            "candidate_05",
            "candidate_06",
        ):
            session = fresh_session(name)
            for claim in claims(session):
                self.assertNotEqual(
                    claim.status, "contradicted", (name, claim.text)
                )


class CoreFileRankingTest(unittest.TestCase):
    """Acceptance point (c): core modules beat the demoted ``demo.py``."""

    CORE = {"selfchat/store.py", "selfchat/cli.py"}

    def test_first_code_question_targets_a_selfchat_core_module(self):
        session = fresh_session("candidate_01")
        paths = []
        for _ in range(6):
            suggestion = session.suggest()
            question = suggestion.get("question")
            if question is None:
                break
            paths.extend(
                entry["path"]
                for entry in suggestion.get("evidence") or ()
                if entry.get("type") == "code"
            )
            session.asked(question)
            session.record("A short answer.")
            if paths:
                break
        self.assertTrue(paths)
        self.assertIn(paths[0], self.CORE, paths)
        self.assertNotEqual(paths[0], "demo.py")
        self.assertNotIn("demo.py", paths, paths)

    def test_language_file_uses_the_same_ranking(self):
        session = fresh_session("candidate_01")
        facts = project_named(session, "selfchat").facts_map or {}
        language_file = facts.get("language_file") or {}
        self.assertIn(language_file.get("python"), self.CORE, language_file)
        self.assertNotEqual(language_file.get("python"), "demo.py")
        ranked = facts.get("ranked_files") or []
        self.assertTrue(ranked)
        self.assertNotEqual(ranked[0], "demo.py", ranked[:5])


class PlaceholderFeedbackTest(unittest.TestCase):
    """Acceptance points (d) and (e): span gate, sentence endings, follow-ups."""

    def _anchored_turn(self):
        session = fresh_session("candidate_01")
        suggestion = session.suggest()
        self.assertIsNotNone(suggestion.get("question"))
        session.asked(suggestion["question"])
        turn = session.turns[-1]
        self.assertIsNotNone(turn.anchor)
        self.assertEqual(turn.anchor.get("type"), "code")
        self.assertTrue(turn.anchor["path"].startswith("selfchat/"), turn.anchor)
        return session, suggestion, turn

    def test_placeholder_answer_credits_nothing(self):
        session, _suggestion, turn = self._anchored_turn()
        feedback = session.record(PLACEHOLDER)
        grade = session.turns[-1].grade
        self.assertEqual(grade["matched_keys"], 0, grade)
        self.assertEqual(grade["matched_key_points"], [], grade)
        self.assertEqual(grade["level_shown"], 0, grade)
        self.assertEqual(feedback["matched_key_points"], [])
        self.assertNotEqual(grade["outcome"], "pass")

    def test_placeholder_variants_also_credit_nothing(self):
        for placeholder in (
            "lorem ipsum dolor sit amet",
            "<answer>",
            "xxx xxx xxx",
            "replace this with what the candidate said",
        ):
            with self.subTest(placeholder=placeholder):
                session, _suggestion, _turn = self._anchored_turn()
                feedback = session.record(placeholder)
                grade = session.turns[-1].grade
                self.assertEqual(grade["matched_keys"], 0, (placeholder, grade))
                self.assertEqual(grade["matched_key_points"], [], placeholder)
                self.assertEqual(grade["level_shown"], 0, placeholder)
                self.assertEqual(feedback["matched_key_points"], [], placeholder)

    def test_feedback_closes_on_a_sentence_boundary(self):
        session, _suggestion, _turn = self._anchored_turn()
        feedback = session.record(PLACEHOLDER)
        for field in ("assessment", "follow_up"):
            text = feedback.get(field) or ""
            self.assertTrue(text, field)
            self.assertRegex(text, SENTENCE_END, field)
            self.assertNotRegex(text, DANGLING_TAIL, (field, text))
            self.assertFalse(text.endswith((" The", " the")), (field, text))

    def test_follow_up_names_the_anchor_path_and_line_range(self):
        session, suggestion, turn = self._anchored_turn()
        feedback = session.record(PLACEHOLDER)
        follow_up = feedback.get("follow_up")
        self.assertTrue(follow_up, feedback)
        path = turn.anchor["path"]
        start = turn.anchor["start_line"]
        end = turn.anchor["end_line"]
        expected_range = "lines %d-%d" % (start, end)
        self.assertIn(path, follow_up)
        self.assertIn(expected_range, follow_up)
        # The suggestion the interviewer actually asked about is the same anchor.
        code = [entry for entry in suggestion["evidence"] if entry["type"] == "code"]
        self.assertTrue(code)
        self.assertEqual(code[0]["path"], path)

    def test_empty_and_vague_answers_also_get_an_anchored_follow_up(self):
        for answer in ("", "   ", "I do not remember."):
            with self.subTest(answer=answer):
                session, _suggestion, turn = self._anchored_turn()
                feedback = session.record(answer)
                follow_up = feedback.get("follow_up")
                self.assertTrue(follow_up, (answer, feedback))
                self.assertIn(turn.anchor["path"], follow_up)
                self.assertIn(
                    "lines %d-%d" % (turn.anchor["start_line"], turn.anchor["end_line"]),
                    follow_up,
                )

    def test_follow_up_is_null_only_for_a_passing_answer(self):
        session, _suggestion, _turn = self._anchored_turn()
        passing = session.record(PASSING_ANSWER)
        self.assertEqual(session.turns[-1].grade["outcome"], "pass")
        self.assertIsNone(passing["follow_up"], passing)

        session, _suggestion, _turn = self._anchored_turn()
        failing = session.record(PLACEHOLDER)
        self.assertNotEqual(session.turns[-1].grade["outcome"], "pass")
        self.assertIsNotNone(failing["follow_up"], failing)


class ReportHeuristicsTest(unittest.TestCase):
    """Acceptance point (f): a compact decision-bearing table and intact constants."""

    def test_rows_are_small_and_keep_the_decision_bearing_entries(self):
        session = fresh_session("candidate_01")
        rows = session.report()["heuristics"]
        self.assertLessEqual(len(rows), 25, len(rows))

        names = {row["name"] for row in rows}
        for heuristic in REGISTRY:
            if heuristic.key == "posterior_author_<project>":
                continue
            self.assertIn(heuristic.name, names, heuristic.key)
        for name in (
            "Rank ownership author",
            "Rank ownership inconclusive",
            "Rank ownership not author",
        ):
            self.assertIn(name, names)

        keys = {row.get("key") for row in rows}
        self.assertIn("posterior_author_selfchat", keys)
        self.assertIn("posterior_author_Tlawng Raft", keys)

        for row in rows:
            self.assertTrue(str(row.get("name") or "").strip(), row)
            self.assertIsNotNone(row.get("raw_value"), row)
            for field in ("threshold", "verdict", "source"):
                value = row.get(field)
                self.assertIsNotNone(value, (field, row))
                if isinstance(value, str):
                    self.assertTrue(value.strip(), (field, row))

    def test_constant_value_still_returns_every_old_constant(self):
        for heuristic in CONSTANTS:
            self.assertEqual(
                constant_value(heuristic.key), heuristic.threshold, heuristic.key
            )
        low, high = chow_thresholds()
        self.assertAlmostEqual(low, 0.1)
        self.assertAlmostEqual(high, 2.0 / 3.0)
        for key, value in (
            ("verdict_high", high),
            ("verdict_low", low),
            ("loss_false_accusation", 10.0),
            ("loss_missed_cheater", 3.0),
            ("loss_abstain_author", 1.0),
            ("loss_abstain_not_author", 1.0),
            ("notes_unclear_cap", 40),
            ("answer_key_min_tokens", 3),
            ("rank_ownership_author", 2),
            ("rank_ownership_inconclusive", 1),
            ("rank_ownership_not_author", 0),
        ):
            self.assertEqual(constant_value(key), value, key)
        self.assertIsNone(constant_value("no_such_constant"))


class SevenMethodsRegressionTest(unittest.TestCase):
    """One regression test per protocol method, all on the changed M6 behavior."""

    def test_start_exposes_ranked_language_files(self):
        session = fresh_session("candidate_01")
        self.assertIn("projects", session.brief)
        self.assertTrue(session.brief["projects"])
        facts = project_named(session, "selfchat").facts_map or {}
        self.assertNotEqual((facts.get("language_file") or {}).get("python"), "demo.py")

    def test_suggest_returns_a_resolving_core_anchor(self):
        session = fresh_session("candidate_01")
        suggestion = session.suggest()
        self.assertIsInstance(suggestion["question"], str)
        code = [entry for entry in suggestion["evidence"] if entry["type"] == "code"]
        self.assertTrue(code)
        self.assertNotIn("demo.py", [entry["path"] for entry in code])
        for entry in suggestion["evidence"]:
            session.store.resolve(entry)

    def test_asked_keeps_the_core_anchor_and_answer_key(self):
        session = fresh_session("candidate_01")
        suggestion = session.suggest()
        session.asked(suggestion["question"])
        turn = session.turns[-1]
        self.assertEqual(turn.question, suggestion["question"])
        self.assertEqual(turn.anchor["path"], "selfchat/store.py")
        self.assertTrue(turn.answer_key)

    def test_record_gates_a_placeholder_answer(self):
        session = fresh_session("candidate_01")
        suggestion = session.suggest()
        session.asked(suggestion["question"])
        feedback = session.record(PLACEHOLDER)
        self.assertEqual(feedback["matched_key_points"], [])
        self.assertEqual(session.turns[-1].grade["level_shown"], 0)
        self.assertTrue(feedback["follow_up"])

    def test_notes_stay_concise(self):
        session = fresh_session("candidate_01")
        notes = session.notes()
        self.assertEqual(set(notes), {"verified", "contradicted", "unclear"})
        self.assertLessEqual(len(notes["verified"]), constant_value("notes_claim_cap"))
        self.assertLessEqual(len(notes["unclear"]), constant_value("notes_unclear_cap"))
        for group in notes.values():
            for entry in group:
                self.assertTrue(str(entry.get("text") or "").strip(), entry)

    def test_report_has_null_sql_fit_and_compact_heuristics(self):
        session = fresh_session("candidate_01")
        report = session.report()
        self.assertEqual(report["verdict"], "Inconclusive")
        self.assertLessEqual(len(report["heuristics"]), 25)
        for row in report["job_fit"]:
            if row["requirement"].startswith("SQL:"):
                self.assertIsNone(row["level"], row)

    def test_rank_is_deterministic(self):
        session = fresh_session("candidate_01")
        reports = [
            {"candidate": "b", "report": {"verdict": "Inconclusive", "job_fit": []}},
            {"candidate": "a", "report": {"verdict": "Inconclusive", "job_fit": []}},
        ]
        first = session.rank("job description", reports)
        second = session.rank("job description", reports)
        self.assertEqual(
            [entry["candidate"] for entry in first["ranking"]], ["a", "b"]
        )
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
