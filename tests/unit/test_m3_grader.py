"""Milestone 3 grader and fairness-gate tests.

The template grader is the reference path: brief or empty answers must never
move authorship, part-level ownership statements must not look like a
whole-project denial, the optional model pass cannot invent credit or talk
away a deterministic contradiction, and every quote is a verbatim substring
of the raw answer.
"""

import unittest

import m2support
import m3help
from interviewer.engine import belief as engine_belief
from interviewer.engine import grader


class _FakeLLM(object):
    def __init__(self, result):
        self.result = result
        self.calls = []

    def generate(self, kind, payload, deadline=None):
        self.calls.append((kind, payload))
        return self.result


def _template(answer, **kwargs):
    turn = m3help.turn(answer, **kwargs)
    return turn, grader.template_grade(turn, answer), turn.answer_key


class EmptyAnswerTest(unittest.TestCase):
    def test_empty_answer_is_a_fail_with_no_authorship_change(self):
        turn = m3help.turn("")
        grade = grader.template_grade(turn, "")
        self.assertEqual(grade["outcome"], engine_belief.FAIL)
        self.assertEqual(grade["level_shown"], 0)
        self.assertEqual(grade["matched_keys"], 0)
        belief = engine_belief.Belief.from_projects([m3help.project()])
        before = belief.authorship_logodds["Alpha"]
        belief.update(grade)
        self.assertEqual(belief.authorship_logodds["Alpha"], before)
        self.assertEqual(belief.level_dist["understanding"], [0.2] * 5)

    def test_record_empty_answer_reports_no_answer_and_keeps_state(self):
        session, _params = m2support.new_session(m2support.fixture("candidate_injection"))
        suggestion = session.suggest()
        session.asked(suggestion["question"])
        before = {
            name: session.belief.posterior(name) for name in session.belief.project_names
        }
        feedback = session.record("")
        self.assertEqual(feedback["assessment"], "No answer was given.")
        self.assertIsInstance(feedback["follow_up"], str)
        self.assertTrue(feedback["follow_up"].strip())
        self.assertEqual(feedback["evidence"], [])
        self.assertEqual(
            {name: session.belief.posterior(name) for name in session.belief.project_names},
            before,
        )
        self.assertEqual(session.interview_state.closed_levels, {})
        self.assertEqual(session.turns[-1].grade["outcome"], engine_belief.FAIL)


class BriefAnswerTest(unittest.TestCase):
    BRIEF = ("I built it.", "yes", "sorry for my english")

    def test_brief_answers_do_not_change_belief_or_add_contradictions(self):
        for answer in self.BRIEF:
            session, _params = m2support.new_session(
                m2support.fixture("candidate_injection")
            )
            suggestion = session.suggest()
            session.asked(suggestion["question"])
            before = {
                name: session.belief.posterior(name)
                for name in session.belief.project_names
            }
            before_levels = {
                area: list(distribution)
                for area, distribution in session.belief.level_dist.items()
            }
            session.record(answer)
            notes = session.notes()
            self.assertEqual(notes["contradicted"], [], answer)
            self.assertEqual(
                {
                    name: session.belief.posterior(name)
                    for name in session.belief.project_names
                },
                before,
                answer,
            )
            self.assertEqual(session.belief.level_dist, before_levels, answer)
            self.assertEqual(session.interview_state.closed_levels, {}, answer)


class DisclosureTest(unittest.TestCase):
    def _grade(self, answer):
        turn = m3help.turn(answer)
        return grader.template_grade(turn, answer)

    def test_whole_project_denial_is_recognised(self):
        for answer in (
            "I did not write any of this project.",
            "This is not my code.",
            "None of this is my code.",
            "I did not author this.",
            "I copied this project from a tutorial.",
            "I did not build this project.",
        ):
            grade = self._grade(answer)
            self.assertEqual(grade["self_disclosure"], "not_author", answer)
            self.assertEqual(grade["consistency"], "contradicts_code", answer)

    def test_partial_ownership_is_not_a_denial(self):
        for answer in (
            "The part I did not write is the deployment script.",
            "I did not write the README.",
            "I did not write any of the tests.",
            "I did not write any of this project, only the frontend.",
            "I did not write this project's backend, but I did write the API.",
            "I did not write the project's database, but I did write the API.",
            "I wrote the storage layer and the tests. The part I did not write is "
            "the deployment script; I read it and changed one path, but the "
            "original author set up the build pipeline.",
        ):
            grade = self._grade(answer)
            self.assertEqual(grade["self_disclosure"], "none", answer)
            self.assertEqual(grade["consistency"], "unsupported", answer)

    def test_disclosure_is_only_applied_to_a_whole_project_sentence(self):
        answer = (
            "I wrote the storage layer. I did not write the README. "
            "I did not write any of this project; it is a tutorial copy."
        )
        grade = self._grade(answer)
        self.assertEqual(grade["self_disclosure"], "not_author")


class ModelMergeClampTest(unittest.TestCase):
    def _merge(self, answer, model, **kwargs):
        turn = m3help.turn(answer, **kwargs)
        template = grader.template_grade(turn, answer)
        key_count = len(grader._key_tokens(turn.answer_key))
        merged = grader._merge(
            model,
            template,
            {"projects": [{"name": "Alpha"}]},
            key_count,
        )
        return template, merged

    def test_model_cannot_inflate_matched_keys(self):
        template, merged = self._merge(
            "The parser validates the schema before every write.",
            {"matched_keys": 99, "level_shown": 4},
            answer_key=("parser", "schema"),
        )
        self.assertEqual(template["matched_keys"], 2)
        self.assertEqual(merged["matched_keys"], 2)

    def test_model_level_is_capped_one_above_the_template(self):
        template, merged = self._merge(
            "The parser validates the schema before every write.",
            {"matched_keys": 2, "level_shown": 4},
            answer_key=("parser", "schema"),
        )
        self.assertLessEqual(merged["level_shown"], template["level_shown"] + 1)
        self.assertLessEqual(merged["level_shown"], 4)

    def test_model_cannot_invent_a_disclosure(self):
        _template, merged = self._merge(
            "The parser validates the schema before every write.",
            {"matched_keys": 0, "self_disclosure": "not_author"},
            answer_key=("parser", "schema"),
        )
        self.assertEqual(merged["self_disclosure"], "none")

    def test_model_cannot_talk_away_a_disclosure(self):
        _template, merged = self._merge(
            "I did not write any of this project.",
            {"matched_keys": 0, "self_disclosure": "none", "consistency": "consistent"},
        )
        self.assertEqual(merged["self_disclosure"], "not_author")
        self.assertEqual(merged["consistency"], "contradicts_code")

    def test_model_cannot_invent_a_contradiction(self):
        template, merged = self._merge(
            "The parser validates the schema before every write.",
            {"matched_keys": 2, "consistency": "contradicts_code"},
            answer_key=("parser", "schema"),
        )
        self.assertEqual(merged["consistency"], template["consistency"])

    def test_model_cannot_re_anchor_project_area_or_target(self):
        template, merged = self._merge(
            "The parser validates the schema before every write.",
            {"project": "Beta", "area": "job_fit", "target_level": 4},
            answer_key=("parser", "schema"),
        )
        self.assertEqual(template["project"], "Alpha")
        self.assertEqual(merged["project"], template["project"])
        self.assertEqual(merged["area"], template["area"])
        self.assertEqual(merged["target_level"], template["target_level"])

    def test_model_matched_keys_are_bounded_by_the_key_count(self):
        _template, merged = self._merge(
            "The parser validates the schema before every write.",
            {"matched_keys": 3},
            answer_key=("parser", "schema"),
        )
        self.assertLessEqual(merged["matched_keys"], 2)


class QuoteTest(unittest.TestCase):
    def test_template_quotes_are_verbatim_substrings(self):
        answer = (
            "First sentence.  The parser validates the schema before every "
            "write.\nA third sentence that is not a key."
        )
        turn = m3help.turn(answer, answer_key=("parser", "schema"))
        grade = grader.template_grade(turn, answer)
        self.assertTrue(grade["quotes"])
        normalized = " ".join(answer.split())
        for quote in grade["quotes"]:
            self.assertIn(" ".join(quote.split()), normalized)

    def test_model_quotes_must_be_verbatim(self):
        answer = "The parser validates the schema before every write."
        turn = m3help.turn(answer, answer_key=("parser", "schema"))
        llm = _FakeLLM(
            {
                "matched_keys": 2,
                "level_shown": 2,
                "consistency": "consistent",
                "self_disclosure": "none",
                "quotes": ["The parser validates the schema", "invented quotation"],
                "rationale": "",
            }
        )
        grade = grader.grade(turn, {"projects": [{"name": "Alpha"}]}, llm)
        self.assertEqual(grade["quotes"], ["The parser validates the schema"])
        normalized = " ".join(answer.split())
        for quote in grade["quotes"]:
            self.assertIn(" ".join(quote.split()), normalized)

    def test_empty_answer_never_calls_the_model(self):
        turn = m3help.turn("")
        llm = _FakeLLM(
            {
                "matched_keys": 4,
                "level_shown": 4,
                "consistency": "consistent",
                "self_disclosure": "none",
                "quotes": [],
                "rationale": "",
            }
        )
        grade = grader.grade(turn, {"projects": [{"name": "Alpha"}]}, llm)
        self.assertEqual(llm.calls, [])
        self.assertEqual(grade["outcome"], engine_belief.FAIL)


if __name__ == "__main__":
    unittest.main()
