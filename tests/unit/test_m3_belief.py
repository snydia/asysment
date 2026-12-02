"""Milestone 3 belief model and expected-information-gain tests.

Covers the declared DESIGN section 5.3 arithmetic: coverage transitions, the
fail-wins outcome map, authorship log-likelihood signs, the fairness gate on
the level distribution, deterministic six-decimal EIG, and the tie-break
ordering.
"""

import math
import unittest
from unittest import mock

import m3help
from interviewer.engine import belief as engine_belief
from interviewer.engine import policy
from interviewer.engine.state import InterviewState
from interviewer.heuristics import constant_value


def _fresh_belief():
    return engine_belief.Belief.from_projects([m3help.project()])


def _outcome_belief():
    return engine_belief.Belief.from_projects([m3help.project()])


class CoverageTransitionTest(unittest.TestCase):
    def _belief(self):
        return engine_belief.Belief.from_projects(
            [m3help.project()], [m3help.requirement("r1"), m3help.requirement("r2")]
        )

    def test_pass_moves_not_discussed_mass_to_covered(self):
        belief = self._belief()
        result = belief.update(
            m3help.grade(level=2, consistency="consistent", matched=2, requirement_ids=("r1",))
        )
        self.assertEqual(result, engine_belief.PASS)
        for before, after in zip((1.0 / 3.0,) * 3, belief.coverage["r1"]):
            self.assertAlmostEqual(before, 1.0 / 3.0)
        self.assertEqual(belief.coverage["r1"][0], 0.0)
        self.assertAlmostEqual(belief.coverage["r1"][1], 1.0 / 3.0)
        self.assertAlmostEqual(belief.coverage["r1"][2], 2.0 / 3.0)

    def test_fail_moves_not_discussed_mass_to_discussed(self):
        belief = self._belief()
        result = belief.update(
            m3help.grade(
                level=0,
                consistency="unsupported",
                matched=0,
                requirement_ids=("r1",),
            )
        )
        self.assertEqual(result, engine_belief.FAIL)
        self.assertEqual(belief.coverage["r1"][0], 0.0)
        self.assertAlmostEqual(belief.coverage["r1"][1], 2.0 / 3.0)
        self.assertAlmostEqual(belief.coverage["r1"][2], 1.0 / 3.0)

    def test_partial_uses_the_same_transition_as_fail(self):
        failed = self._belief()
        partial = self._belief()
        failed.update(
            m3help.grade(
                level=0, consistency="unsupported", matched=0, requirement_ids=("r1",)
            )
        )
        partial.update(
            m3help.grade(
                target=3,
                level=1,
                consistency="consistent",
                matched=1,
                requirement_ids=("r1",),
            )
        )
        self.assertEqual(partial.coverage["r1"], failed.coverage["r1"])

    def test_only_linked_requirements_move(self):
        belief = self._belief()
        belief.update(
            m3help.grade(level=2, matched=2, requirement_ids=("r1",))
        )
        self.assertEqual(belief.coverage["r2"], [1.0 / 3.0] * 3)

    def test_empty_answer_does_not_move_coverage(self):
        belief = self._belief()
        belief.update(
            m3help.grade(
                level=0,
                consistency="unsupported",
                matched=0,
                answer_words=0,
                requirement_ids=("r1",),
            )
        )
        self.assertEqual(belief.coverage["r1"], [1.0 / 3.0] * 3)


class OutcomeMapTest(unittest.TestCase):
    def test_contradiction_wins_over_a_strong_pass(self):
        result = engine_belief.outcome(
            m3help.grade(level=4, consistency="contradicts_code", matched=5)
        )
        self.assertEqual(result, engine_belief.FAIL)

    def test_not_applicable_is_a_fail(self):
        result = engine_belief.outcome(
            m3help.grade(level=4, consistency="not_applicable", matched=5)
        )
        self.assertEqual(result, engine_belief.FAIL)

    def test_unsupported_without_keys_is_a_fail(self):
        result = engine_belief.outcome(
            m3help.grade(level=4, consistency="unsupported", matched=0)
        )
        self.assertEqual(result, engine_belief.FAIL)

    def test_level_zero_is_a_fail_even_when_consistent(self):
        result = engine_belief.outcome(
            m3help.grade(level=0, consistency="consistent", matched=3)
        )
        self.assertEqual(result, engine_belief.FAIL)

    def test_pass_needs_consistent_level_and_keys(self):
        result = engine_belief.outcome(
            m3help.grade(target=3, level=2, consistency="consistent", matched=1)
        )
        self.assertEqual(result, engine_belief.PASS)

    def test_partial_on_consistent_but_low_level(self):
        result = engine_belief.outcome(
            m3help.grade(target=3, level=1, consistency="consistent", matched=2)
        )
        self.assertEqual(result, engine_belief.PARTIAL)

    def test_partial_on_unsupported_with_keys(self):
        result = engine_belief.outcome(
            m3help.grade(level=2, consistency="unsupported", matched=1)
        )
        self.assertEqual(result, engine_belief.PARTIAL)


class AuthorshipLogOddsTest(unittest.TestCase):
    def _logodds(self):
        return _fresh_belief().authorship_logodds["Alpha"]

    def test_strong_pass_adds_the_high_level_llr(self):
        belief = _fresh_belief()
        before = belief.authorship_logodds["Alpha"]
        belief.update(m3help.grade(level=2, matched=2))
        expected = before + constant_value("llr_pass_level_high", 1.30)
        self.assertAlmostEqual(belief.authorship_logodds["Alpha"], expected)
        self.assertGreater(belief.authorship_logodds["Alpha"], before)

    def test_level_one_pass_adds_the_low_level_llr(self):
        belief = _fresh_belief()
        before = belief.authorship_logodds["Alpha"]
        belief.update(m3help.grade(level=1, matched=2))
        expected = before + constant_value("llr_pass_level_one", 0.27)
        self.assertAlmostEqual(belief.authorship_logodds["Alpha"], expected)
        self.assertGreater(belief.authorship_logodds["Alpha"], before)

    def test_substantive_anchored_partial_is_negative(self):
        belief = _fresh_belief()
        before = belief.authorship_logodds["Alpha"]
        belief.update(
            m3help.grade(target=3, level=1, consistency="consistent", matched=2)
        )
        expected = before + constant_value("llr_partial", -0.69)
        self.assertAlmostEqual(belief.authorship_logodds["Alpha"], expected)
        self.assertLess(belief.authorship_logodds["Alpha"], before)

    def test_disclosure_is_strongly_negative(self):
        belief = _fresh_belief()
        before = belief.authorship_logodds["Alpha"]
        belief.update(
            m3help.grade(
                level=0,
                consistency="contradicts_code",
                matched=0,
                disclosure="not_author",
            )
        )
        self.assertLess(belief.authorship_logodds["Alpha"], before)
        self.assertLessEqual(
            belief.authorship_logodds["Alpha"],
            before + constant_value("llr_not_author", -3.0),
        )

    def test_brief_fail_never_moves_authorship(self):
        belief = _fresh_belief()
        before = belief.authorship_logodds["Alpha"]
        belief.update(
            m3help.grade(
                level=0,
                consistency="unsupported",
                matched=0,
                answer_words=2,
            )
        )
        self.assertEqual(belief.authorship_logodds["Alpha"], before)

    def test_bare_unsupported_fail_never_moves_authorship(self):
        belief = _fresh_belief()
        before = belief.authorship_logodds["Alpha"]
        belief.update(
            m3help.grade(
                level=0,
                consistency="unsupported",
                matched=0,
                answer_words=40,
            )
        )
        self.assertEqual(belief.authorship_logodds["Alpha"], before)


class LevelFairnessTest(unittest.TestCase):
    def _dist(self):
        return list(_fresh_belief().level_dist["understanding"])

    def test_empty_answer_leaves_level_distribution_alone(self):
        belief = _fresh_belief()
        belief.update(
            m3help.grade(level=0, consistency="unsupported", matched=0, answer_words=0)
        )
        self.assertEqual(belief.level_dist["understanding"], self._dist())

    def test_bare_unsupported_fail_leaves_level_distribution_alone(self):
        belief = _fresh_belief()
        belief.update(
            m3help.grade(level=0, consistency="unsupported", matched=0, answer_words=30)
        )
        self.assertEqual(belief.level_dist["understanding"], self._dist())

    def test_matched_keys_move_the_level_distribution(self):
        belief = _fresh_belief()
        belief.update(m3help.grade(level=2, consistency="consistent", matched=2))
        self.assertNotEqual(belief.level_dist["understanding"], self._dist())

    def test_contradiction_moves_the_level_distribution(self):
        belief = _fresh_belief()
        belief.update(
            m3help.grade(
                level=0, consistency="contradicts_code", matched=0, answer_words=30
            )
        )
        self.assertNotEqual(belief.level_dist["understanding"], self._dist())


class ExpectedInformationGainTest(unittest.TestCase):
    def _candidate(self):
        return m3help.candidate("c1", area="understanding", target=2)

    def test_declared_formula_and_six_decimal_rounding(self):
        belief = _fresh_belief()

        def ig(prior, columns):
            outcomes = len(columns[0])
            marginal = [0.0] * outcomes
            for index, probability in enumerate(prior):
                for outcome in range(outcomes):
                    marginal[outcome] += probability * columns[index][outcome]
            before = engine_belief.entropy(prior)
            after = 0.0
            for outcome in range(outcomes):
                posterior = [
                    prior[index] * columns[index][outcome]
                    for index in range(len(prior))
                ]
                total = sum(posterior)
                posterior = [value / total for value in posterior]
                after += marginal[outcome] * engine_belief.entropy(posterior)
            return before - after

        probability = belief.posterior("Alpha")
        author = engine_belief._AUTHORSHIP["author"]
        not_author = engine_belief._AUTHORSHIP["not_author"]
        authorship = ig(
            [1.0 - probability, probability],
            [
                [not_author[index] for index in range(3)],
                [author[index] for index in range(3)],
            ],
        )
        prior = [0.2] * 5
        columns = [
            list(engine_belief._BANDS[engine_belief.level_band(2, level)])
            for level in range(5)
        ]
        level = ig(prior, columns)
        expected = round(1.0 * authorship + 0.7 * level, 6)
        self.assertEqual(
            policy.expected_information_gain(self._candidate(), belief), expected
        )

    def test_eig_is_deterministic_and_rounded(self):
        belief = _fresh_belief()
        candidate = self._candidate()
        values = [policy.expected_information_gain(candidate, belief) for _ in range(5)]
        self.assertEqual(len(set(values)), 1)
        self.assertEqual(values[0], round(values[0], 6))

    def test_choose_is_deterministic_for_the_same_bank(self):
        belief = _fresh_belief()
        bank = [
            m3help.candidate("a", template_id="ownership_change", area="ownership"),
            m3help.candidate("b", template_id="understanding_symbol"),
            m3help.candidate("c", template_id="design_change", area="design_reasoning", target=3),
        ]
        first = policy.choose(InterviewState(mode="copilot"), belief, bank)
        second = policy.choose(InterviewState(mode="copilot"), belief, bank)
        self.assertEqual(first.id, second.id)


class TieBreakTest(unittest.TestCase):
    def _choose(self, bank):
        with mock.patch.object(policy, "expected_information_gain", return_value=0.2):
            return policy.choose(InterviewState(mode="copilot"), _fresh_belief(), bank)

    def test_relevance_rank_breaks_a_tie(self):
        chosen = self._choose(
            [
                m3help.candidate("late", relevance_rank=1),
                m3help.candidate("early", relevance_rank=0),
            ]
        )
        self.assertEqual(chosen.id, "early")

    def test_area_order_breaks_a_tie(self):
        chosen = self._choose(
            [
                m3help.candidate("under", area="understanding"),
                m3help.candidate("own", area="ownership"),
            ]
        )
        self.assertEqual(chosen.id, "own")

    def test_target_level_breaks_a_tie(self):
        chosen = self._choose(
            [
                m3help.candidate("high", target=3),
                m3help.candidate("low", target=2),
            ]
        )
        self.assertEqual(chosen.id, "low")

    def test_template_id_breaks_a_tie(self):
        chosen = self._choose(
            [
                m3help.candidate("z", template_id="understanding_symbol"),
                m3help.candidate("a", template_id="cli_large"),
            ]
        )
        self.assertEqual(chosen.id, "a")


if __name__ == "__main__":
    unittest.main()
