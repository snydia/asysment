"""Milestone 7 R3: three-hypothesis EIG, cross-turn probes and the VoI stop.

The policy score must keep the declared two-way value for ordinary questions
while a repository-specific quirk probe can only add information.  A commitment
made on an earlier turn becomes a selectable probe on a later turn.  The
value-of-information stop fires in ai_only mode only, only after the minimum
number of questions, only once every repository verdict is decided, and only
when no possible answer can still change one of them.
"""

import types
import unittest
from dataclasses import replace

import m3help

from interviewer.engine import belief as engine_belief
from interviewer.engine import policy
from interviewer.engine.state import InterviewState


def _fresh():
    return engine_belief.Belief.from_projects([m3help.project()])


def _project():
    return types.SimpleNamespace(name="Alpha", repo="alpha")


def _decided(logodds=10.0):
    belief = _fresh()
    belief.authorship_logodds["Alpha"] = logodds
    belief.level_dist["understanding"] = [0.0, 0.0, 0.0, 0.0, 1.0]
    return belief


def _rows(belief, candidates):
    rows = [
        (-policy.expected_information_gain(candidate, belief), candidate)
        for candidate in candidates
    ]
    rows.sort(key=lambda row: row[0])
    return rows


class ThreeWayAuthorshipEigTest(unittest.TestCase):
    def test_quirk_candidate_is_never_less_informative(self):
        belief = _fresh()
        belief.authorship_logodds["Alpha"] = 0.6
        candidate = m3help.candidate("q1")
        quirk = replace(candidate, quirk=True)
        ordinary_value = policy._authorship_ig(candidate, belief)
        quirk_value = policy._authorship_ig(quirk, belief)
        self.assertGreaterEqual(quirk_value, ordinary_value - 1e-12)

    def test_non_quirk_value_is_unchanged_from_the_declared_two_way_formula(self):
        belief = _fresh()
        belief.authorship_logodds["Alpha"] = 0.4
        candidate = m3help.candidate("q1")
        probability = belief.posterior("Alpha")
        author = engine_belief._AUTHORSHIP["author"]
        not_author = engine_belief._AUTHORSHIP["not_author"]
        expected = policy._ig(
            [1.0 - probability, probability],
            [[not_author[index] for index in range(3)],
             [author[index] for index in range(3)]],
        )
        self.assertAlmostEqual(
            policy._authorship_ig(candidate, belief), expected, places=9
        )


class CommitmentProbeSelectionTest(unittest.TestCase):
    def _belief(self):
        belief = _fresh()
        belief.record_commitment(
            {
                "project": "Alpha",
                "area": "design_reasoning",
                "turn": 1,
                "propositions": [
                    {
                        "kind": "design",
                        "tokens": ["token", "cache", "eviction"],
                        "canonical": "the cache uses lru eviction",
                        "answer_quote": "the cache uses lru eviction",
                    }
                ],
            }
        )
        return belief

    def test_probe_is_generated_after_a_commitment_exists(self):
        belief = self._belief()
        state = InterviewState(mode="copilot", asked_count=1)
        extras = policy._commitment_candidates(state, belief, [_project()])
        self.assertEqual(len(extras), 1)
        candidate = extras[0]
        self.assertEqual(candidate.template_id, "commitment_probe")
        self.assertTrue(candidate.quirk)
        self.assertEqual(candidate.project, "Alpha")
        self.assertIn("Earlier you said", candidate.question)

    def test_probe_is_not_generated_on_the_first_turn(self):
        belief = self._belief()
        state = InterviewState(mode="copilot", asked_count=0)
        self.assertEqual(
            policy._commitment_candidates(state, belief, [_project()]), []
        )

    def test_probe_is_selectable_on_a_later_turn(self):
        belief = self._belief()
        state = InterviewState(mode="copilot", asked_count=1)
        chosen = policy.choose(state, belief, [], [_project()])
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen.template_id, "commitment_probe")
        self.assertTrue(chosen.question.startswith("Earlier you said"))

    def test_asked_probe_is_not_offered_again(self):
        belief = self._belief()
        state = InterviewState(mode="copilot", asked_count=1)
        chosen = policy.choose(state, belief, [], [_project()])
        state.asked_ids.append(chosen.id)
        self.assertEqual(
            policy._commitment_candidates(state, belief, [_project()]), []
        )


class ValueOfInformationStopTest(unittest.TestCase):
    def test_ai_only_stops_with_voi_flag_when_nothing_can_flip(self):
        belief = _decided(10.0)
        state = InterviewState(mode="ai_only", asked_count=4)
        chosen = policy.choose(
            state, belief, [m3help.candidate("c1")], [_project()]
        )
        self.assertIsNone(chosen)
        self.assertTrue(state.early_stop)
        self.assertTrue(state.voi_stop)

    def test_keeps_asking_while_an_outcome_can_flip(self):
        # P(Author) ~ 0.82: above the Chow Author bound (2/3), but a fail
        # still drops below it and flips the verdict.  The level belief is
        # left undecided so only the VoI check can stop the interview.
        belief = _fresh()
        belief.authorship_logodds["Alpha"] = 1.5
        self.assertAlmostEqual(belief.posterior("Alpha"), 0.818, places=3)
        candidate = m3help.candidate("c1")
        state = InterviewState(mode="ai_only", asked_count=4)
        self.assertFalse(
            policy._value_of_information_stop(
                state, belief, _rows(belief, [candidate]), [_project()]
            )
        )
        chosen = policy.choose(state, belief, [candidate], [_project()])
        self.assertIsNotNone(chosen)
        self.assertFalse(state.voi_stop)

    def test_never_fires_before_the_minimum_question_count(self):
        belief = _decided(10.0)
        state = InterviewState(mode="ai_only", asked_count=3)
        self.assertFalse(
            policy._value_of_information_stop(
                state, belief, _rows(belief, [m3help.candidate("c1")]), [_project()]
            )
        )
        chosen = policy.choose(
            state, belief, [m3help.candidate("c1")], [_project()]
        )
        self.assertIsNotNone(chosen)
        self.assertFalse(state.voi_stop)

    def test_never_fires_in_copilot_mode(self):
        belief = _decided(10.0)
        state = InterviewState(mode="copilot", asked_count=6)
        self.assertFalse(
            policy._value_of_information_stop(
                state, belief, _rows(belief, [m3help.candidate("c1")]), [_project()]
            )
        )
        chosen = policy.choose(
            state, belief, [m3help.candidate("c1")], [_project()]
        )
        self.assertIsNotNone(chosen)
        self.assertFalse(state.voi_stop)

    def test_keeps_asking_while_a_verdict_is_inconclusive(self):
        belief = _fresh()
        state = InterviewState(mode="ai_only", asked_count=6)
        self.assertFalse(
            policy._value_of_information_stop(
                state, belief, _rows(belief, [m3help.candidate("c1")]), [_project()]
            )
        )
        policy.choose(state, belief, [m3help.candidate("c1")], [_project()])
        self.assertFalse(state.voi_stop)

    def test_requires_at_least_one_evaluable_candidate(self):
        belief = _decided(10.0)
        state = InterviewState(mode="ai_only", asked_count=6)
        self.assertFalse(
            policy._value_of_information_stop(state, belief, [], [_project()])
        )


if __name__ == "__main__":
    unittest.main()
