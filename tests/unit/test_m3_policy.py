"""Milestone 3 policy tests: the ten-question cap, stop rules and fallback.

The tests drive the pure ``policy.choose`` function with explicit state so
each declared rule is checked in isolation.
"""

import unittest

import m3help
from interviewer.engine import belief as engine_belief
from interviewer.engine import policy
from interviewer.engine.state import InterviewState


def _fresh_belief():
    return engine_belief.Belief.from_projects([m3help.project()])


def _decided_belief():
    belief = _fresh_belief()
    belief.authorship_logodds["Alpha"] = 10.0
    belief.level_dist["understanding"] = [0.0, 0.0, 0.0, 0.0, 1.0]
    return belief


def _state(mode="copilot", asked=0):
    return InterviewState(mode=mode, asked_count=asked)


class QuestionCapTest(unittest.TestCase):
    def _assert_cap(self, mode):
        state = _state(mode, asked=10)
        chosen = policy.choose(
            state, _fresh_belief(), [m3help.candidate("c1")]
        )
        self.assertIsNone(chosen)
        self.assertFalse(state.early_stop)

    def test_copilot_stops_at_ten_questions(self):
        self._assert_cap("copilot")

    def test_ai_only_stops_at_ten_questions(self):
        self._assert_cap("ai_only")

    def test_nine_questions_still_returns_a_candidate_in_both_modes(self):
        for mode in ("copilot", "ai_only"):
            chosen = policy.choose(
                _state(mode, asked=9), _fresh_belief(), [m3help.candidate("c1")]
            )
            self.assertIsNotNone(chosen, mode)


class EarlyStopTest(unittest.TestCase):
    def test_ai_only_stops_after_min_questions_on_an_explicit_disclosure(self):
        belief = _fresh_belief()
        belief.self_disclosure["Alpha"] = True
        state = _state("ai_only", asked=4)
        chosen = policy.choose(state, belief, [m3help.candidate("c1")])
        self.assertIsNone(chosen)
        self.assertTrue(state.early_stop)

    def test_ai_only_keeps_asking_while_a_question_is_informative(self):
        state = _state("ai_only", asked=4)
        chosen = policy.choose(state, _fresh_belief(), [m3help.candidate("c1")])
        self.assertIsNotNone(chosen)
        self.assertFalse(state.early_stop)

    def test_ai_only_stops_when_the_best_eig_is_below_the_floor(self):
        state = _state("ai_only", asked=4)
        chosen = policy.choose(state, _decided_belief(), [m3help.candidate("c1")])
        self.assertIsNone(chosen)
        self.assertTrue(state.early_stop)
        self.assertLess(state.last_best_eig, 0.05)

    def test_rule_three_needs_at_least_four_questions(self):
        candidate = m3help.candidate("c1")
        before_minimum = policy.choose(
            _state("ai_only", asked=3), _decided_belief(), [candidate]
        )
        self.assertIsNotNone(before_minimum)
        at_minimum = policy.choose(
            _state("ai_only", asked=4), _decided_belief(), [candidate]
        )
        self.assertIsNone(at_minimum)

    def test_copilot_never_stops_early_when_a_fallback_remains(self):
        state = _state("copilot", asked=4)
        bank = [
            m3help.candidate(
                "overview", template_id="overview", area="ownership", target=1
            ),
            m3help.candidate(
                "requirements", template_id="requirements_link", area="job_fit"
            ),
            m3help.candidate("plain", template_id="understanding_symbol"),
        ]
        chosen = policy.choose(state, _decided_belief(), bank)
        self.assertIsNotNone(chosen)
        self.assertFalse(state.early_stop)

    def test_no_stop_rule_fires_before_the_minimum_questions(self):
        state = _state("ai_only", asked=1)
        chosen = policy.choose(state, _decided_belief(), [m3help.candidate("c1")])
        self.assertIsNotNone(chosen)
        self.assertFalse(state.early_stop)


class CopilotFallbackTest(unittest.TestCase):
    def _bank(self):
        return [
            m3help.candidate(
                "overview", template_id="overview", area="ownership", target=1
            ),
            m3help.candidate(
                "requirements", template_id="requirements_link", area="job_fit"
            ),
            m3help.candidate("plain", template_id="understanding_symbol"),
        ]

    def test_fallback_order_is_overview_then_requirements_link(self):
        state = _state("copilot", asked=4)
        belief = _decided_belief()
        bank = self._bank()

        chosen = policy.choose(state, belief, bank)
        self.assertEqual(chosen.template_id, "overview")
        state.asked_ids.append(chosen.id)

        chosen = policy.choose(state, belief, bank)
        self.assertEqual(chosen.template_id, "requirements_link")
        state.asked_ids.append(chosen.id)

        chosen = policy.choose(state, belief, bank)
        self.assertEqual(chosen.template_id, "understanding_symbol")

    def test_fallback_is_deterministic_across_state_instances(self):
        templates = []
        for _ in range(2):
            state = _state("copilot", asked=4)
            belief = _decided_belief()
            chosen = policy.choose(state, belief, self._bank())
            templates.append(chosen.template_id)
        self.assertEqual(templates, ["overview", "overview"])


class AskedFilterTest(unittest.TestCase):
    def test_never_returns_a_candidate_asked_by_id(self):
        state = _state("copilot")
        state.asked_ids.append("c1")
        chosen = policy.choose(
            state,
            _fresh_belief(),
            [m3help.candidate("c1"), m3help.candidate("c2")],
        )
        self.assertEqual(chosen.id, "c2")

    def test_never_returns_a_question_asked_by_text(self):
        state = _state("copilot")
        asked = m3help.candidate("c1", question="What happens in `run`?")
        state.asked_texts.append("What happens in `run`?")
        chosen = policy.choose(
            state, _fresh_belief(), [asked, m3help.candidate("c2")]
        )
        self.assertEqual(chosen.id, "c2")

    def test_never_returns_a_closed_level(self):
        state = _state("copilot")
        state.closed_levels[("Alpha", "understanding")] = 2
        chosen = policy.choose(
            state,
            _fresh_belief(),
            [m3help.candidate("high", target=3), m3help.candidate("same", target=2)],
        )
        self.assertEqual(chosen.id, "same")

    def test_unresolvable_anchor_is_skipped(self):
        class Store(object):
            def resolve(self, anchor):
                raise RuntimeError("no such commit")

        state = _state("copilot")
        state.store = Store()
        bad = m3help.candidate(
            "bad",
            anchor={
                "type": "commit",
                "repo": "alpha",
                "commit": "0" * 40,
            },
        )
        good = m3help.candidate("good")
        chosen = policy.choose(state, _fresh_belief(), [bad, good])
        self.assertEqual(chosen.id, "good")


if __name__ == "__main__":
    unittest.main()
