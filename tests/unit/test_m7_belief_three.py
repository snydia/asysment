"""Milestone 7 R3: three-hypothesis belief and the commitment log.

``posterior()`` keeps its meaning (P(H_author)) while the remaining mass is
split between a reader and an AI-assisted author.  Ordinary turns move the
split mildly, repository-specific quirk probes separate the two non-author
hypotheses, an explicit non-author disclosure collapses H_author, and a later
answer that negates an earlier design commitment is marked as contradicting.
"""

import types
import unittest

import m3help

from interviewer.engine import belief as engine_belief
from interviewer.heuristics import Features
from interviewer.report import report as report_module

ANCHOR = {
    "type": "code",
    "repo": "alpha",
    "path": "core.py",
    "start_line": 1,
    "end_line": 2,
}


def _fresh():
    return engine_belief.Belief.from_projects([m3help.project()])


def _tri(belief, name="Alpha"):
    return belief.tri_posterior(name)


def _delta(before, after):
    return tuple(after[index] - before[index] for index in range(3))


class TriPosteriorTest(unittest.TestCase):
    def test_posterior_equals_the_author_hypothesis_and_sums_to_one(self):
        for logodds in (-4.0, -1.0, 0.0, 1.5, 6.0):
            belief = _fresh()
            belief.authorship_logodds["Alpha"] = logodds
            tri = _tri(belief)
            self.assertEqual(len(tri), 3)
            self.assertAlmostEqual(sum(tri), 1.0, places=12)
            self.assertAlmostEqual(tri[0], belief.posterior("Alpha"), places=12)
            self.assertAlmostEqual(
                tri[1] + tri[2], 1.0 - belief.posterior("Alpha"), places=12
            )
            self.assertTrue(all(value >= 0.0 for value in tri))


class HypothesisShiftTest(unittest.TestCase):
    def test_genuine_author_sequence_raises_author_and_lowers_the_others(self):
        belief = _fresh()
        before = _tri(belief)
        for _ in range(3):
            result = belief.update(
                m3help.grade(
                    target=3, level=3, matched=4, answer_words=60, anchor=True
                )
            )
            self.assertEqual(result, engine_belief.PASS)
        after = _tri(belief)
        self.assertGreater(after[0], before[0])
        self.assertLess(after[1], before[1])
        self.assertLess(after[2], before[2])
        self.assertAlmostEqual(sum(after), 1.0, places=12)

    def test_readme_only_answers_shift_toward_the_reader(self):
        belief = _fresh()
        before = _tri(belief)
        for _ in range(2):
            # Matched project vocabulary but no demonstrated level: a reader
            # who only read the README fails at a shallow level.
            result = belief.update(
                m3help.grade(
                    target=2, level=0, matched=1, consistency="consistent",
                    answer_words=20, anchor=True,
                )
            )
            self.assertEqual(result, engine_belief.FAIL)
        after = _tri(belief)
        self.assertGreater(after[1], before[1])
        self.assertLess(after[2], before[2])
        self.assertAlmostEqual(after[0], before[0], places=12)

    def test_fluent_generic_answer_contradicting_a_commitment_shifts_to_ai(self):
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
        later = {
            "project": "Alpha",
            "area": "design_reasoning",
            "target_level": 2,
            "level_shown": 0,
            "consistency": "consistent",
            "matched_keys": 1,
            "answer_words": 30,
            "anchor": dict(ANCHOR),
            "turn": 2,
            "quirk": True,
            "propositions": [
                {
                    "kind": "design",
                    "tokens": ["token", "cache", "eviction"],
                    "canonical": "i did not add the token cache eviction",
                    "answer_quote": "i did not add the token cache eviction",
                }
            ],
        }
        self.assertEqual(belief.check_commitment(later), "contradicts")
        before = _tri(belief)
        belief.update(later)
        after = _tri(belief)
        self.assertGreater(after[2], before[2])
        self.assertLess(after[1], before[1])

    def test_explicit_non_author_disclosure_collapses_the_author(self):
        belief = _fresh()
        before = _tri(belief)
        belief.update(
            m3help.grade(
                target=2,
                level=0,
                matched=0,
                consistency="contradicts_code",
                disclosure="not_author",
                answer_words=20,
                anchor=True,
            )
        )
        after = _tri(belief)
        self.assertLess(after[0], before[0])
        self.assertAlmostEqual(sum(after), 1.0, places=12)

    def test_quirk_probe_moves_the_non_author_split_more(self):
        ordinary = _fresh()
        quirk = _fresh()
        ordinary_before = ordinary._split("Alpha")[0]
        quirk_before = quirk._split("Alpha")[0]

        ordinary.update(m3help.grade(target=2, level=2, matched=1, answer_words=20))
        quirk_grade = m3help.grade(target=2, level=2, matched=1, answer_words=20)
        quirk_grade["quirk"] = True
        quirk.update(quirk_grade)
        ordinary_move = abs(ordinary._split("Alpha")[0] - ordinary_before)
        quirk_move = abs(quirk._split("Alpha")[0] - quirk_before)
        self.assertGreater(quirk_move, ordinary_move)
        self.assertGreater(ordinary_move, 0.0)


class CommitmentLogTest(unittest.TestCase):
    def _grade(self, turn, tokens=("token", "cache"), kind="design", quote=None):
        return {
            "project": "Alpha",
            "area": "understanding",
            "turn": turn,
            "propositions": [
                {
                    "kind": kind,
                    "tokens": list(tokens),
                    "canonical": quote or "the token cache evicts entries",
                    "answer_quote": quote or "the token cache evicts entries",
                }
            ],
        }

    def test_commitments_are_recorded_and_capped(self):
        belief = _fresh()
        belief.record_commitment(self._grade(1))
        entries = belief.commitments["Alpha"]
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["turn"], 1)
        self.assertEqual(entries[0]["kind"], "design")
        self.assertEqual(tuple(entries[0]["tokens"]), ("token", "cache"))

        cap = int(engine_belief._COMMITMENT_LOG_CAP)
        for turn in range(2, cap + 6):
            belief.record_commitment(
                self._grade(turn, quote="cache policy number %d" % turn)
            )
        self.assertEqual(len(belief.commitments["Alpha"]), cap)
        self.assertEqual(belief.commitments["Alpha"][-1]["turn"], cap + 5)

    def test_non_design_propositions_are_not_commitments(self):
        belief = _fresh()
        belief.record_commitment(self._grade(1, kind="claim"))
        self.assertEqual(belief.commitments["Alpha"], [])

    def test_later_negating_answer_contradicts_an_earlier_commitment(self):
        belief = _fresh()
        belief.record_commitment(
            self._grade(
                1,
                tokens=("token", "cache", "eviction"),
                quote="the cache uses lru eviction",
            )
        )
        negating = {
            "project": "Alpha",
            "area": "understanding",
            "turn": 2,
            "propositions": [
                {
                    "kind": "design",
                    "tokens": ["token", "cache", "eviction"],
                    "canonical": "i did not use a token cache eviction",
                    "answer_quote": "i did not use a token cache eviction",
                }
            ],
        }
        self.assertEqual(belief.check_commitment(negating), "contradicts")

        agreeing = {
            "project": "Alpha",
            "area": "understanding",
            "turn": 3,
            "propositions": [
                {
                    "kind": "design",
                    "tokens": ["token", "cache", "eviction"],
                    "canonical": "the token cache eviction kept memory bounded",
                    "answer_quote": "the token cache eviction kept memory bounded",
                }
            ],
        }
        self.assertEqual(belief.check_commitment(agreeing), "consistent")

    def test_same_turn_is_not_compared_with_itself(self):
        belief = _fresh()
        belief.record_commitment(self._grade(4))
        same_turn = {
            "project": "Alpha",
            "area": "understanding",
            "turn": 4,
            "propositions": [
                {
                    "kind": "design",
                    "tokens": ["token", "cache"],
                    "canonical": "i did not use the token cache",
                    "answer_quote": "i did not use the token cache",
                }
            ],
        }
        self.assertIsNone(belief.check_commitment(same_turn))


class HeuristicsReportTest(unittest.TestCase):
    def test_three_hypothesis_rows_sum_to_one_and_keep_the_legacy_row(self):
        belief = _fresh()
        belief.authorship_logodds["Alpha"] = 2.0
        project = m3help.project()
        state = types.SimpleNamespace(
            projects=[project],
            belief=belief,
            _features=lambda: Features(),
        )
        rows = report_module._heuristics(state)
        indexed = dict(
            (row["key"], row) for row in rows if isinstance(row.get("key"), str)
        )

        keys = ("p_h_author_Alpha", "p_h_reader_Alpha", "p_h_ai_assist_Alpha")
        for key in keys:
            self.assertIn(key, indexed)
            self.assertEqual(indexed[key]["threshold"], "3-way posterior")
        total = sum(
            float(indexed[key]["raw_value"]) for key in keys
        )
        self.assertAlmostEqual(total, 1.0, delta=2e-6)
        self.assertAlmostEqual(
            float(indexed["p_h_author_Alpha"]["raw_value"]),
            round(belief.posterior("Alpha"), 6),
            places=6,
        )
        self.assertIn("posterior_author_Alpha", indexed)
        self.assertAlmostEqual(
            float(indexed["posterior_author_Alpha"]["raw_value"]),
            round(belief.posterior("Alpha"), 6),
            places=6,
        )


if __name__ == "__main__":
    unittest.main()
