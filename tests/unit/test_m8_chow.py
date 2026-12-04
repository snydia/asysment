"""Milestone 8: cost-sensitive Chow abstention (three-way verdict).

The loss matrix is asymmetric: a false accusation costs more than a missed
cheater.  These tests recompute the closed-form bounds independently from the
registry loss constants, prove the formulas against a brute-force expected-risk
minimisation, and pin the safety gates that must keep a thin posterior
``Inconclusive`` instead of accusing a genuine author.
"""

import types
import unittest

from interviewer import heuristics
from interviewer.engine.state import TurnRecord
from interviewer.evidence.store import EvidenceError
from interviewer.heuristics import (
    CHOW_BAND,
    CHOW_SOURCE,
    Features,
    LOSS_ABSTAIN_AUTHOR,
    LOSS_ABSTAIN_NOT_AUTHOR,
    LOSS_FALSE_ACCUSATION,
    LOSS_MISSED_CHEATER,
    chow_thresholds,
    chow_thresholds_for,
    expected_risk,
    risk_optimal_action,
)
from interviewer.engine import policy
from interviewer.report.report import build_report
from interviewer.report.verdict import (
    AUTHOR,
    INCONCLUSIVE,
    NOT_AUTHOR,
    project_verdict,
)

ANSWER = (
    "The storage layer writes each record through one checksum-checked writer "
    "so a half-written tail is discarded before the index is rebuilt."
)
ANCHOR = {
    "type": "code",
    "repo": "alpha",
    "path": "core.py",
    "start_line": 1,
    "end_line": 2,
}

# A fine grid for the independent brute-force minimisation.  1e-4 is tight
# enough that a closed-form bound must land within one grid step of the
# empirical risk-minimising boundary.
STEP = 1e-4
GRID = [index * STEP for index in range(int(round(1.0 / STEP)) + 1)]


def independent_bounds(fa, mc, aa, an):
    """Closed-form Chow bounds derived here, not by calling the helper."""
    author_boundary = max(mc / (fa + mc), 1.0 - aa / mc)
    not_author_boundary = min(mc / (fa + mc), an / fa)
    return not_author_boundary, author_boundary


def risks_at(p, fa, mc, aa, an):
    """Expected loss of each verdict action at ``p = P(Author)``."""
    return {
        "author": mc * (1.0 - p),
        "not_author": fa * p,
        "inconclusive": aa * p + an * (1.0 - p),
    }


def unique_minimiser(values, tolerance=1e-12):
    best = min(values.values())
    winners = [name for name, value in values.items() if value <= best + tolerance]
    return winners[0] if len(winners) == 1 else None


class _Object(object):
    def __init__(self, value):
        self.value = dict(value)

    def to_json(self):
        return dict(self.value)


class FakeStore(object):
    """Minimal store that resolves only the evidence it was told about."""

    def __init__(self, answers=None, files=None):
        self.answers = dict(answers or {})
        self.files = dict(files or {"alpha": {"core.py": 10}})

    def resolve(self, item):
        if not isinstance(item, dict):
            raise EvidenceError("an evidence entry is not an object")
        kind = item.get("type")
        if kind == "code":
            repo = item.get("repo")
            path = item.get("path")
            start = item.get("start_line")
            end = item.get("end_line")
            if not isinstance(start, int) or isinstance(start, bool):
                raise EvidenceError("line numbers must be integers")
            if not isinstance(end, int) or isinstance(end, bool):
                raise EvidenceError("line numbers must be integers")
            if repo not in self.files or path not in self.files[repo]:
                raise EvidenceError("the file cannot be read")
            if start < 1 or end < start or end > self.files[repo][path]:
                raise EvidenceError("the line range does not fit the file")
        elif kind == "commit":
            commit = item.get("commit")
            if not isinstance(commit, str) or len(commit) < 7:
                raise EvidenceError("bad commit id")
            if item.get("repo") not in self.files:
                raise EvidenceError("unknown repository")
        elif kind == "answer":
            number = item.get("turn")
            quote = item.get("quote")
            if number not in self.answers:
                raise EvidenceError("the turn has no answer")
            if not isinstance(quote, str) or quote not in self.answers[number]:
                raise EvidenceError("the quote is not in the answer")
        else:
            raise EvidenceError("unsupported evidence type")
        return item

    def answer(self, number, quote):
        return _Object(self.resolve({"type": "answer", "turn": number, "quote": quote}))


class FakeBelief(object):
    def __init__(self, posteriors=None, negatives=None):
        self.posteriors = dict(posteriors or {})
        self.forensic_negative = dict(negatives or {})
        self.coverage = {}
        self.level_dist = {}

    def posterior(self, project):
        return self.posteriors.get(project, 0.5)

    def best_level(self, area):
        return None

    def coverage_entropy(self, requirement_id):
        return 0.0


def project(name="Alpha", repo="alpha", claims=()):
    return types.SimpleNamespace(name=name, repo=repo, claims=tuple(claims))


def claim(status):
    return types.SimpleNamespace(status=status)


def grade_for(
    project_name="Alpha",
    area="understanding",
    target=2,
    level=2,
    consistency="consistent",
    disclosure="none",
    outcome="pass",
):
    return {
        "project": project_name,
        "area": area,
        "target_level": target,
        "level_shown": level,
        "consistency": consistency,
        "self_disclosure": disclosure,
        "matched_keys": 1,
        "answer_words": 20,
        "outcome": outcome,
        "requirement_ids": (),
        "quotes": [],
    }


def turn(number=1, answer=ANSWER, grade=None, anchor=ANCHOR, target=2):
    return TurnRecord(
        turn=number,
        question="",
        area="understanding",
        project="Alpha",
        target_level=target,
        answer=answer,
        grade=grade if grade is not None else grade_for(target=target),
        anchor=dict(anchor) if anchor is not None else None,
    )


def state(projects=(), turns=(), belief=None, store=None):
    st = types.SimpleNamespace(
        projects=list(projects),
        turns=list(turns),
        requirements=[],
        belief=belief,
        store=store,
        interview_state=types.SimpleNamespace(
            last_best_eig=None, asked_count=len(turns), early_stop=False
        ),
    )
    st._features = lambda: Features()
    st._manipulation_items = lambda: []
    return st


class ClosedFormBoundsTest(unittest.TestCase):
    def test_bounds_recomputed_from_the_loss_constants(self):
        # Recompute an = 1, aa = 1, fa = 10, mc = 3 straight from the registry
        # constants rather than trusting ``chow_thresholds`` twice.
        self.assertEqual(LOSS_FALSE_ACCUSATION, 10.0)
        self.assertEqual(LOSS_MISSED_CHEATER, 3.0)
        self.assertEqual(LOSS_ABSTAIN_AUTHOR, 1.0)
        self.assertEqual(LOSS_ABSTAIN_NOT_AUTHOR, 1.0)
        total = LOSS_FALSE_ACCUSATION + LOSS_MISSED_CHEATER
        tau_author = max(
            LOSS_MISSED_CHEATER / total,
            1.0 - LOSS_ABSTAIN_AUTHOR / LOSS_MISSED_CHEATER,
        )
        tau_not_author = min(
            LOSS_MISSED_CHEATER / total,
            LOSS_ABSTAIN_NOT_AUTHOR / LOSS_FALSE_ACCUSATION,
        )
        self.assertAlmostEqual(tau_author, 2.0 / 3.0, delta=1e-9)
        self.assertAlmostEqual(tau_not_author, 0.1, delta=1e-9)

        low, high = chow_thresholds()
        self.assertAlmostEqual(low, tau_not_author, delta=1e-9)
        self.assertAlmostEqual(high, tau_author, delta=1e-9)
        self.assertAlmostEqual(low, 0.1, delta=1e-9)
        self.assertAlmostEqual(high, 2.0 / 3.0, delta=1e-9)
        self.assertLess(low, high)
        self.assertAlmostEqual(low, heuristics._CHOW_NOT_AUTHOR, delta=1e-12)
        self.assertAlmostEqual(high, heuristics._CHOW_AUTHOR, delta=1e-12)

    def test_registry_band_text_uses_the_derived_bounds(self):
        self.assertEqual(CHOW_BAND, "0.1 <= p <= 0.6667")
        for token in ("Chow", "0.1", "0.6667", "10p", "3(1-p)"):
            self.assertIn(token, CHOW_SOURCE)
        self.assertNotIn("0.85", CHOW_SOURCE)
        self.assertNotIn("0.15", CHOW_SOURCE)

    def test_independent_formula_matches_helper_for_the_default_matrix(self):
        expected = independent_bounds(10.0, 3.0, 1.0, 1.0)
        self.assertEqual(chow_thresholds(), expected)


class ExpectedRiskTest(unittest.TestCase):
    def test_risk_formulas_at_several_posteriors(self):
        for p in (0.0, 0.05, 0.1, 0.25, 0.5, 2.0 / 3.0, 0.9, 1.0):
            with self.subTest(p=p):
                self.assertAlmostEqual(
                    expected_risk(p, "author"), 3.0 * (1.0 - p), delta=1e-12
                )
                self.assertAlmostEqual(
                    expected_risk(p, "not_author"), 10.0 * p, delta=1e-12
                )
                self.assertAlmostEqual(expected_risk(p, "inconclusive"), 1.0, delta=1e-12)
                for action in ("author", "not_author", "inconclusive"):
                    self.assertGreaterEqual(expected_risk(p, action), 0.0)

    def test_risk_rejects_out_of_range_probabilities_and_unknown_actions(self):
        for p in (-0.001, 1.001):
            with self.subTest(p=p):
                with self.assertRaises(ValueError):
                    expected_risk(p, "author")
        with self.assertRaises(ValueError):
            expected_risk(0.5, "guilty")

    def test_risk_optimal_action_is_the_minimum_risk_action(self):
        cases = {
            0.05: "not_author",
            0.1: "inconclusive",
            0.5: "inconclusive",
            2.0 / 3.0: "inconclusive",
            0.9: "author",
        }
        for p, action in cases.items():
            with self.subTest(p=p):
                risks = risks_at(p, 10.0, 3.0, 1.0, 1.0)
                chosen = risk_optimal_action(p)
                self.assertEqual(chosen, action)
                self.assertAlmostEqual(
                    risks[chosen], min(risks.values()), delta=1e-12
                )
        # The outer posteriors are uniquely optimal, so no tie can hide a bug.
        self.assertEqual(risk_optimal_action(0.05), "not_author")
        self.assertEqual(risk_optimal_action(0.9), "author")

    def test_exact_ties_resolve_to_inconclusive(self):
        low, high = chow_thresholds()
        self.assertAlmostEqual(low, 0.1, delta=1e-12)
        self.assertAlmostEqual(high, 2.0 / 3.0, delta=1e-12)
        # At p=0.1 R(Not Author)=10*0.1 equals R(Inconclusive)=1.
        self.assertAlmostEqual(
            expected_risk(0.1, "not_author"),
            expected_risk(0.1, "inconclusive"),
            delta=1e-12,
        )
        self.assertEqual(risk_optimal_action(0.1), "inconclusive")
        # At p=2/3 R(Author)=3*(1/3) equals R(Inconclusive)=1.
        self.assertAlmostEqual(
            expected_risk(2.0 / 3.0, "author"),
            expected_risk(2.0 / 3.0, "inconclusive"),
            delta=1e-12,
        )
        self.assertEqual(risk_optimal_action(2.0 / 3.0), "inconclusive")
        # A hair outside each bound is no longer a tie.  (One float ulp is too
        # small to travel past the bound, so step by 1e-9.)
        self.assertEqual(risk_optimal_action(0.1 - 1e-9), "not_author")
        self.assertEqual(risk_optimal_action(2.0 / 3.0 + 1e-9), "author")


class LossMatrixSweepTest(unittest.TestCase):
    def test_helper_bounds_equal_a_brute_force_risk_minimisation(self):
        for fa in (1.0, 3.0, 10.0, 20.0):
            for mc in (1.0, 3.0, 10.0):
                with self.subTest(loss_false_accusation=fa, loss_missed_cheater=mc):
                    low, high = chow_thresholds_for(fa, mc, 1.0, 1.0)
                    expected_low, expected_high = independent_bounds(fa, mc, 1.0, 1.0)
                    self.assertAlmostEqual(low, expected_low, delta=1e-12)
                    self.assertAlmostEqual(high, expected_high, delta=1e-12)
                    self.assertLessEqual(low, high)

                    last_not_author = None
                    first_author = None
                    for p in GRID:
                        winner = unique_minimiser(risks_at(p, fa, mc, 1.0, 1.0))
                        if winner == "not_author":
                            last_not_author = p
                        elif winner == "author" and first_author is None:
                            first_author = p

                    self.assertIsNotNone(last_not_author)
                    self.assertIsNotNone(first_author)
                    # The empirical boundary may only be one grid step inside
                    # the closed-form one.
                    self.assertLessEqual(abs(last_not_author - low), STEP + 1e-12)
                    self.assertLessEqual(abs(first_author - high), STEP + 1e-12)

                    # Interior points, sampled away from the boundaries, must
                    # agree with the unique minimum-risk action.
                    probes = [max(0.0, low - 0.05)]
                    if high - low > 4 * STEP:
                        probes.append((low + high) / 2.0)
                    probes.append(min(1.0, high + 0.05))
                    for p in probes:
                        winner = unique_minimiser(risks_at(p, fa, mc, 1.0, 1.0))
                        if p < low - 2 * STEP:
                            self.assertEqual(winner, "not_author")
                        elif p > high + 2 * STEP:
                            self.assertEqual(winner, "author")
                        elif low + 2 * STEP <= p <= high - 2 * STEP:
                            self.assertEqual(winner, "inconclusive")

    def test_default_matrix_helper_agrees_with_brute_force_on_a_grid(self):
        low, high = chow_thresholds()
        checked = 0
        for p in GRID[::37]:
            if abs(p - low) <= 2 * STEP or abs(p - high) <= 2 * STEP:
                continue
            winner = unique_minimiser(risks_at(p, 10.0, 3.0, 1.0, 1.0))
            self.assertIsNotNone(winner)
            self.assertEqual(risk_optimal_action(p), winner)
            checked += 1
        self.assertGreater(checked, 100)


class GeneralChowBoundsTest(unittest.TestCase):
    """The general bounds stay correct when the two abstention costs differ."""

    def test_general_formula_reduces_to_the_shipped_default(self):
        # aa = an = 1 must reproduce the shipped pair bit for bit.
        self.assertEqual(
            chow_thresholds_for(10.0, 3.0, 1.0, 1.0),
            (0.1, 0.6666666666666667),
        )
        self.assertEqual(chow_thresholds(), (0.1, 0.6666666666666667))

    def test_unequal_abstention_bounds_match_a_brute_force_minimisation(self):
        # fa=4, mc=6, aa=0.5, an=2.  Closed form:
        #   tau_not = min(6/10, 2/(4-0.5+2)) = min(0.6, 2/5.5) = 0.3636
        #   tau_auth = max(6/10, (6-2)/(6+0.5-2)) = max(0.6, 4/4.5) = 0.8889
        fa, mc, aa, an = 4.0, 6.0, 0.5, 2.0
        low, high = chow_thresholds_for(fa, mc, aa, an)
        self.assertAlmostEqual(low, 2.0 / 5.5, delta=1e-12)
        self.assertAlmostEqual(high, 4.0 / 4.5, delta=1e-12)
        self.assertLess(low, high)

        last_not_author = None
        first_author = None
        for p in GRID:
            winner = unique_minimiser(risks_at(p, fa, mc, aa, an))
            if winner == "not_author":
                last_not_author = p
            elif winner == "author" and first_author is None:
                first_author = p

        self.assertIsNotNone(last_not_author)
        self.assertIsNotNone(first_author)
        # The empirical boundary may only be one grid step inside the
        # closed-form bound.
        self.assertLessEqual(abs(last_not_author - low), STEP + 1e-12)
        self.assertLessEqual(abs(first_author - high), STEP + 1e-12)

        # Interior points are a uniquely Inconclusive minimum.
        for p in (0.5, 0.6, 0.8):
            self.assertEqual(
                unique_minimiser(risks_at(p, fa, mc, aa, an)), "inconclusive"
            )

    def test_helper_rejects_an_undefined_bound_instead_of_returning_a_limit(self):
        # fa - aa + an <= 0: no finite Not Author bound exists.
        with self.assertRaises(ValueError):
            chow_thresholds_for(1.0, 3.0, 5.0, 1.0)
        # mc + aa - an <= 0: no finite Author bound exists.
        with self.assertRaises(ValueError):
            chow_thresholds_for(10.0, 3.0, 1.0, 10.0)

    def test_helper_rejects_invalid_loss_constants(self):
        for args in (
            (0.0, 3.0, 1.0, 1.0),
            (-1.0, 3.0, 1.0, 1.0),
            (10.0, 0.0, 1.0, 1.0),
            (10.0, -1.0, 1.0, 1.0),
            (10.0, 3.0, -1.0, 1.0),
            (10.0, 3.0, 1.0, -1.0),
        ):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    chow_thresholds_for(*args)


class NoFalseAccusationTest(unittest.TestCase):
    def test_thin_posteriors_stay_inconclusive(self):
        store = FakeStore(answers={1: ANSWER})
        for posterior in (0.15, 0.30, 0.50, 0.65):
            with self.subTest(posterior=posterior):
                decision = project_verdict(
                    project(), FakeBelief({"Alpha": posterior}), [turn()], store
                )
                self.assertEqual(decision["verdict"], INCONCLUSIVE)
                self.assertNotEqual(decision["verdict"], NOT_AUTHOR)
                # The Inconclusive verdict still carries evidence that
                # resolves, which is the M6B contract.
                self.assertTrue(decision["evidence"])
                for item in decision["evidence"]:
                    store.resolve(item)

    def test_author_at_a_strong_posterior_needs_resolving_evidence(self):
        store = FakeStore(answers={1: ANSWER})
        decision = project_verdict(project(), FakeBelief({"Alpha": 0.70}), [turn()], store)
        self.assertEqual(decision["verdict"], AUTHOR)

        bad_anchor = dict(ANCHOR, repo="missing")
        decision = project_verdict(
            project(), FakeBelief({"Alpha": 0.70}), [turn(anchor=bad_anchor)], store
        )
        self.assertEqual(decision["verdict"], INCONCLUSIVE)

        empty_store = FakeStore(answers={})
        decision = project_verdict(
            project(), FakeBelief({"Alpha": 0.70}), [turn()], empty_store
        )
        self.assertEqual(decision["verdict"], INCONCLUSIVE)

        decision = project_verdict(
            project(claims=[claim("contradicted")]),
            FakeBelief({"Alpha": 0.70}),
            [turn()],
            store,
        )
        self.assertEqual(decision["verdict"], INCONCLUSIVE)

        contradicting = turn(
            number=2, grade=grade_for(consistency="contradicts_code", outcome="fail")
        )
        decision = project_verdict(
            project(),
            FakeBelief({"Alpha": 0.70}),
            [turn(number=1), contradicting],
            FakeStore(answers={1: ANSWER, 2: ANSWER}),
        )
        self.assertEqual(decision["verdict"], INCONCLUSIVE)

    def test_a_consistent_low_level_answer_never_earns_author(self):
        store = FakeStore(answers={1: ANSWER})
        for level in (1, None):
            with self.subTest(level=level):
                decision = project_verdict(
                    project(),
                    FakeBelief({"Alpha": 0.70}),
                    [turn(grade=grade_for(level=level))],
                    store,
                )
                self.assertEqual(decision["verdict"], INCONCLUSIVE)


class ExistingGatesTest(unittest.TestCase):
    def test_null_repository_is_inconclusive(self):
        decision = project_verdict(
            project(repo=None),
            FakeBelief({"Alpha": 0.99}),
            [turn(grade=grade_for(level=3, disclosure="not_author", outcome="fail"))],
            FakeStore(answers={1: ANSWER}),
        )
        self.assertEqual(decision["verdict"], INCONCLUSIVE)

    def test_no_graded_answer_is_inconclusive(self):
        ungraded = TurnRecord(
            turn=1,
            question="",
            area="understanding",
            project="Alpha",
            target_level=2,
            answer=ANSWER,
            grade=None,
            anchor=dict(ANCHOR),
        )
        decision = project_verdict(
            project(), FakeBelief({"Alpha": 0.99}), [turn(answer=""), ungraded],
            FakeStore(answers={1: ANSWER}),
        )
        self.assertEqual(decision["verdict"], INCONCLUSIVE)

    def test_whole_project_denial_is_not_author(self):
        store = FakeStore(answers={1: ANSWER})
        denial = turn(
            grade=grade_for(
                consistency="not_applicable", disclosure="not_author", outcome="fail"
            )
        )
        decision = project_verdict(
            project(), FakeBelief({"Alpha": 0.5}), [denial], store
        )
        self.assertEqual(decision["verdict"], NOT_AUTHOR)
        self.assertNotEqual(decision["verdict"], AUTHOR)
        for item in decision["evidence"]:
            store.resolve(item)

    def test_forensic_negative_alone_is_inconclusive(self):
        low, _high = chow_thresholds()
        store = FakeStore(answers={1: ANSWER})
        decision = project_verdict(
            project(),
            FakeBelief({"Alpha": low - 0.05}, negatives={"Alpha": True}),
            [turn()],
            store,
        )
        self.assertEqual(decision["verdict"], INCONCLUSIVE)

    def test_forensic_negative_with_an_interview_negative_is_not_author(self):
        low, _high = chow_thresholds()
        store = FakeStore(answers={1: ANSWER})
        negative = turn(grade=grade_for(consistency="contradicts_code", outcome="fail"))
        decision = project_verdict(
            project(),
            FakeBelief({"Alpha": low - 0.05}, negatives={"Alpha": True}),
            [negative],
            store,
        )
        self.assertEqual(decision["verdict"], NOT_AUTHOR)


class PolicyLabelTest(unittest.TestCase):
    def test_policy_labels_use_the_derived_chow_bounds(self):
        low, high = chow_thresholds()
        self.assertAlmostEqual(low, 0.1, delta=1e-12)
        self.assertAlmostEqual(high, 2.0 / 3.0, delta=1e-12)
        self.assertEqual(policy._label_from_probability(high + 1e-6), "author")
        self.assertEqual(policy._label_from_probability(high), "inconclusive")
        self.assertEqual(policy._label_from_probability((low + high) / 2.0), "inconclusive")
        self.assertEqual(policy._label_from_probability(low), "inconclusive")
        self.assertEqual(policy._label_from_probability(low - 1e-6), "not_author")


class ReportHeuristicsBandTest(unittest.TestCase):
    def test_report_row_shows_the_derived_chow_band(self):
        report = build_report(
            state(
                [project()],
                [turn()],
                belief=FakeBelief({"Alpha": 0.5}),
                store=FakeStore(answers={1: ANSWER}),
            )
        )
        rows = [
            row
            for row in report["heuristics"]
            if row.get("key") == "posterior_author_Alpha"
        ]
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertIn("0.1", row["threshold"])
        self.assertIn("0.6667", row["threshold"])
        self.assertIn("Chow", row["source"])
        self.assertEqual(row["verdict"], "inside Inconclusive band")
        combined = " ".join(
            str(row.get(field, "")) for field in ("threshold", "verdict", "source")
        )
        self.assertNotIn("0.85", combined)
        self.assertNotIn("0.15", combined)
        self.assertNotIn("0.85 / 0.15", combined)

        # The old pair must not survive in any decision-bearing registry row.
        for other in report["heuristics"]:
            text = " ".join(
                str(other.get(field, ""))
                for field in ("threshold", "verdict", "source")
            )
            self.assertNotIn("0.85 / 0.15", text)
            if other.get("key") == "posterior_author_Alpha":
                self.assertNotIn("0.85", text)


if __name__ == "__main__":
    unittest.main()
