"""Milestone 4 report tests: verdict ladder, skills, job fit and the verifier.

Every decided value has to stay ``Inconclusive``/null unless a resolving
code-or-commit anchor and a verbatim answer quote back it.  These tests build
the recorded-turn state directly so each ladder rung is exercised in isolation.
"""

import types
import unittest

from interviewer.engine.state import TurnRecord
from interviewer.evidence.store import EvidenceError
from interviewer.evidence.verify import verify_reply
from interviewer.heuristics import ALL, Features, chow_thresholds, constant_value
from interviewer.report.jobfit import job_fit
from interviewer.report.report import build_report
from interviewer.report.skills import skill_levels
from interviewer.report.verdict import (
    AUTHOR,
    INCONCLUSIVE,
    NOT_AUTHOR,
    overall_verdict,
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
JD_QUOTE = "- SQL: you can write queries with joins, grouping and subqueries."
REQUIREMENT_TEXT = "SQL queries"


class _Object(object):
    def __init__(self, value):
        self.value = dict(value)

    def to_json(self):
        return dict(self.value)


class FakeStore(object):
    """Minimal store that resolves only what it was told about."""

    def __init__(self, answers=None, jd_quotes=None, files=None):
        self.answers = dict(answers or {})
        self.jd_quotes = list(jd_quotes or ())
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
        elif kind == "job_description":
            quote = item.get("quote")
            if not isinstance(quote, str) or quote not in self.jd_quotes:
                raise EvidenceError("the quote is not in the job description")
        else:
            raise EvidenceError("unsupported evidence type")
        return item

    def answer(self, number, quote):
        item = {"type": "answer", "turn": number, "quote": quote}
        return _Object(self.resolve(item))

    def job_description(self, quote):
        item = {"type": "job_description", "quote": quote}
        return _Object(self.resolve(item))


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
    requirement_ids=(),
    quotes=(),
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
        "requirement_ids": tuple(requirement_ids),
        "quotes": list(quotes),
    }


def turn(
    number=1,
    project_name="Alpha",
    area="understanding",
    answer=ANSWER,
    grade=None,
    anchor=ANCHOR,
    target=2,
    requirement_ids=(),
):
    return TurnRecord(
        turn=number,
        question="",
        area=area,
        project=project_name,
        target_level=target,
        answer=answer,
        grade=grade if grade is not None else grade_for(
            project_name=project_name,
            area=area,
            target=target,
            requirement_ids=requirement_ids,
        ),
        anchor=dict(anchor) if anchor is not None else None,
        requirement_ids=tuple(requirement_ids),
    )


def state(projects=(), turns=(), requirements=(), belief=None, store=None):
    st = types.SimpleNamespace(
        projects=list(projects),
        turns=list(turns),
        requirements=list(requirements),
        belief=belief,
        store=store,
        interview_state=types.SimpleNamespace(
            last_best_eig=None, asked_count=len(turns), early_stop=False
        ),
    )
    st._features = lambda: Features()
    st._manipulation_items = lambda: []
    return st


def _resolvable(store, evidence):
    for item in evidence:
        store.resolve(item)


class VerdictLadderTest(unittest.TestCase):
    def test_zero_turns_is_inconclusive(self):
        report = build_report(state([project()], []))
        self.assertEqual(report["verdict"], INCONCLUSIVE)
        self.assertEqual(report["projects"][0]["verdict"], INCONCLUSIVE)
        self.assertEqual(report["evidence"], [])

    def test_empty_answers_are_inconclusive(self):
        turns = [turn(number=n, answer="") for n in (1, 2, 3)]
        report = build_report(state([project()], turns, store=FakeStore()))
        self.assertEqual(report["verdict"], INCONCLUSIVE)
        self.assertEqual(report["projects"][0]["verdict"], INCONCLUSIVE)

    def test_null_repo_is_inconclusive(self):
        decision = project_verdict(
            project(repo=None),
            FakeBelief({"Alpha": 0.99}),
            [turn(grade=grade_for(level=3, disclosure="not_author"))],
            FakeStore(),
        )
        self.assertEqual(decision["verdict"], INCONCLUSIVE)

    def test_no_graded_answer_is_inconclusive(self):
        raw = turn()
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
            project(), FakeBelief({"Alpha": 0.99}), [raw, ungraded], FakeStore()
        )
        self.assertEqual(decision["verdict"], INCONCLUSIVE)

    def test_whole_project_self_disclosure_with_anchor_and_answer_is_not_author(self):
        store = FakeStore(answers={1: ANSWER})
        disclosure_turn = turn(
            grade=grade_for(consistency="not_applicable", disclosure="not_author", outcome="fail")
        )
        decision = project_verdict(
            project(), FakeBelief({"Alpha": 0.5}), [disclosure_turn], store
        )
        self.assertEqual(decision["verdict"], NOT_AUTHOR)
        self.assertEqual(decision["deciding_turn"], 1)
        types_seen = {item.get("type") for item in decision["evidence"]}
        self.assertIn("code", types_seen)
        self.assertIn("answer", types_seen)
        _resolvable(store, decision["evidence"])

    def test_self_disclosure_without_resolving_anchor_stays_inconclusive(self):
        bad = dict(ANCHOR, repo="missing")
        store = FakeStore(answers={1: ANSWER})
        disclosure_turn = turn(
            grade=grade_for(consistency="not_applicable", disclosure="not_author", outcome="fail"),
            anchor=bad,
        )
        decision = project_verdict(
            project(), FakeBelief({"Alpha": 0.5}), [disclosure_turn], store
        )
        self.assertEqual(decision["verdict"], INCONCLUSIVE)

    def test_self_disclosure_with_empty_answer_stays_inconclusive(self):
        store = FakeStore(answers={})
        disclosure_turn = turn(
            answer="",
            grade=grade_for(consistency="not_applicable", disclosure="not_author", outcome="fail"),
        )
        decision = project_verdict(
            project(), FakeBelief({"Alpha": 0.5}), [disclosure_turn], store
        )
        self.assertEqual(decision["verdict"], INCONCLUSIVE)

    def test_author_needs_posterior_above_high_bound(self):
        _low, high = chow_thresholds()
        store = FakeStore(answers={1: ANSWER})
        decision = project_verdict(
            project(), FakeBelief({"Alpha": high + 0.0001}), [turn()], store
        )
        self.assertEqual(decision["verdict"], AUTHOR)
        self.assertEqual(decision["deciding_turn"], 1)
        _resolvable(store, decision["evidence"])

    def test_author_below_high_bound_stays_inconclusive(self):
        _low, high = chow_thresholds()
        decision = project_verdict(
            project(),
            FakeBelief({"Alpha": high - 0.0001}),
            [turn()],
            FakeStore(answers={1: ANSWER}),
        )
        self.assertEqual(decision["verdict"], INCONCLUSIVE)

    def test_author_needs_one_consistent_answer(self):
        for consistency in ("contradicts_code", "unsupported", "not_applicable"):
            with self.subTest(consistency=consistency):
                decision = project_verdict(
                    project(),
                    FakeBelief({"Alpha": 0.99}),
                    [turn(grade=grade_for(consistency=consistency, outcome="fail"))],
                    FakeStore(answers={1: ANSWER}),
                )
                self.assertEqual(decision["verdict"], INCONCLUSIVE)

    def test_author_needs_level_at_least_gate(self):
        for level in (0, 1, None):
            with self.subTest(level=level):
                decision = project_verdict(
                    project(),
                    FakeBelief({"Alpha": 0.99}),
                    [turn(grade=grade_for(level=level))],
                    FakeStore(answers={1: ANSWER}),
                )
                self.assertEqual(decision["verdict"], INCONCLUSIVE)

    def test_author_capped_level_still_meets_gate(self):
        # target 1 caps the effective level at 2, which is still the gate.
        decision = project_verdict(
            project(),
            FakeBelief({"Alpha": 0.99}),
            [turn(grade=grade_for(target=1, level=4), target=1)],
            FakeStore(answers={1: ANSWER}),
        )
        self.assertEqual(decision["verdict"], AUTHOR)

    def test_contradicted_claim_blocks_author(self):
        decision = project_verdict(
            project(claims=[claim("contradicted")]),
            FakeBelief({"Alpha": 0.99}),
            [turn()],
            FakeStore(answers={1: ANSWER}),
        )
        self.assertEqual(decision["verdict"], INCONCLUSIVE)

    def test_contradicting_turn_blocks_author(self):
        contradictory = turn(
            number=2, grade=grade_for(consistency="contradicts_code", outcome="fail")
        )
        decision = project_verdict(
            project(),
            FakeBelief({"Alpha": 0.99}),
            [turn(number=1), contradictory],
            FakeStore(answers={1: ANSWER, 2: ANSWER}),
        )
        self.assertEqual(decision["verdict"], INCONCLUSIVE)

    def test_two_channel_negative_is_not_author(self):
        low, _high = chow_thresholds()
        store = FakeStore(answers={1: ANSWER})
        negative_turn = turn(grade=grade_for(consistency="contradicts_code", outcome="fail"))
        decision = project_verdict(
            project(),
            FakeBelief({"Alpha": low - 0.05}, negatives={"Alpha": True}),
            [negative_turn],
            store,
        )
        self.assertEqual(decision["verdict"], NOT_AUTHOR)
        _resolvable(store, decision["evidence"])

    def test_two_channel_negative_needs_forensic_channel(self):
        low, _high = chow_thresholds()
        decision = project_verdict(
            project(),
            FakeBelief({"Alpha": low - 0.01}, negatives={"Alpha": False}),
            [turn(grade=grade_for(consistency="contradicts_code", outcome="fail"))],
            FakeStore(answers={1: ANSWER}),
        )
        self.assertEqual(decision["verdict"], INCONCLUSIVE)

    def test_two_channel_negative_needs_low_posterior(self):
        low, _high = chow_thresholds()
        decision = project_verdict(
            project(),
            FakeBelief({"Alpha": low + 0.01}, negatives={"Alpha": True}),
            [turn(grade=grade_for(consistency="contradicts_code", outcome="fail"))],
            FakeStore(answers={1: ANSWER}),
        )
        self.assertEqual(decision["verdict"], INCONCLUSIVE)

    def test_thin_evidence_is_inconclusive(self):
        decision = project_verdict(
            project(),
            FakeBelief({}),
            [turn(grade=grade_for(level=1))],
            FakeStore(answers={1: ANSWER}),
        )
        self.assertEqual(decision["verdict"], INCONCLUSIVE)


    def test_a_denial_report_exposes_the_deciding_turn_and_reason(self):
        report = build_report(
            state(
                [project()],
                [turn(grade=grade_for(disclosure="not_author"))],
                belief=FakeBelief({"Alpha": 0.05}),
                store=FakeStore(answers={1: ANSWER}),
            )
        )
        self.assertEqual(report["verdict"], NOT_AUTHOR)
        entry = report["projects"][0]
        self.assertEqual(entry["deciding_turn"], 1)
        self.assertIn("did not write the whole project", entry["reason"])


class OverallVerdictTest(unittest.TestCase):
    def test_any_not_author_wins(self):
        self.assertEqual(
            overall_verdict(
                [
                    {"verdict": AUTHOR},
                    {"verdict": NOT_AUTHOR},
                    {"verdict": INCONCLUSIVE},
                ]
            ),
            NOT_AUTHOR,
        )

    def test_author_without_not_author(self):
        self.assertEqual(
            overall_verdict([{"verdict": INCONCLUSIVE}, {"verdict": AUTHOR}]),
            AUTHOR,
        )

    def test_all_else_inconclusive(self):
        self.assertEqual(
            overall_verdict([{"verdict": INCONCLUSIVE}, {}, "junk"]),
            INCONCLUSIVE,
        )
        self.assertEqual(overall_verdict([]), INCONCLUSIVE)


class SkillLevelTest(unittest.TestCase):
    def test_highest_evidenced_level_per_area_wins(self):
        store = FakeStore(answers={1: ANSWER, 2: ANSWER, 3: ANSWER})
        turns = [
            turn(number=1, grade=grade_for(level=2)),
            turn(number=2, grade=grade_for(level=3), target=3),
            turn(number=3, area="ownership", grade=grade_for(area="ownership", level=1)),
        ]
        skills = skill_levels(state([project()], turns, store=store))
        self.assertEqual(skills["understanding"]["level"], 3)
        self.assertEqual(skills["ownership"]["level"], 1)
        self.assertIsNone(skills["design_reasoning"]["level"])
        self.assertEqual(skills["design_reasoning"]["evidence"], [])
        _resolvable(store, skills["understanding"]["evidence"])

    def test_level_capped_at_target_plus_one_and_four(self):
        store = FakeStore(answers={1: ANSWER, 2: ANSWER})
        turns = [
            turn(number=1, grade=grade_for(target=1, level=4), target=1),
            turn(number=2, area="ownership", grade=grade_for(area="ownership", target=3, level=4), target=3),
        ]
        skills = skill_levels(state([project()], turns, store=store))
        self.assertEqual(skills["understanding"]["level"], 2)
        self.assertEqual(skills["ownership"]["level"], 4)

    def test_null_without_answer_or_anchor(self):
        store = FakeStore(answers={1: ANSWER})
        turns = [
            turn(number=1, answer="", grade=grade_for(level=3), target=3),
            turn(number=2, anchor=dict(ANCHOR, path="missing.py"), grade=grade_for(level=3), target=3),
        ]
        skills = skill_levels(state([project()], turns, store=store))
        self.assertIsNone(skills["understanding"]["level"])
        self.assertEqual(skills["understanding"]["evidence"], [])

    def test_empty_answer_never_yields_a_level(self):
        skills = skill_levels(
            state(
                [project()],
                [turn(answer="   ", grade=grade_for(level=4), target=3)],
                store=FakeStore(),
            )
        )
        for area in ("ownership", "understanding", "design_reasoning"):
            self.assertIsNone(skills[area]["level"])
            self.assertEqual(skills[area]["evidence"], [])

    def test_commit_anchor_is_accepted(self):
        store = FakeStore(answers={1: ANSWER})
        commit_anchor = {"type": "commit", "repo": "alpha", "commit": "abc1234"}
        turns = [turn(number=1, anchor=commit_anchor, grade=grade_for(level=2))]
        skills = skill_levels(state([project()], turns, store=store))
        self.assertEqual(skills["understanding"]["level"], 2)
        _resolvable(store, skills["understanding"]["evidence"])


class JobFitTest(unittest.TestCase):
    def _requirements(self):
        return [
            types.SimpleNamespace(
                id="r1", text="Storage: notes are saved to a file", jd_quote=JD_QUOTE
            ),
            types.SimpleNamespace(id="r2", text="Unit tests", jd_quote=JD_QUOTE),
            types.SimpleNamespace(id="r3", text="Code review", jd_quote=JD_QUOTE),
        ]

    def test_one_entry_per_requirement_in_jd_order(self):
        store = FakeStore(answers={1: ANSWER}, jd_quotes=[JD_QUOTE])
        turns = [
            turn(number=1, requirement_ids=("r1",), grade=grade_for(requirement_ids=("r1",), level=2)),
        ]
        rows = job_fit(self._requirements(), state([project()], turns, store=store))
        self.assertEqual(
            [row["requirement"] for row in rows],
            ["Storage: notes are saved to a file", "Unit tests", "Code review"],
        )
        self.assertEqual(rows[0]["level"], 2)
        self.assertIsNone(rows[1]["level"])
        self.assertIsNone(rows[2]["level"])

    def test_sql_requirement_needs_sql_substantiation(self):
        # M6: a linked turn alone is not enough.  The answer must prove the
        # requirement's own technology, not just talk about storage.
        sql = types.SimpleNamespace(
            id="r1", text="SQL queries against a relational database", jd_quote=JD_QUOTE
        )
        requirements = [sql, self._requirements()[1], self._requirements()[2]]
        unproven = job_fit(
            requirements,
            state(
                [project()],
                [
                    turn(
                        number=1,
                        requirement_ids=("r1",),
                        grade=grade_for(requirement_ids=("r1",), level=2),
                    )
                ],
                store=FakeStore(answers={1: ANSWER}, jd_quotes=[JD_QUOTE]),
            ),
        )
        self.assertIsNone(unproven[0]["level"])
        self.assertEqual(
            [item.get("type") for item in unproven[0]["evidence"]],
            ["job_description"],
        )

        sql_answer = (
            "I wrote SQL joins with a subquery and grouped the rows in a "
            "relational database before exporting the report."
        )
        proven = job_fit(
            requirements,
            state(
                [project()],
                [
                    turn(
                        number=1,
                        answer=sql_answer,
                        requirement_ids=("r1",),
                        grade=grade_for(requirement_ids=("r1",), level=2),
                    )
                ],
                store=FakeStore(answers={1: sql_answer}, jd_quotes=[JD_QUOTE]),
            ),
        )
        self.assertEqual(proven[0]["level"], 2)
        types_seen = {item.get("type") for item in proven[0]["evidence"]}
        self.assertEqual(types_seen, {"code", "answer", "job_description"})

    def test_null_entries_keep_requirement_and_jd_quote(self):
        store = FakeStore(jd_quotes=[JD_QUOTE])
        rows = job_fit(self._requirements(), state([project()], [], store=store))
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertIsNone(row["level"])
            self.assertTrue(row["requirement"])
            quotes = [
                item.get("quote")
                for item in row["evidence"]
                if item.get("type") == "job_description"
            ]
            self.assertEqual(quotes, [JD_QUOTE])

    def test_level_needs_anchor_and_answer(self):
        store = FakeStore(answers={1: ANSWER}, jd_quotes=[JD_QUOTE])
        turns = [
            turn(number=1, requirement_ids=("r2",), anchor=dict(ANCHOR, repo="missing"),
                 grade=grade_for(requirement_ids=("r2",), level=3), target=3),
        ]
        rows = job_fit(self._requirements(), state([project()], turns, store=store))
        self.assertIsNone(rows[1]["level"])

    def test_empty_answer_never_yields_a_level(self):
        store = FakeStore(jd_quotes=[JD_QUOTE])
        turns = [
            turn(number=1, answer="", requirement_ids=("r1",),
                 grade=grade_for(requirement_ids=("r1",), level=4), target=3),
        ]
        rows = job_fit(self._requirements(), state([project()], turns, store=store))
        self.assertIsNone(rows[0]["level"])


class ReportHeuristicsTest(unittest.TestCase):
    def test_every_project_posterior_row_is_present_and_complete(self):
        belief = FakeBelief({"Alpha": 0.91, "Beta": 0.30})
        report = build_report(
            state(
                [project(), project("Beta", repo="beta")],
                [turn()],
                belief=belief,
                store=FakeStore(answers={1: ANSWER}),
            )
        )
        rows = {row.get("key"): row for row in report["heuristics"]}
        for name in ("Alpha", "Beta"):
            key = "posterior_author_%s" % name
            self.assertIn(key, rows)
            row = rows[key]
            raw = row.get("raw_value")
            self.assertIsNotNone(raw)
            self.assertTrue(isinstance(raw, (int, float)) or (isinstance(raw, str) and raw.strip()))
            for field in ("threshold", "verdict", "source"):
                self.assertIsInstance(row.get(field), str)
                self.assertTrue(row[field].strip())

    def test_posterior_row_without_value_is_non_empty_text(self):
        report = build_report(
            state([project()], [], belief=None, store=FakeStore())
        )
        rows = {row.get("key"): row for row in report["heuristics"]}
        row = rows["posterior_author_Alpha"]
        self.assertIsInstance(row["raw_value"], str)
        self.assertTrue(row["raw_value"].strip())
        self.assertTrue(row["verdict"].strip())

    def test_every_report_heuristic_row_has_required_text(self):
        report = build_report(
            state([project()], [turn()], belief=FakeBelief({"Alpha": 0.5}),
                  store=FakeStore(answers={1: ANSWER}))
        )
        self.assertTrue(report["heuristics"])
        for row in report["heuristics"]:
            self.assertTrue(str(row.get("name") or "").strip())
            raw = row.get("raw_value")
            self.assertIsNotNone(raw)
            for field in ("threshold", "verdict", "source"):
                self.assertIsNotNone(row.get(field), (field, row))
                if isinstance(row.get(field), str):
                    self.assertTrue(row[field].strip(), (field, row))
        keys = {row.get("key") for row in report["heuristics"]}
        for key in ("posterior_author_Alpha",):
            self.assertIn(key, keys)

    def test_rank_ownership_constants_are_registered_and_reported(self):
        registered = {heuristic.key: heuristic for heuristic in ALL}
        report = build_report(
            state([project()], [turn()], belief=FakeBelief({"Alpha": 0.5}),
                  store=FakeStore(answers={1: ANSWER}))
        )
        reported = {row.get("name"): row for row in report["heuristics"]}
        expected = {
            "rank_ownership_author": (2, "Rank ownership author"),
            "rank_ownership_inconclusive": (1, "Rank ownership inconclusive"),
            "rank_ownership_not_author": (0, "Rank ownership not author"),
        }
        for key, (value, name) in expected.items():
            self.assertIn(key, registered)
            self.assertIn(name, reported)
            self.assertEqual(registered[key].threshold, value)
            self.assertEqual(constant_value(key), value)
            self.assertTrue(reported[name]["source"].strip())
            self.assertTrue(reported[name]["verdict"].strip())


class EvidenceVerifierTest(unittest.TestCase):
    def _store(self):
        return FakeStore(answers={1: ANSWER}, jd_quotes=[JD_QUOTE])

    def _report(self, code=None, answer=None):
        code = dict(code or ANCHOR)
        answer = dict(answer or {"type": "answer", "turn": 1, "quote": ANSWER})
        jd = {"type": "job_description", "quote": JD_QUOTE}
        return {
            "verdict": AUTHOR,
            "evidence": [dict(code), dict(answer)],
            "summary": "Author: Alpha is supported by a consistent code-level answer.",
            "projects": [
                {
                    "name": "Alpha",
                    "repo": "alpha",
                    "verdict": AUTHOR,
                    "evidence": [dict(code), dict(answer)],
                }
            ],
            "skills": {
                "ownership": {"level": 2, "evidence": [dict(code), dict(answer)]},
                "understanding": {"level": None, "evidence": []},
                "design_reasoning": {"level": None, "evidence": []},
            },
            "job_fit": [
                {"requirement": REQUIREMENT_TEXT, "level": 2,
                 "evidence": [jd, dict(code), dict(answer)]}
            ],
            "heuristics": [],
        }

    def test_correct_report_passes_with_zero_downgrades(self):
        store = self._store()
        verified, downgrades = verify_reply(
            "report", self._report(), store, [turn()]
        )
        self.assertEqual(downgrades, [])
        self.assertEqual(verified["verdict"], AUTHOR)
        self.assertEqual(verified["skills"]["ownership"]["level"], 2)
        self.assertEqual(verified["job_fit"][0]["level"], 2)

    def test_fabricated_code_span_is_dropped_and_downgraded(self):
        store = self._store()
        bad_code = dict(ANCHOR, start_line=50, end_line=60)
        verified, downgrades = verify_reply(
            "report", self._report(code=bad_code), store, [turn()]
        )
        self.assertTrue(downgrades)
        self.assertNotIn("code", {item.get("type") for item in verified["evidence"]})
        self.assertEqual(verified["verdict"], INCONCLUSIVE)
        self.assertEqual(verified["projects"][0]["verdict"], INCONCLUSIVE)
        self.assertIsNone(verified["skills"]["ownership"]["level"])
        self.assertIsNone(verified["job_fit"][0]["level"])
        for item in verified["evidence"]:
            store.resolve(item)

    def test_fabricated_answer_quote_is_dropped_and_downgraded(self):
        store = self._store()
        bad_answer = {"type": "answer", "turn": 1, "quote": "I invented this sentence."}
        verified, downgrades = verify_reply(
            "report", self._report(answer=bad_answer), store, [turn()]
        )
        self.assertTrue(downgrades)
        self.assertNotIn("answer", {item.get("type") for item in verified["evidence"]})
        self.assertEqual(verified["verdict"], INCONCLUSIVE)
        self.assertEqual(verified["projects"][0]["verdict"], INCONCLUSIVE)
        self.assertIsNone(verified["skills"]["ownership"]["level"])
        self.assertIsNone(verified["job_fit"][0]["level"])


if __name__ == "__main__":
    unittest.main()
