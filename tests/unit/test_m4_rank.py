"""Milestone 4 ranking tests: pure, deterministic evidence-only ordering."""

import copy
import json
import os
import subprocess
import sys
import time
import types
import unittest

from interviewer.ingest.jd import load_jd, requirements as jd_requirements
from interviewer.ranking.rank import rank, score_key

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
JD_PATH = os.path.join(ROOT, "ranking", "job_description.md")
JD = {"path": JD_PATH}
REQS = tuple(jd_requirements(load_jd(JD_PATH)))
REQ_TEXT = REQS[0].text
_REQ1 = types.SimpleNamespace(
    id="r1", text="SQL: you can write queries with joins and grouping", priority="must"
)
_REQ2 = types.SimpleNamespace(
    id="r2", text="Unit tests for the storage layer", priority="must"
)
_REQ_NICE = types.SimpleNamespace(
    id="r3", text="Code review of a teammate's change", priority="nice"
)


def evidence():
    return {"type": "code", "repo": "alpha", "path": "core.py", "start_line": 1, "end_line": 2}


def skill(level, backed=True):
    return {"level": level, "evidence": [evidence()] if backed and level is not None else []}


def project(name="Alpha", repo="alpha", verdict="Author", backed=True):
    return {
        "name": name,
        "repo": repo,
        "verdict": verdict,
        "evidence": [evidence()] if backed and verdict != "Inconclusive" else [],
    }


def job_fit_entry(text, level=None, backed=True):
    return {
        "requirement": text,
        "level": level,
        "evidence": [evidence()] if backed and level is not None else [],
    }


def report(
    verdict="Author",
    projects=None,
    skills=None,
    job_fit=None,
    summary="",
    backed=True,
):
    return {
        "verdict": verdict,
        "evidence": [evidence()] if backed and verdict != "Inconclusive" else [],
        "summary": summary,
        "projects": list(projects) if projects is not None else [project(verdict=verdict, backed=backed)],
        "skills": dict(skills) if skills is not None else {
            "ownership": skill(2, backed),
            "understanding": skill(2, backed),
            "design_reasoning": skill(None, backed),
        },
        "job_fit": list(job_fit) if job_fit is not None else [],
        "heuristics": [],
    }


def entry(candidate, rep):
    return {"candidate": candidate, "report": rep}


class RankOrderingTest(unittest.TestCase):
    def test_inconclusive_ranks_above_not_author(self):
        result = rank(
            JD,
            [
                entry("candidate_a", report(verdict="Not Author")),
                entry("candidate_b", report(verdict="Inconclusive")),
            ],
        )["ranking"]
        self.assertEqual([row["candidate"] for row in result], ["candidate_b", "candidate_a"])

    def test_author_ranks_above_inconclusive(self):
        result = rank(
            JD,
            [
                entry("candidate_a", report(verdict="Inconclusive")),
                entry("candidate_b", report(verdict="Author")),
            ],
        )["ranking"]
        self.assertEqual([row["candidate"] for row in result], ["candidate_b", "candidate_a"])

    def test_author_without_evidence_counts_as_inconclusive(self):
        backed = report(verdict="Author")
        empty = report(verdict="Author", backed=False)
        self.assertEqual(score_key(empty, REQS)[0], 1)
        self.assertEqual(score_key(backed, REQS)[0], 2)

    def test_identical_reports_sort_by_candidate_id(self):
        result = rank(
            JD,
            [
                entry("candidate_c", report()),
                entry("candidate_a", report()),
                entry("candidate_b", report()),
            ],
        )["ranking"]
        self.assertEqual(
            [row["candidate"] for row in result],
            ["candidate_a", "candidate_b", "candidate_c"],
        )

    def test_permuted_reports_give_the_same_ranking(self):
        reports = [
            entry(
                "candidate_01",
                report(
                    verdict="Author",
                    job_fit=[job_fit_entry(REQS[0].text, 3), job_fit_entry(REQS[1].text, 2)],
                ),
            ),
            entry(
                "candidate_02",
                report(
                    verdict="Inconclusive",
                    projects=[project(verdict="Inconclusive")],
                    job_fit=[job_fit_entry(REQS[0].text, 2)],
                ),
            ),
            entry(
                "candidate_03",
                report(
                    verdict="Not Author",
                    projects=[project(verdict="Not Author")],
                    job_fit=[job_fit_entry(REQS[0].text, 1)],
                ),
            ),
        ]
        baseline = rank(JD, reports)
        self.assertEqual(baseline, rank(JD, list(reversed(reports))))
        self.assertEqual(
            baseline,
            rank(JD, [reports[1], reports[2], reports[0]]),
        )

    def test_repeated_calls_are_byte_identical(self):
        reports = [
            entry("candidate_01", report(job_fit=[job_fit_entry(REQS[0].text, 3)])),
            entry("candidate_02", report(verdict="Inconclusive")),
            entry("candidate_03", report(verdict="Not Author")),
        ]
        payloads = {
            json.dumps(rank(JD, reports), sort_keys=True) for _ in range(5)
        }
        self.assertEqual(len(payloads), 1)

    def test_malformed_report_keeps_lowest_key_and_stays_in_ranking(self):
        good = report(job_fit=[job_fit_entry(REQS[0].text, 4)])
        malformed = {"verdict": "Author"}
        result = rank(
            JD,
            [entry("candidate_good", good), entry("candidate_bad", malformed)],
        )["ranking"]
        self.assertEqual(
            [row["candidate"] for row in result], ["candidate_good", "candidate_bad"]
        )
        self.assertIn("malformed", result[-1]["reason"])
        self.assertEqual(score_key(malformed, REQS), (0, 0.0, 0.0, 0.0, 0.0))

    def test_empty_reports_give_empty_ranking(self):
        self.assertEqual(rank(JD, []), {"ranking": []})

    def test_missing_job_description_still_ranks(self):
        result = rank({}, [entry("candidate_01", report()), entry("candidate_02", report())])
        self.assertEqual(len(result["ranking"]), 2)


class RankInvariantTest(unittest.TestCase):
    def test_longer_prose_does_not_gain_rank(self):
        base = report(
            verdict="Inconclusive",
            projects=[project(verdict="Inconclusive")],
            summary="Thin evidence.",
            job_fit=[job_fit_entry(REQS[0].text, 2)],
        )
        padded = copy.deepcopy(base)
        padded["summary"] = "Thin evidence. " * 400
        padded["explanation"] = "fluent prose " * 500
        padded["projects"][0]["name"] = "Alpha " * 80
        self.assertEqual(score_key(base, REQS), score_key(padded, REQS))
        result = rank(
            JD, [entry("candidate_a", base), entry("candidate_b", padded)]
        )["ranking"]
        self.assertEqual(
            [row["candidate"] for row in result], ["candidate_a", "candidate_b"]
        )

    def test_evidence_free_project_does_not_raise_the_key(self):
        base = report(job_fit=[job_fit_entry(REQS[0].text, 2)])
        padded = copy.deepcopy(base)
        padded["projects"].append(
            {"name": "Ghost", "repo": None, "verdict": "Inconclusive", "evidence": []}
        )
        self.assertEqual(score_key(base, REQS), score_key(padded, REQS))

    def test_extra_repo_project_cannot_raise_the_key(self):
        base = report(job_fit=[job_fit_entry(REQS[0].text, 2)])
        padded = copy.deepcopy(base)
        padded["projects"].append(
            {"name": "Ghost", "repo": "ghost", "verdict": "Inconclusive", "evidence": []}
        )
        self.assertLessEqual(score_key(padded, REQS), score_key(base, REQS))


class JobFitMatchTest(unittest.TestCase):
    def test_normalized_text_match_counts_the_level(self):
        rep = report(job_fit=[job_fit_entry("  SQL:   you can write queries with joins and grouping ", 3)])
        key = score_key(rep, [_REQ1])
        self.assertEqual(key[1], 3.0)

    def test_jaccard_at_threshold_matches(self):
        # 5 shared tokens out of 9 -> 0.555 >= 0.5
        rep = report(job_fit=[job_fit_entry("SQL queries with joins grouping", 2)])
        key = score_key(rep, [_REQ1])
        self.assertEqual(key[1], 2.0)

    def test_jaccard_below_threshold_does_not_match(self):
        rep = report(job_fit=[job_fit_entry("SQL", 4)])
        key = score_key(rep, [_REQ1])
        self.assertEqual(key[1], 0.0)

    def test_unmatched_entries_are_ignored(self):
        rep = report(job_fit=[job_fit_entry("Operate a forklift", 4)])
        self.assertEqual(score_key(rep, [_REQ1])[1], 0.0)

    def test_duplicate_entries_cannot_inflate_a_mean(self):
        base = report(
            job_fit=[job_fit_entry(_REQ1.text, 2), job_fit_entry(_REQ2.text, None)]
        )
        inflated = report(
            job_fit=[
                job_fit_entry(_REQ1.text, 2),
                job_fit_entry(_REQ2.text, None),
                job_fit_entry(_REQ1.text, 4),
            ]
        )
        self.assertEqual(score_key(base, [_REQ1, _REQ2]), score_key(inflated, [_REQ1, _REQ2]))
        self.assertEqual(score_key(inflated, [_REQ1, _REQ2])[1], 1.0)

    def test_nice_to_have_is_a_later_key_position(self):
        rep = report(
            job_fit=[job_fit_entry(_REQ_NICE.text, 4), job_fit_entry(_REQ1.text, 2)]
        )
        key = score_key(rep, [_REQ1, _REQ_NICE])
        self.assertEqual(key[1], 2.0)
        self.assertEqual(key[3], 4.0)

    def test_level_without_evidence_counts_as_null(self):
        rep = report(job_fit=[job_fit_entry(_REQ1.text, 4, backed=False)])
        self.assertEqual(score_key(rep, [_REQ1])[1], 0.0)


class RankIsolationTest(unittest.TestCase):
    def test_rank_imports_no_llm_module_in_a_fresh_process(self):
        code = (
            "import sys\n"
            "from interviewer.ranking.rank import rank, score_key\n"
            "loaded = sorted(name for name in sys.modules if name.startswith('interviewer.llm'))\n"
            "print(','.join(loaded))\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(done.returncode, 0, done.stderr.decode("utf-8", "replace"))
        self.assertEqual(done.stdout.decode("utf-8").strip(), "")

    def test_two_hundred_calls_under_two_seconds(self):
        reports = [
            entry(
                "candidate_%02d" % index,
                report(job_fit=[job_fit_entry(REQS[0].text, 2)]),
            )
            for index in range(1, 7)
        ]
        started = time.perf_counter()
        for _ in range(200):
            rank(JD, reports)
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 2.0, "200 rank calls took %.3f s" % elapsed)


if __name__ == "__main__":
    unittest.main()
