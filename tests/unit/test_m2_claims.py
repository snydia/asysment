"""Claim extraction, deterministic typing and the conservative checks (DESIGN 4.6)."""

import types
import unittest

import m2support
from interviewer.brief.claims import classify_claim, extract_claims, verify_claim, _stated_count
from interviewer.evidence.model import Claim
from interviewer.util.text import normalize_ws


def _project(bullets, name="Example"):
    return types.SimpleNamespace(name=name, bullets=["- " + bullet for bullet in bullets])


def _facts(test_count, **overrides):
    facts = {
        "repo": "example",
        "file_lines": {"tests/test_example.py": 40},
        "test_files": ["tests/test_example.py"],
        "first_test_line": 1,
        "test_count": test_count,
        "build_status": "unknown",
    }
    facts.update(overrides)
    return facts


def _single(text, facts):
    claims = extract_claims(_project([text]), facts)
    assert len(claims) == 1, claims
    return claims[0]


class CountCheckTest(unittest.TestCase):
    def test_count_match_is_verified_and_carries_code_evidence(self):
        claims = extract_claims(
            _project(["Wrote 61 unittest tests and added a Markdown export."]), _facts(61)
        )
        self.assertEqual(
            [claim.text for claim in claims],
            ["Wrote 61 unittest tests", "added a Markdown export."],
        )
        claim = claims[0]
        self.assertEqual(claim.claim_type, "count")
        self.assertEqual(claim.status, "verified")
        self.assertTrue(any(item.kind == "code" for item in claim.evidence))
        self.assertTrue(any(item.kind == "resume" for item in claim.evidence))

    def test_count_inside_ten_percent_is_verified(self):
        self.assertEqual(_single("Wrote 61 unit tests.", _facts(56)).status, "verified")

    def test_count_outside_tolerance_but_above_half_is_unverifiable(self):
        self.assertEqual(_single("Wrote 61 unit tests.", _facts(50)).status, "unverifiable")

    def test_count_below_half_is_contradicted_by_the_failed_check(self):
        claim = _single("Wrote 61 unit tests.", _facts(5))
        self.assertEqual(claim.status, "contradicted")
        self.assertIn("observed 5", claim.check)

    def test_run_output_count_is_used_when_the_ast_finds_none(self):
        facts = _facts(0, run_test_count=68, test_files=[])
        self.assertEqual(_single("Ran 68 tests.", facts).status, "verified")

    def test_number_word_and_hash_counts(self):
        self.assertEqual(_single("# tests 27", _facts(27)).status, "verified")
        self.assertEqual(_single("Wrote 30 unit tests with the Node.js test runner.", _facts(30)).status, "verified")

    def test_digits_inside_identifiers_are_not_stated_counts(self):
        cases = {
            "Built the GTK4 UI and 12 tests.": 12,
            "Shipped an HTML5 frontend and 25 tests.": 25,
            "Wrote C++17 code and 9 tests.": 9,
            "Built C#7 tools with 8 tests.": 8,
            "Added 40 unit tests.": 40,
            "Ran 1,234 tests.": 1234,
        }
        for text, expected in cases.items():
            self.assertEqual(_stated_count(text), expected, text)


class CoverageIsNeverACountTest(unittest.TestCase):
    def test_percentages_are_not_stated_counts(self):
        for text in (
            "100% unit test coverage of the hash table.",
            "95% test coverage from unit and API tests.",
            "95 percent coverage from unit tests",
        ):
            self.assertIsNone(_stated_count(text), text)

    def test_coverage_claims_are_unverifiable_not_contradicted(self):
        for text in (
            "100% unit test coverage of the hash table.",
            "95% test coverage from unit and API tests.",
        ):
            claim = _single(text, _facts(3))
            self.assertEqual(claim.claim_type, "test_coverage")
            self.assertEqual(claim.status, "unverifiable")

    def test_failed_build_only_contradicts_a_claim_that_says_the_tests_pass(self):
        passing = _single("All tests pass, with 100% coverage.", _facts(3, build_status="failure"))
        self.assertEqual(passing.claim_type, "test_coverage")
        self.assertEqual(passing.status, "contradicted")
        quiet = _single("100% unit test coverage of the hash table.", _facts(3, build_status="failure"))
        self.assertEqual(quiet.status, "unverifiable")


class TechnologyCheckTest(unittest.TestCase):
    def _facts(self):
        return _facts(
            0,
            languages={"python": 18},
            imports=["import os"],
            build_files=["pyproject.toml"],
            language_file={"python": "app.py"},
            file_lines={"app.py": 30},
        )

    def test_every_named_technology_evidenced_is_verified(self):
        claim = _single(
            "Built a Python command-line tool using only the standard library.", self._facts()
        )
        self.assertEqual(claim.claim_type, "technology")
        self.assertEqual(claim.status, "verified")
        self.assertIn("python", claim.check)

    def test_missing_evidence_for_one_named_technology_stays_unverifiable(self):
        claim = _single("Uses Python and Redis for caching.", self._facts())
        self.assertEqual(claim.claim_type, "technology")
        self.assertEqual(claim.status, "unverifiable")

    def test_feature_and_bugfix_claims_are_unverifiable_in_m2(self):
        for text, expected in (
            ("Added pause and touch controls.", "feature"),
            ("Found and fixed a stack buffer overflow.", "bugfix"),
            ("Benchmarked at 3.6 million reads/sec.", "performance"),
        ):
            claim = _single(text, self._facts())
            self.assertEqual(claim.claim_type, expected, text)
            self.assertEqual(claim.status, "unverifiable")


class AtomicClaimsTest(unittest.TestCase):
    def test_semicolon_split_only_when_both_halves_keep_a_finite_verb(self):
        split = extract_claims(_project(["Built the API; wrote 52 tests."]), _facts(52))
        self.assertEqual([claim.text for claim in split], ["Built the API", "wrote 52 tests."])
        whole = extract_claims(_project(["Built the API; a small demo."]), _facts(52))
        self.assertEqual(len(whole), 1)
        self.assertEqual(whole[0].text, "Built the API; a small demo.")

    def test_resume_quote_is_copied_from_the_raw_bullet(self):
        bullet = "Wrote 30 unit tests with the Node.js test runner."
        claim = _single(bullet, _facts(30))
        self.assertEqual(normalize_ws(claim.resume_quote), bullet)


class ConservativeRuleTest(unittest.TestCase):
    def test_builder_only_upgrades_through_a_deterministic_check(self):
        built = _single("Built a fast key-value store.", _facts(3))
        self.assertEqual(built.status, "unverifiable")
        pre_set = Claim(project="P", text="Built a fast key-value store.", status="verified")
        # verify_claim itself never invents a check, so an unchecked claim keeps
        # whatever status the builder gave it.  This pins the split between the
        # conservative builder and the check application.
        self.assertEqual(verify_claim(pre_set, _facts(3)).status, "verified")


class RealResumeClaimsTest(unittest.TestCase):
    def _claims(self, candidate, project_name):
        session, _params = m2support.new_session(m2support.candidate(candidate))
        project = [item for item in session.projects if item.name == project_name][0]
        return project, dict((claim.text, claim) for claim in project.claims)

    def test_candidate_01_counts_and_technologies(self):
        _project_obj, claims = self._claims("candidate_01", "selfchat")
        count = [claim for text, claim in claims.items() if text.startswith("Wrote 61")][0]
        self.assertEqual(count.status, "verified")
        tech = [claim for text, claim in claims.items() if text.startswith("Wrote a Python")][0]
        self.assertEqual(tech.claim_type, "technology")
        self.assertEqual(tech.status, "verified")

    def test_candidate_02_campus_eats_count(self):
        project, claims = self._claims("candidate_02", "Campus Eats")
        self.assertEqual(project.index.test_count(), 52)
        count = [claim for text, claim in claims.items() if text.startswith("Wrote 52")][0]
        self.assertEqual(count.status, "verified")

    def test_candidate_04_coverage_is_unverifiable_and_the_count_verifies(self):
        _project_obj, claims = self._claims("candidate_04", "Jotter API")
        coverage = [claim for text, claim in claims.items() if "coverage" in text][0]
        self.assertEqual(coverage.claim_type, "test_coverage")
        self.assertEqual(coverage.status, "unverifiable")
        other, other_claims = self._claims("candidate_04", "logtally")
        count = [claim for text, claim in other_claims.items() if text.startswith("8 unit tests")][0]
        self.assertEqual(count.status, "verified")

    def test_candidate_06_coverage_and_failed_build(self):
        project, claims = self._claims("candidate_06", "emberkv")
        self.assertEqual(project.build_status, "failure")
        coverage = [claim for text, claim in claims.items() if "coverage" in text][0]
        self.assertEqual(coverage.status, "unverifiable")

    def test_no_claim_is_verified_without_code_evidence(self):
        for candidate in ("candidate_01", "candidate_02", "candidate_03"):
            session, _params = m2support.new_session(m2support.candidate(candidate))
            for claim in session.claims:
                if claim.status in ("verified", "contradicted"):
                    self.assertTrue(
                        any(item.kind in ("code", "commit", "build") for item in claim.evidence),
                        claim,
                    )


class StatedCountAdjacencyTest(unittest.TestCase):
    def test_a_version_number_is_not_the_stated_count(self):
        self.assertEqual(_stated_count("Built HTTP/1.1 API with 52 tests"), 52)
        claim = _single("Built HTTP/1.1 API with 52 tests", _facts(52))
        self.assertEqual(claim.claim_type, "count")
        self.assertEqual(claim.status, "verified")

    def test_a_year_is_not_the_stated_count(self):
        self.assertIsNone(_stated_count("Built in 2026 with a unit test suite"))
        self.assertEqual(
            _single("Built in 2026 with a unit test suite", _facts(3)).status,
            "unverifiable",
        )

    def test_allowed_adjacent_forms(self):
        cases = {
            "Wrote 61 tests": 61,
            "tests: 27": 27,
            "# tests 27": 27,
            "Ran 68 tests": 68,
            "52 passed, 0 failed": 52,
            "Wrote 27 unit and API tests": 27,
        }
        for text, expected in cases.items():
            self.assertEqual(_stated_count(text), expected, text)

    def test_percent_version_and_bare_numbers_are_rejected(self):
        for text in (
            "100% unit test coverage",
            "95 percent coverage from unit tests",
            "Improved latency 3.12x in the test harness",
            "Built in 1999 with tests",
        ):
            self.assertIsNone(_stated_count(text), text)


class FailedBuildContradictionTest(unittest.TestCase):
    def test_a_failed_build_contradicts_any_tests_pass_claim(self):
        for text in (
            "All tests pass.",
            "Tests pass in CI.",
            "Wrote 52 tests and all tests pass.",
            "The suite passes in CI.",
        ):
            facts = _facts(52, build_status="failure")
            claim = _single(text, facts)
            self.assertEqual(claim.status, "contradicted", text)

    def test_a_failed_build_does_not_contradict_a_plain_count(self):
        claim = _single("Wrote 52 unit tests.", _facts(52, build_status="failure"))
        self.assertEqual(claim.status, "verified")


class CompoundTechnologyClaimTest(unittest.TestCase):
    def _facts(self):
        return _facts(
            0,
            languages={"python": 4, "javascript": 2},
            imports=["import os"],
            build_files=[],
            language_file={"python": "app.py", "javascript": "web/app.js"},
            file_lines={"app.py": 30, "web/app.js": 20},
        )

    def test_a_scope_word_duration_or_absence_keeps_a_technology_claim_unverifiable(self):
        for text in (
            "Built the complete backend of a canteen ordering system in plain Java with no "
            "external libraries: menu, orders, wallet payments and a REST API.",
            "Built a task board from scratch over three months, with a Node.js "
            "REST API and a plain JavaScript front end, using no frameworks or libraries.",
            "Built a 2D canvas game in plain JavaScript with no libraries, no build step and "
            "no image files.",
        ):
            claim = _single(text, self._facts())
            self.assertEqual(claim.claim_type, "technology", text)
            self.assertEqual(claim.status, "unverifiable", text)

    def test_typescript_and_c_are_technologies(self):
        facts = _facts(
            0,
            languages={"typescript": 3},
            imports=[], build_files=[],
            language_file={"typescript": "web/app.ts", "c": "src/core.c"},
            file_lines={"web/app.ts": 20, "src/core.c": 15},
        )
        for text, expected in (
            ("Built the front end in plain TypeScript.", "typescript"),
            ("Wrote a C parser using only the standard library.", "c"),
        ):
            claim = _single(text, facts)
            self.assertEqual(claim.claim_type, "technology", text)
            self.assertEqual(claim.status, "verified", text)
            self.assertIn(expected, claim.check)

    def test_c_does_not_match_inside_c_plus_plus(self):
        facts = _facts(
            0,
            languages={"cpp": 2},
            imports=[], build_files=[],
            language_file={"cpp": "src/main.cpp"},
            file_lines={"src/main.cpp": 20},
        )
        claim = _single("Built a C++ engine in plain C++.", facts)
        self.assertEqual(claim.claim_type, "technology")
        self.assertIn("cpp", claim.check)
        self.assertNotIn(",c", claim.check)

    def test_hard_coded_anchors_verify_a_pure_technology_claim(self):
        facts = _facts(
            0,
            languages={"python": 2},
            imports=["import sqlite3", "import docker"],
            build_files=["Dockerfile", "schema.sql", "web/index.html", "web/style.css"],
            language_file={"python": "app.py"},
            file_lines={
                "app.py": 20,
                "schema.sql": 10,
                "web/index.html": 8,
                "web/style.css": 6,
                "Dockerfile": 5,
            },
        )
        for text, needle in (
            ("Stores data in SQLite.", "sqlite"),
            ("Ships in Docker.", "docker"),
            ("Serves HTML and CSS.", "html"),
            ("Uses SQL.", "sql"),
        ):
            claim = _single(text, facts)
            self.assertEqual(claim.status, "verified", text)
            self.assertIn(needle, claim.check, text)


class ExtractClaimsWithoutFactsTest(unittest.TestCase):
    def test_only_the_project_is_enough(self):
        project = types.SimpleNamespace(
            name="Example",
            bullets=["- Wrote 61 unit tests.", "- Built a Python tool."],
        )
        claims = extract_claims(project)
        self.assertEqual(len(claims), 2)
        self.assertTrue(all(claim.status == "unverifiable" for claim in claims))


if __name__ == "__main__":
    unittest.main()
