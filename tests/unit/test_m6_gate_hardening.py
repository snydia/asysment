"""M6 gate hardening: SQL evidence, rule triggers, quote cap and claim upgrades.

These are the follow-ups from the M6 adversarial review.  Each test pins a
hostile input that used to slip past an evidence gate: a negated SQL denial, a
generic noun in an unrelated sense, a trigger that only matched inside a longer
word, an unterminated long answer and a claim upgraded from a demoted file.
"""

import types
import unittest

from interviewer.brief import claim_checks
from interviewer.evidence.model import Claim
from interviewer.engine.grader import matched_key_points
from interviewer.heuristics import constant_value
from interviewer.report import requirement_evidence as rev
from interviewer.util.text import normalize_ws


def requirement(text):
    return types.SimpleNamespace(id="r1", text=text, jd_quote=text)


SQL_REQUIREMENT = requirement(
    "SQL: you can write queries with joins against a relational database."
)


class SqlEvidenceTest(unittest.TestCase):
    def test_a_denial_never_proves_sql(self):
        for quote in (
            "I did not use any SQL or a relational database in this project.",
            "We never used PostgreSQL in that role.",
            "I didn't use SQL in this project at all.",
            "The service ran without a relational database.",
            "I have not written SQL since university.",
        ):
            proven, _why = rev.requirement_proven(SQL_REQUIREMENT, quote, [])
            self.assertFalse(proven, quote)

    def test_generic_nouns_in_an_unrelated_sense_do_not_prove_sql(self):
        for quote in (
            "The CLI prints a table of parcels with their status.",
            "We query the in-memory list by name to filter it.",
            "The JSON schema of the payload is documented in the README.",
            "I used a join on the two lists to pair names with ids.",
            "The candidate can select a file from the menu.",
        ):
            proven, _why = rev.requirement_proven(SQL_REQUIREMENT, quote, [])
            self.assertFalse(proven, quote)

    def test_distinctive_sql_terms_still_prove_sql(self):
        for quote in (
            "I wrote SQL joins against a relational database.",
            "The store uses sqlite3 and a schema.sql file.",
            "We connected with psycopg2 to PostgreSQL 14.",
            "We ran select id, name from notes to build the report.",
            "The migration does insert into notes values (1, 'x') on boot.",
            "The first migration was create table notes (id integer).",
        ):
            proven, _why = rev.requirement_proven(SQL_REQUIREMENT, quote, [])
            self.assertTrue(proven, quote)

    def test_a_negator_after_a_contrast_does_not_erase_a_positive_mention(self):
        # The negator scopes over "sure", not over the database mention.
        proven, _why = rev.requirement_proven(
            SQL_REQUIREMENT,
            "I was not sure at first, but we used PostgreSQL daily.",
            [],
        )
        self.assertTrue(proven)

    def test_genuine_sqlite3_span_still_proves_sql(self):
        span = ("parceltrack/db.py", "import sqlite3\n\nconn = sqlite3.connect(DB_PATH)")
        proven, _why = rev.requirement_proven(SQL_REQUIREMENT, "", [span])
        self.assertTrue(proven)


class RuleForBoundaryTest(unittest.TestCase):
    def test_trigger_substrings_inside_longer_words_pick_no_rule(self):
        self.assertNotEqual(rev.rule_for(requirement("The latest release works fine.")).tag, "testing")
        self.assertNotEqual(rev.rule_for(requirement("I won a contest once.")).tag, "testing")
        self.assertNotEqual(rev.rule_for(requirement("Rapid prototyping is my strength.")).tag, "http")

    def test_whole_word_triggers_still_pick_their_rule(self):
        self.assertEqual(rev.rule_for(requirement("Support the latest test suite.")).tag, "testing")
        self.assertEqual(rev.rule_for(requirement("Design a REST API.")).tag, "http")
        self.assertEqual(rev.rule_for(requirement("SQL queries with joins")).tag, "sql")

    def test_unmatched_requirement_falls_back_to_generic(self):
        rule = rev.rule_for(requirement("Friendly communication style."))
        self.assertEqual(rule.tag, "generic")
        self.assertEqual(rev.explain(requirement("Friendly communication style.")), rule.explanation)


class QuoteCapTest(unittest.TestCase):
    def test_unterminated_long_answer_quote_is_capped_verbatim(self):
        cap = int(constant_value("grader_quote_max_words"))
        self.assertEqual(cap, 40)
        answer = " ".join(["filler"] * 5000) + " The store appends a jsonl line per note."
        points = matched_key_points(answer, ("jsonl", "appends"))
        self.assertEqual(len(points), 2)
        normalized = normalize_ws(answer)
        for point in points:
            quote = point["answer_quote"]
            self.assertLessEqual(len(quote.split(" ")), cap, quote)
            self.assertNotIn("...", quote)
            self.assertIn(normalize_ws(quote), normalized)
            self.assertTrue(normalized.startswith(normalize_ws(quote)))
        self.assertIn("jsonl", [point["key"] for point in points])

    def test_short_unterminated_answer_keeps_the_whole_span(self):
        answer = "I wrote one checksum-checked writer for every file"
        points = matched_key_points(answer, ("checksum", "writer"))
        self.assertEqual([point["answer_quote"] for point in points], [answer, answer])


def _upgrade_facts(path):
    text = (
        "import sqlite3\n"
        "\n"
        "def connect(db_path):\n"
        "    conn = sqlite3.connect(db_path)\n"
        "    return conn\n"
    )
    return {
        "repo": "parcel-tracker",
        "files": [path, "parceltrack/__init__.py"],
        "file_lines": {path: 5, "parceltrack/__init__.py": 1},
        "code_reader": lambda repo, item: text if item == path else "",
        "ranked_files": [path],
    }


def _upgrade(path):
    claims = (
        Claim(
            project="Parcel Tracker",
            text="The store writes one JSON object per line.",
            status="unverifiable",
            claim_type="implementation",
        ),
    )
    candidates = [
        {
            "index": 0,
            "text": claims[0].text,
            "spans": [{"path": path, "start_line": 3, "end_line": 4, "text": "def connect"}],
        }
    ]
    proposed = [
        {
            "claim_index": 0,
            "path": path,
            "start_line": 3,
            "end_line": 4,
            "quote": "conn = sqlite3.connect(db_path)",
        }
    ]
    return claim_checks._apply_proposals(claims, candidates, proposed, _upgrade_facts(path))[0]


class DemotedClaimUpgradeTest(unittest.TestCase):
    def test_a_model_proposal_on_a_core_file_still_upgrades(self):
        self.assertEqual(_upgrade("parceltrack/db.py").status, "verified")

    def test_a_model_proposal_on_a_demoted_file_is_ignored(self):
        for path in (
            "demo.py",
            "tests/test_db.py",
            "examples/sample.py",
            "docs/guide.py",
            "parceltrack/db_test.py",
        ):
            self.assertEqual(_upgrade(path).status, "unverifiable", path)


if __name__ == "__main__":
    unittest.main()
