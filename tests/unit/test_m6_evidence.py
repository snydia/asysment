"""Milestone 6 focus tests: core-file ranking, requirement evidence and spans.

These are the deterministic primitives the question bank, the job-fit ladder and
the reply verifier now depend on.  Each one is a pure function of committed data,
so the tests use small in-memory fixtures instead of a candidate bundle.
"""

import types
import unittest

from interviewer.analysis.centrality import is_demoted, rank_files, representative_by_language
from interviewer.engine.grader import matched_key_points
from interviewer.heuristics import Features, constant_value, report_rows
from interviewer.report.requirement_evidence import (
    anchor_proves,
    attachable,
    explain,
    project_evidence,
    requirement_proven,
)
from interviewer.util.text import complete_sentences, is_placeholder_answer


def requirement(text):
    return types.SimpleNamespace(id="r1", text=text, jd_quote=text)


class CentralityTest(unittest.TestCase):
    def test_demoted_paths(self):
        for path in (
            "demo.py",
            "tests/test_store.py",
            "scripts/check.js",
            "docs/guide.md",
            "pkg/__init__.py",
            "web/index.js",
        ):
            self.assertTrue(is_demoted(path), path)
        for path in ("pkg/store.py", "src/world.js", "app/ApiServer.java"):
            self.assertFalse(is_demoted(path), path)

    def test_core_module_outranks_the_example_script(self):
        files = [
            "demo.py",
            "pkg/store.py",
            "pkg/cli.py",
            "scripts/check.js",
            "tests/test_store.py",
        ]
        ranked = rank_files(
            files,
            file_lines={"demo.py": 400, "pkg/store.py": 80, "pkg/cli.py": 40},
            imports=[
                "from pkg import store",
                "import pkg.cli",
                "from pkg.store import load",
                "from demo import run",
            ],
            test_files=["tests/test_store.py"],
        )
        self.assertLess(ranked.index("pkg/store.py"), ranked.index("demo.py"))
        self.assertLess(ranked.index("pkg/cli.py"), ranked.index("demo.py"))
        self.assertEqual(ranked[-1], "tests/test_store.py")

    def test_representative_skips_demo(self):
        ranked = rank_files(
            ["demo.py", "selfchat/store.py", "selfchat/cli.py"],
            file_lines={"selfchat/store.py": 90, "selfchat/cli.py": 30},
        )
        chosen = representative_by_language(
            ranked, (("python", (".py",)), ("javascript", (".js",)))
        )
        self.assertEqual(chosen["python"], "selfchat/store.py")
        self.assertNotIn("javascript", chosen)


class RequirementEvidenceTest(unittest.TestCase):
    def test_sql_is_not_attachable_to_a_python_only_repository(self):
        evidence = project_evidence(
            types.SimpleNamespace(
                repo=None,
                facts_map={
                    "files": ["selfchat/store.py", "selfchat/cli.py"],
                    "file_lines": {"selfchat/store.py": 10},
                },
            ),
            code_reader=lambda repo, path: "import json\nopen(path, 'a').write(data)\n",
        )
        self.assertFalse(attachable(requirement("SQL queries"), evidence))
        self.assertTrue(attachable(requirement("Storage: append-only JSONL"), evidence))
        self.assertFalse(attachable(requirement("Relational database"), evidence))

    def test_sql_is_attachable_to_a_migration(self):
        evidence = {"paths": ["migrations/001_init.sql"], "imports": [], "texts": {}}
        self.assertTrue(attachable(requirement("SQL queries"), evidence))

    def test_sql_quote_needs_a_sql_term(self):
        sql = requirement("SQL queries")
        proven, _ = requirement_proven(
            sql, "The storage layer writes one JSON line at a time.", [("pkg/store.py", "")]
        )
        self.assertFalse(proven)
        proven, _ = requirement_proven(
            sql, "I wrote SQL joins against a relational database.", [("pkg/store.py", "")]
        )
        self.assertTrue(proven)
        proven, _ = requirement_proven(
            sql, "", [("db/schema.sql", "CREATE TABLE notes (id INTEGER);")]
        )
        self.assertTrue(proven)

    def test_version_control_needs_a_commit_anchor_or_changelog(self):
        git = requirement("Git commit discipline")
        self.assertFalse(anchor_proves(git, "pkg/store.py", "def load():\n    pass\n"))
        self.assertTrue(anchor_proves(git, "", "fix: keep the note id stable"))
        self.assertTrue(anchor_proves(git, ".gitignore", ""))
        self.assertIn("git term", explain(git))


class MatchedKeyPointTest(unittest.TestCase):
    ANSWER_KEY = ("checksum", "writer", "index")

    def test_placeholder_credits_nothing(self):
        answer = "Placeholder answer 1. Replace this with what the candidate said."
        self.assertTrue(is_placeholder_answer(answer))
        self.assertEqual(matched_key_points(answer, self.ANSWER_KEY), [])

    def test_every_credit_carries_a_verbatim_sentence(self):
        answer = "One checksum-checked writer drops a half-written tail. I rebuilt the index."
        points = matched_key_points(answer, self.ANSWER_KEY)
        self.assertEqual([point["key"] for point in points], ["checksum", "writer", "index"])
        for point in points:
            self.assertIn(point["answer_quote"], answer)

    def test_unpunctuated_tail_is_still_credited(self):
        # T4 answers do not always end in a full stop; the span is still verbatim.
        answer = "I wrote one checksum-checked writer for every file"
        points = matched_key_points(answer, ("checksum", "writer"))
        self.assertEqual(len(points), 2)
        for point in points:
            self.assertIn(point["answer_quote"], answer)

    def test_boilerplate_keys_are_dropped(self):
        self.assertEqual(matched_key_points("I imported json and opened a file.", ("import", "json")), [])


class CompleteSentencesTest(unittest.TestCase):
    def test_dangling_tail_is_dropped(self):
        self.assertEqual(
            complete_sentences("The answer matched 2 code key points. The"),
            "The answer matched 2 code key points.",
        )

    def test_empty_text_stays_empty(self):
        self.assertEqual(complete_sentences(""), "")

    def test_unterminated_text_is_closed(self):
        text = complete_sentences("The answer did not settle the anchored claim")
        self.assertTrue(text.endswith("."))


class ReportRowsTest(unittest.TestCase):
    def test_rows_are_compact_and_keep_the_registry(self):
        rows = report_rows(Features())
        self.assertLessEqual(len(rows), 25)
        keys = {row["name"] for row in rows}
        self.assertIn("Rank ownership author", keys)
        self.assertEqual(constant_value("rank_ownership_author"), 2)
        self.assertIsNone(constant_value("no_such_constant"))


if __name__ == "__main__":
    unittest.main()
