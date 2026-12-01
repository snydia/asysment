"""Analysis: read-only git plumbing, identity, history, AST index and detectors."""

import os
import tempfile
import unittest
from unittest import mock

import m2support
from interviewer.analysis import ast_index
from interviewer.analysis.detectors import detect, requirement_hits
from interviewer.analysis.forensics import analyze_history
from interviewer.analysis.gitrepo import GitRepo, TreeEntry
from interviewer.analysis.identity import IdentityMatch, match_identity
from interviewer.evidence.model import CodeIndex, ImportFact, TestCase
from interviewer.ingest.resume import load_resume


class _FakeRepo(object):
    name = "fake"

    def __init__(self, files):
        self._files = files

    def ls_files(self):
        return [TreeEntry("100644", path) for path in sorted(self._files)]

    def show(self, path):
        return self._files[path]

    def line_count(self, path):
        return len(self._files[path].decode("utf-8").split("\n"))


class GitPlumbingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = m2support.clone_repo(m2support.candidate("candidate_02"), "campus-eats")
        cls.repo = GitRepo(cls.path)

    def test_head_is_the_full_main_sha_and_resolves(self):
        head = self.repo.head()
        self.assertEqual(len(head), 40)
        self.assertEqual(self.repo.resolves("main"), head)
        self.assertEqual(self.repo.resolves(head[:10]), head)

    def test_commit_log_and_authors(self):
        commits = self.repo.commits()
        self.assertEqual(len(commits), 34)
        self.assertEqual(self.repo.commit_count(), 34)
        self.assertEqual(self.repo.merge_count(), 0)
        names = sorted(set(commit.name for commit in commits))
        self.assertEqual(
            names,
            ["Imtiaz Laskar", "Rimjhim Hazarika", "Sharvari Kulkarni", "Thenmozhi Selvam"],
        )
        for commit in commits:
            self.assertRegex(commit.sha, r"^[0-9a-f]{40}$")
            self.assertTrue(commit.email)
            self.assertTrue(commit.author_date)

    def test_tree_blobs_and_line_counts(self):
        entries = self.repo.ls_files()
        self.assertEqual(len(entries), 25)
        self.assertTrue(all(entry.regular for entry in entries))
        self.assertEqual(self.repo.line_count("README.md"), 85)
        self.assertIsNone(self.repo.line_count("missing.txt"))
        self.assertIsNone(self.repo.show("missing.txt"))
        self.assertIn(b"campus", self.repo.show("README.md").lower())

    def test_numstat_and_blame(self):
        stats = self.repo.numstat()
        self.assertEqual(len(stats), 34)
        rows = stats[sorted(stats)[0]]
        self.assertTrue(rows)
        for path, added, deleted in rows:
            self.assertIsInstance(path, str)
            self.assertIsInstance(added, int)
            self.assertIsInstance(deleted, int)
        rows = self.repo.blame("README.md")
        self.assertEqual(len(rows), 85)
        self.assertTrue(all(len(sha) == 40 for sha, _email in rows))

    def test_commit_not_on_main_does_not_resolve(self):
        side = m2support.commit_not_on_main(self.path)
        self.assertEqual(len(side), 40)
        self.assertNotEqual(side, self.repo.head())
        self.assertIsNone(self.repo.resolves(side))

    def test_missing_repository_is_neutral_not_an_error(self):
        repo = GitRepo(os.path.join(tempfile.gettempdir(), "m2-does-not-exist"))
        self.assertEqual(repo.commits(), [])
        self.assertIsNone(repo.head())
        self.assertEqual(repo.ls_files(), [])
        self.assertEqual(repo.blame("README.md"), [])
        self.assertIsNone(repo.resolves("main"))

    def test_hardening_flags_are_present_in_every_command(self):
        from interviewer.analysis.gitrepo import _BASE

        command = " ".join(_BASE)
        for flag in (
            "--no-pager",
            "--literal-pathspecs",
            "safe.directory=*",
            "core.fsmonitor=false",
            "core.hooksPath=/dev/null",
        ):
            self.assertIn(flag, command)


class IdentityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = m2support.clone_repo(m2support.candidate("candidate_02"), "campus-eats")
        cls.authors = tuple((commit.name, commit.email) for commit in GitRepo(cls.path).commits())
        cls.doc = load_resume(os.path.join(m2support.candidate("candidate_02"), "resume.txt"))

    def test_resume_handle_matches_a_four_author_repository_at_high(self):
        self.assertEqual(len(set(self.authors)), 4)
        match = match_identity(self.doc, self.authors)
        self.assertEqual(match.level, "high")
        self.assertEqual(match.handles, ("rimjhim-hz",))
        self.assertIn("Rimjhim Hazarika", match.names)

    def test_full_name_gives_medium(self):
        match = match_identity(self.doc, (("Rimjhim Hazarika", "someone@elsewhere.example"),))
        self.assertEqual(match.level, "medium")
        self.assertIn("Rimjhim Hazarika", match.names)

    def test_unrelated_full_name_gives_mismatch(self):
        authors = (
            ("Sharvari Kulkarni", "sharvari@example.test"),
            ("Imtiaz Laskar", "imtiaz@example.test"),
        )
        match = match_identity(self.doc, authors)
        self.assertEqual(match.level, "mismatch")
        self.assertEqual(match.emails, ())
        self.assertEqual(match.handles, ())

    def test_no_information_gives_unknown(self):
        empty = type(self.doc)(raw="", text_path="", name="", emails=(), links=(), handles=(), projects=())
        self.assertEqual(match_identity(empty, ()).level, "unknown")
        self.assertEqual(match_identity(empty, (("Someone Else", "s@e.test"),)).level, "unknown")


class HistoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = m2support.clone_repo(m2support.candidate("candidate_02"), "campus-eats")
        cls.doc = load_resume(os.path.join(m2support.candidate("candidate_02"), "resume.txt"))
        cls.repo = GitRepo(cls.path)
        cls.identity = match_identity(
            cls.doc, tuple((commit.name, commit.email) for commit in cls.repo.commits())
        )
        cls.features = analyze_history(cls.repo, cls.identity)

    def test_features_are_computed_from_git(self):
        features = self.features
        self.assertTrue(features.ok)
        self.assertEqual(features.commit_count, 34)
        self.assertEqual(features.candidate_commits, 8)
        self.assertAlmostEqual(features.commit_share, 8.0 / 34.0, places=6)
        self.assertIsNotNone(features.line_share)
        self.assertGreaterEqual(features.line_share, 0.0)
        self.assertLessEqual(features.line_share, 1.0)
        self.assertGreater(features.span_days, 0)
        self.assertIsNotNone(features.bulk_ratio)
        self.assertIsNotNone(features.test_coevolution)
        self.assertEqual(features.file_count, 25)
        self.assertEqual(features.latest_commit, self.repo.head())

    def test_medium_name_only_identity_counts_line_share(self):
        identity = IdentityMatch("medium", names=("Rimjhim Hazarika",))
        features = analyze_history(self.repo, identity)
        self.assertTrue(features.ok)
        self.assertGreater(features.line_share, 0.0)
        self.assertEqual(features.candidate_commits, 8)

    def test_a_git_failure_returns_neutral_features(self):
        features = analyze_history(GitRepo("/nonexistent/m2-path"), IdentityMatch("unknown"))
        self.assertFalse(features.ok)
        self.assertEqual(features.commit_count, 0)
        self.assertIsNone(features.commit_share)
        self.assertIsNone(features.latest_commit)


class AstIndexTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.indexes = {}
        for language, (candidate, repo) in {
            "python": ("candidate_01", "selfchat"),
            "javascript": ("candidate_01", "tlawng-raft"),
            "java": ("candidate_02", "campus-eats"),
            "cpp": ("candidate_06", "emberkv"),
        }.items():
            path = m2support.clone_repo(m2support.candidate(candidate), repo)
            cls.indexes[language] = ast_index.index_repo(GitRepo(path))

    def test_python(self):
        index = self.indexes["python"]
        self.assertFalse(index.errors)
        self.assertEqual(index.language_counts(), {"python": 18})
        self.assertEqual(index.test_count(), 61)
        self.assertGreater(len(index.symbols), 50)
        self.assertGreater(len(index.imports), 20)
        symbols = {(symbol.path, symbol.name): symbol for symbol in index.symbols}
        self.assertIn(("selfchat/cli.py", "cmd_say"), symbols)
        self.assertEqual(symbols[("selfchat/cli.py", "cmd_say")].kind, "function")

    def test_javascript(self):
        index = self.indexes["javascript"]
        self.assertFalse(index.errors)
        self.assertEqual(index.language_counts(), {"javascript": 16})
        self.assertEqual(index.test_count(), 30)
        self.assertTrue(all(test.path.endswith(".test.js") for test in index.tests))
        self.assertIn("collide.js", " ".join(symbol.path for symbol in index.symbols))

    def test_java(self):
        index = self.indexes["java"]
        self.assertFalse(index.errors)
        self.assertEqual(index.language_counts(), {"java": 21})
        self.assertEqual(index.test_count(), 52)
        self.assertTrue(any(symbol.kind == "class" for symbol in index.symbols))
        self.assertTrue(any(symbol.kind == "method" for symbol in index.symbols))
        self.assertTrue(any(test.name.startswith("test") for test in index.tests))

    def test_cpp(self):
        index = self.indexes["cpp"]
        self.assertFalse(index.errors)
        self.assertEqual(index.language_counts(), {"cpp": 13})
        self.assertEqual(index.test_count(), 14)
        names = set(symbol.name for symbol in index.symbols)
        self.assertIn("crc32", names)
        self.assertIn("test_put_get", set(test.name for test in index.tests))

    def test_symbol_ranges_are_one_based_and_inside_the_file(self):
        for language, index in self.indexes.items():
            with self.subTest(language=language):
                for symbol in index.symbols:
                    self.assertGreaterEqual(symbol.start_line, 1, symbol)
                    self.assertLessEqual(symbol.start_line, symbol.end_line, symbol)

    def test_caps_and_exclusions(self):
        repo = _FakeRepo(
            {
                "node_modules/pkg/index.js": b"function nope() {}\n",
                "dist/bundle.js": b"function nope() {}\n",
                "app.min.js": b"function nope() {}\n",
                "package-lock.json": b"{}\n",
                "src/keep.py": b"def keep():\n    return 1\n",
            }
        )
        index = ast_index.index_repo(repo)
        self.assertEqual(index.files, ("src/keep.py",))
        self.assertEqual([symbol.name for symbol in index.symbols], ["keep"])

    def test_excluded_directories_match_whole_path_segments(self):
        repo = _FakeRepo(
            {
                "distribution/a.py": b"def a():\n    return 1\n",
                "rebuild/b.py": b"def b():\n    return 1\n",
                "src/build/c.py": b"def c():\n    return 1\n",
                "node_modules/pkg/d.py": b"def d():\n    return 1\n",
                "vendor/e.py": b"def e():\n    return 1\n",
                "node_modules_helper/f.js": b"function f() {}\n",
                "src/keep.py": b"def keep():\n    return 1\n",
            }
        )
        index = ast_index.index_repo(repo)
        self.assertEqual(
            index.files,
            (
                "distribution/a.py",
                "node_modules_helper/f.js",
                "rebuild/b.py",
                "src/keep.py",
            ),
        )

    def test_cpp_test_macros_are_detected(self):
        repo = _FakeRepo(
            {
                "t.cpp": (
                    b"#include <stdio.h>\n"
                    b"TEST(suite, case1) { }\n"
                    b"TEST_F(Fixture, case2) { }\n"
                )
            }
        )
        index = ast_index.index_repo(repo)
        tests = [(test.path, test.name, test.line) for test in index.tests]
        self.assertEqual(tests, [("t.cpp", "TEST", 2), ("t.cpp", "TEST", 3)])

    def test_tsx_uses_the_tsx_grammar(self):
        repo = _FakeRepo(
            {
                "app.tsx": (
                    b"export function App() {\n"
                    b"  return <div className=\"x\">hi</div>;\n"
                    b"}\n"
                    b"test('renders', () => {});\n"
                )
            }
        )
        index = ast_index.index_repo(repo)
        self.assertFalse(index.errors)
        self.assertIn(("app.tsx", "test"), [(test.path, test.name) for test in index.tests])

    def test_java_line_and_block_comments_are_counted(self):
        repo = _FakeRepo(
            {
                "C.java": (
                    b"// line comment\n"
                    b"/* block\n"
                    b"   comment */\n"
                    b"public class C { }\n"
                )
            }
        )
        index = ast_index.index_repo(repo)
        spans = [(path, start, end) for path, start, end in index.comment_spans if path == "C.java"]
        self.assertEqual(spans, [("C.java", 1, 1), ("C.java", 2, 3)])

    def test_line_outline_fallback_when_no_grammar_is_available(self):
        files = {
            "a.py": b"import os\nclass Foo:\n    def bar(self):\n        if x:\n            pass\ndef test_one():\n    assert 1\n",
            "b.js": b"import x from 'y';\nfunction run(a) { if (a) return 1; }\nconst go = (x) => x;\ntest('t', () => {});\n",
            "C.java": b"import java.util.List;\npublic class C {\n  public void add(int a) { }\n}\n",
            "test/D.java": b"public class D {\n  public void testIt() { }\n}\n",
            "d.cpp": b"#include <stdio.h>\nint add(int a, int b) { return a + b; }\nvoid test_add() { }\nTEST(suite, case1) { }\n",
        }
        with mock.patch.object(ast_index, "_grammar", lambda language: None):
            index = ast_index.index_repo(_FakeRepo(files))
        self.assertTrue(index.errors)
        names = set(symbol.name for symbol in index.symbols)
        self.assertTrue({"Foo", "bar", "test_one", "run", "go", "C", "add", "test_add"} <= names)
        tests = set((test.path, test.name) for test in index.tests)
        self.assertIn(("a.py", "test_one"), tests)
        self.assertIn(("b.js", "test"), tests)
        self.assertIn(("test/D.java", "testIt"), tests)
        self.assertIn(("d.cpp", "TEST"), tests)
        self.assertGreaterEqual(index.branch_count, 2)
        self.assertTrue(index.imports)


class DetectorTest(unittest.TestCase):
    def test_facts_are_sorted_and_complete(self):
        index = CodeIndex(
            repo="r",
            files=("src/a.py", "web/app.js", "package.json", "Dockerfile", "notes.txt"),
            languages=(("python", 1), ("javascript", 1)),
            imports=(
                ImportFact("import sqlite3", "src/a.py", 1),
                ImportFact("import http.server", "src/a.py", 2),
                ImportFact("import argparse", "src/a.py", 3),
            ),
            tests=(TestCase("test_x", "src/a.py", 10),),
        )
        facts = detect(index)
        self.assertEqual(
            [(fact.kind, fact.path, fact.line, fact.detail) for fact in facts],
            [
                ("build_files", "Dockerfile", 1, "dockerfile"),
                ("build_files", "package.json", 1, "package.json"),
                ("cli", "src/a.py", 3, "import argparse"),
                ("http_api", "src/a.py", 2, "import http.server"),
                ("language", "src/a.py", 1, "python"),
                ("language", "web/app.js", 1, "javascript"),
                ("storage", "src/a.py", 1, "import sqlite3"),
                ("tests", "src/a.py", 10, "test_x"),
            ],
        )
        self.assertEqual(
            requirement_hits(facts),
            {"programming", "http_api", "data_storage", "design", "language", "testing"},
        )

    def test_real_repository_facts(self):
        path = m2support.clone_repo(m2support.candidate("candidate_01"), "selfchat")
        facts = detect(ast_index.index_repo(GitRepo(path)))
        kinds = set(fact.kind for fact in facts)
        self.assertTrue({"tests", "language", "build_files"} <= kinds)
        self.assertEqual([fact.kind for fact in facts], sorted(fact.kind for fact in facts))


if __name__ == "__main__":
    unittest.main()
