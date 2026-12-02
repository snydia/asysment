"""Milestone 3 question-template regression tests.

Embedded fragments must read as mid-sentence text (lowercase after the
comma), and a commit-walkthrough question must never ask about a docs-only
commit.
"""

import os
import re
import shutil
import tempfile
import unittest

import m2support
from interviewer.api import Session
from interviewer.engine import questions

_EMBEDDED = re.compile(r"^In `[^`]+`, ([a-z0-9])")
_ANY_EMBEDDED = re.compile(r"^In `[^`]+`,")
_COMMIT_QUESTION = re.compile(r"^Walk me through `([^`]+)` and what changed in the code\.")


def _repo():
    folder = tempfile.mkdtemp(prefix="m3-questions-repo-")
    m2support.git(folder, ["init", "-b", "main"])
    m2support.git(folder, ["config", "user.email", "test@example.com"])
    m2support.git(folder, ["config", "user.name", "Test"])
    return folder


def _commit(folder, message, files):
    for path, content in files.items():
        full = os.path.join(folder, path)
        parent = os.path.dirname(full)
        if parent and not os.path.isdir(parent):
            os.makedirs(parent)
        with open(full, "w", encoding="utf-8") as handle:
            handle.write(content)
        m2support.git(folder, ["add", path])
    m2support.git(folder, ["commit", "-m", message])


def _session_for(folder):
    fixture = m2support.fixture("candidate_injection")
    session = Session()
    session.start(
        {"text_path": os.path.join(fixture, "resume.txt")},
        [{"name": "demo", "path": folder}],
        {"path": os.path.join(fixture, "job_description.md")},
        [],
        "copilot",
    )
    return session


class EmbeddedFragmentTest(unittest.TestCase):
    def test_every_in_fragment_question_starts_lowercase(self):
        session = m2support.new_session(m2support.candidate("candidate_01"))[0]
        embedded = [
            candidate
            for candidate in session.question_bank
            if _ANY_EMBEDDED.match(candidate.question)
        ]
        self.assertTrue(embedded)
        for candidate in embedded:
            match = _EMBEDDED.match(candidate.question)
            self.assertIsNotNone(match, candidate.question)
            self.assertIn(match.group(1), "abcdefghijklmnopqrstuvwxyz0123456789")

    def test_embed_fragment_keeps_acronyms_and_digits(self):
        self.assertEqual(questions._embed_fragment("What happens?"), "what happens?")
        self.assertEqual(questions._embed_fragment("HTTP traffic grows."), "HTTP traffic grows.")
        self.assertEqual(questions._embed_fragment("1 GB input."), "1 GB input.")


class CommitWalkthroughTest(unittest.TestCase):
    def test_docs_only_commit_is_never_chosen(self):
        folder = _repo()
        self.addCleanup(shutil.rmtree, folder, True)
        _commit(folder, "Initial project", {"README.md": "Demo.\n", "main.py": "x = 1\n"})
        _commit(folder, "Add the parser module", {"parser.py": "y = 2\n"})
        _commit(folder, "Update README", {"README.md": "Demo.\nMore words.\n"})
        session = _session_for(folder)
        walkthroughs = [
            candidate
            for candidate in session.question_bank
            if candidate.template_id == "commit_walkthrough"
        ]
        self.assertTrue(walkthroughs)
        for candidate in walkthroughs:
            match = _COMMIT_QUESTION.match(candidate.question)
            self.assertIsNotNone(match, candidate.question)
            subject = match.group(1)
            self.assertEqual(subject, "Add the parser module")
            session.store.resolve(candidate.anchor)

    def test_docs_directory_commit_is_skipped(self):
        folder = _repo()
        self.addCleanup(shutil.rmtree, folder, True)
        _commit(folder, "Initial code", {"main.py": "x = 1\n"})
        _commit(folder, "Write the user guide", {"docs/guide.md": "# Guide\n"})
        session = _session_for(folder)
        walkthroughs = [
            candidate
            for candidate in session.question_bank
            if candidate.template_id == "commit_walkthrough"
        ]
        for candidate in walkthroughs:
            match = _COMMIT_QUESTION.match(candidate.question)
            self.assertIsNotNone(match, candidate.question)
            self.assertEqual(match.group(1), "Initial code")

    def test_docs_only_repository_gets_no_walkthrough_question(self):
        folder = _repo()
        self.addCleanup(shutil.rmtree, folder, True)
        _commit(folder, "Add README", {"README.md": "Demo.\n"})
        _commit(folder, "Update README", {"README.md": "Demo.\nMore.\n"})
        session = _session_for(folder)
        self.assertFalse(
            [
                candidate
                for candidate in session.question_bank
                if candidate.template_id == "commit_walkthrough"
            ]
        )


if __name__ == "__main__":
    unittest.main()
