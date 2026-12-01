"""Evidence store and reply verifier: accept-and-reject cases (DESIGN 6)."""

import json
import os
import tempfile
import unittest

import m2support
import evidence_verifier
from interviewer.evidence.store import EvidenceError, EvidenceStore
from interviewer.evidence.verify import verify_reply
from interviewer.ingest.build import load_build


class _StoreMixin(object):
    @classmethod
    def setUpClass(cls):
        cls.path = m2support.clone_repo(m2support.fixture("candidate_no_repo"), "notes-tool")
        cls.bundle_path = m2support.clone_repo(m2support.candidate("candidate_02"), "campus-eats")
        with open(os.path.join(m2support.candidate("candidate_02"), "resume.txt"), encoding="utf-8") as handle:
            cls.resume = handle.read()
        with open(os.path.join(m2support.candidate("candidate_02"), "job_description.md"), encoding="utf-8") as handle:
            cls.jd = handle.read()
        cls.build = load_build(
            {
                "repo": "campus-eats",
                "build_exit_code": 0,
                "build_log_path": os.path.join(
                    m2support.candidate("candidate_02"), "build_results", "campus-eats", "build.log"
                ),
                "run_output_path": os.path.join(
                    m2support.candidate("candidate_02"), "build_results", "campus-eats", "run_output.txt"
                ),
            }
        )
        cls.store = EvidenceStore(
            {"notes-tool": cls.path, "campus-eats": cls.bundle_path},
            {"campus-eats": cls.build},
            resume_text=cls.resume,
            jd_text=cls.jd,
            answers={1: "I wrote the wallet and the refund logic."},
        )


class EvidenceStoreRejectTest(_StoreMixin, unittest.TestCase):
    def assertRejected(self, call, *needles):
        with self.assertRaises(EvidenceError) as caught:
            call()
        message = str(caught.exception)
        for needle in needles:
            self.assertIn(needle, message)

    def test_code_span_accepts_a_regular_file(self):
        evidence = self.store.code_span("notes-tool", "README.md", 1, 2)
        self.assertEqual(evidence.kind, "code")
        self.assertEqual(evidence.to_json()["type"], "code")

    def test_code_span_rejects_a_missing_file(self):
        self.assertRejected(lambda: self.store.code_span("notes-tool", "missing.py", 1, 1), "not a regular file")

    def test_code_span_rejects_a_symlink(self):
        self.assertRejected(lambda: self.store.code_span("notes-tool", "link.txt", 1, 1), "not a regular file")

    def test_code_span_rejects_a_gitlink_blob(self):
        self.assertRejected(lambda: self.store.code_span("notes-tool", "vendor-kit", 1, 1), "not a regular file")

    def test_code_span_rejects_a_line_beyond_the_end_of_file(self):
        self.assertRejected(
            lambda: self.store.code_span("notes-tool", "README.md", 1, 9999), "lines"
        )

    def test_code_span_rejects_an_inverted_range(self):
        self.assertRejected(lambda: self.store.code_span("notes-tool", "README.md", 5, 2), "not valid")

    def test_code_span_rejects_an_unknown_repository(self):
        self.assertRejected(lambda: self.store.code_span("nope", "README.md", 1, 1), "unknown")

    def test_commit_accepts_a_main_commit(self):
        head = m2support.git_sha(self.bundle_path)
        self.assertEqual(self.store.commit("campus-eats", head).commit, head)

    def test_commit_rejects_a_commit_that_is_not_on_main(self):
        side = m2support.commit_not_on_main(self.bundle_path)
        self.assertRejected(lambda: self.store.commit("campus-eats", side), "does not resolve")

    def test_commit_rejects_an_unknown_commit(self):
        self.assertRejected(lambda: self.store.commit("campus-eats", "0" * 40), "does not resolve")

    def test_build_quote_must_come_from_the_log(self):
        self.assertEqual(self.store.build("campus-eats", "build ok").kind, "build")
        self.assertRejected(lambda: self.store.build("campus-eats", "not in the log"), "not found")
        self.assertRejected(lambda: self.store.build("unknown", None), "no build result")

    def test_resume_and_job_description_quotes_are_whitespace_normalized(self):
        self.assertEqual(self.store.resume("Rimjhim Hazarika").quote, "Rimjhim Hazarika")
        self.assertRejected(lambda: self.store.resume("Zz not in the resume"), "not found")
        wrapped = "Java: reads and writes Java 11 or later with ease, including collections and exceptions."
        self.assertEqual(self.store.job_description(wrapped).kind, "job_description")
        self.assertRejected(lambda: self.store.job_description("not a requirement"), "not found")

    def test_answer_quotes_come_from_the_recorded_turn(self):
        self.assertEqual(self.store.answer(1, "I wrote the wallet").turn, 1)
        self.assertRejected(lambda: self.store.answer(1, "zz not there"), "not found")
        self.assertRejected(lambda: self.store.answer(2, "anything"), "empty or not recorded")
        self.assertRejected(lambda: self.store.answer("x", "anything"), "not an integer")

    def test_resolve_rejects_unknown_shapes(self):
        self.assertRejected(lambda: self.store.resolve(None), "not an object")
        self.assertRejected(lambda: self.store.resolve({"type": "mystery"}), "unknown evidence type")

    def test_code_span_requires_real_integer_line_numbers(self):
        for start, end in (
            (True, 2),
            (1, False),
            ("1", 2),
            (1, "2"),
            (1.0, 2),
        ):
            self.assertRejected(
                lambda start=start, end=end: self.store.code_span(
                    "notes-tool", "README.md", start, end
                ),
                "integer line numbers",
            )

    def test_commit_requires_a_lowercase_hex_id(self):
        for commit in ("ABCDEF0", "abc", "0" * 41, "zzzzzzz", "", None):
            self.assertRejected(
                lambda commit=commit: self.store.commit("campus-eats", commit),
                "lowercase hexadecimal",
            )

    def test_code_span_rejects_paths_the_harness_rejects(self):
        for path in ("../elsewhere.py", "/etc/passwd", "a//b.py", "a/./b.py", "a/../b.py", "a/"):
            self.assertRejected(
                lambda path=path: self.store.code_span("notes-tool", path, 1, 1),
                "cannot be used",
            )

    def test_answer_turn_must_be_a_real_integer(self):
        for turn in (True, "1", 1.0):
            self.assertRejected(
                lambda turn=turn: self.store.answer(turn, "anything"),
                "not an integer",
            )


class VerifierTest(_StoreMixin, unittest.TestCase):
    def _brief(self):
        return {
            "summary": "s",
            "projects": [
                {
                    "name": "P",
                    "repo": "campus-eats",
                    "overview": "o",
                    "relevance": "r",
                    "build_status": "success",
                    "claims": [
                        {"claim": "core", "status": "verified", "evidence": [{"type": "resume", "quote": "Rimjhim Hazarika"}]},
                        {
                            "claim": "bad commit",
                            "status": "verified",
                            "evidence": [{"type": "commit", "repo": "campus-eats", "commit": "0" * 40}],
                        },
                        {
                            "claim": "good",
                            "status": "verified",
                            "evidence": [
                                {"type": "code", "repo": "campus-eats", "path": "README.md", "start_line": 1, "end_line": 2},
                                {"type": "resume", "quote": "Rimjhim Hazarika"},
                            ],
                        },
                    ],
                    "statements": [
                        {
                            "text": "good",
                            "evidence": [
                                {"type": "code", "repo": "campus-eats", "path": "README.md", "start_line": 1, "end_line": 2}
                            ],
                        },
                        {
                            "text": "gone",
                            "evidence": [
                                {"type": "code", "repo": "campus-eats", "path": "gone.md", "start_line": 1, "end_line": 2}
                            ],
                        },
                    ],
                }
            ],
            "plan": [],
        }

    def test_downgrades_claims_without_repository_evidence(self):
        reply, downgrades = verify_reply("brief", self._brief(), self.store, {})
        claims = reply["projects"][0]["claims"]
        self.assertEqual(claims[0]["status"], "unverifiable")
        self.assertEqual(claims[1]["status"], "unverifiable")
        self.assertEqual(claims[1]["evidence"], [])
        self.assertEqual(claims[2]["status"], "verified")
        self.assertTrue(downgrades)
        self.assertTrue(all(set(item) == {"where", "message"} for item in downgrades))

    def test_removes_statements_whose_evidence_all_failed(self):
        reply, _downgrades = verify_reply("brief", self._brief(), self.store, {})
        self.assertEqual([item["text"] for item in reply["projects"][0]["statements"]], ["good"])

    def test_suggestion_question_and_reason_become_one_line(self):
        suggestion = {
            "question": "Line one\nline two",
            "reason": "because\r\nso",
            "area": "ownership",
            "project": "P",
            "evidence": [],
        }
        reply, _downgrades = verify_reply("suggestion", suggestion, self.store, {})
        self.assertEqual(reply["question"], "Line one line two")
        self.assertEqual(reply["reason"], "because so")

    def test_ranking_reasons_become_one_line(self):
        reply, _downgrades = verify_reply(
            "ranking", {"ranking": [{"candidate": "a", "reason": "one\ntwo"}]}, self.store, {}
        )
        self.assertEqual(reply["ranking"][0]["reason"], "one two")

    def test_report_verdict_and_levels_need_answer_evidence(self):
        report = {
            "verdict": "Author",
            "evidence": [{"type": "code", "repo": "campus-eats", "path": "README.md", "start_line": 1, "end_line": 2}],
            "projects": [{"name": "P", "repo": "campus-eats", "verdict": "Author", "evidence": []}],
            "skills": {
                "ownership": {
                    "level": 2,
                    "evidence": [
                        {"type": "code", "repo": "campus-eats", "path": "README.md", "start_line": 1, "end_line": 2}
                    ],
                }
            },
            "job_fit": [
                {
                    "requirement": "x",
                    "level": 1,
                    "evidence": [{"type": "job_description", "quote": "Java: reads and writes Java 11"}],
                }
            ],
        }
        reply, _downgrades = verify_reply("report", report, self.store, {1: "an answer"})
        self.assertEqual(reply["verdict"], "Inconclusive")
        self.assertEqual(reply["projects"][0]["verdict"], "Inconclusive")
        self.assertIsNone(reply["skills"]["ownership"]["level"])
        self.assertIsNone(reply["job_fit"][0]["level"])

    def test_notes_without_answer_evidence_move_to_unclear_once_answered(self):
        notes = {
            "verified": [
                {
                    "text": "claim",
                    "evidence": [{"type": "code", "repo": "campus-eats", "path": "README.md", "start_line": 1, "end_line": 2}],
                }
            ],
            "contradicted": [],
            "unclear": [],
        }
        reply, _downgrades = verify_reply("notes", notes, self.store, {1: "an answer"})
        self.assertEqual(reply["verified"], [])
        self.assertEqual(len(reply["unclear"]), 1)

    def test_notes_stay_verified_without_answers(self):
        notes = {
            "verified": [
                {
                    "text": "claim",
                    "evidence": [{"type": "code", "repo": "campus-eats", "path": "README.md", "start_line": 1, "end_line": 2}],
                }
            ],
            "contradicted": [],
            "unclear": [],
        }
        reply, _downgrades = verify_reply("notes", notes, self.store, {})
        self.assertEqual(len(reply["verified"]), 1)


class PublicVerifierCliTest(unittest.TestCase):
    """The public entry point checks a saved reply against a real run folder."""

    @classmethod
    def setUpClass(cls):
        cls.run_dir, _params = m2support.materialize(m2support.candidate("candidate_01"))
        cls.head = m2support.git_sha(
            os.path.join(cls.run_dir, "reference", "repos", "selfchat.git"), "main"
        )
        cls.reply = {
            "summary": "s",
            "projects": [
                {
                    "name": "selfchat",
                    "repo": "selfchat",
                    "overview": "o",
                    "relevance": "r",
                    "build_status": "success",
                    "claims": [
                        {
                            "claim": "commit claim",
                            "status": "verified",
                            "evidence": [{"type": "commit", "repo": "selfchat", "commit": cls.head}],
                        }
                    ],
                    "statements": [
                        {
                            "text": "code",
                            "evidence": [
                                {"type": "code", "repo": "selfchat", "path": "README.md", "start_line": 1, "end_line": 2}
                            ],
                        },
                        {
                            "text": "build",
                            "evidence": [{"type": "build", "repo": "selfchat", "quote": "Compiling 'demo.py'..."}],
                        },
                    ],
                }
            ],
            "plan": [],
        }

    def _write(self, folder, name, value):
        path = os.path.join(folder, name)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(value, handle)
        return path

    def test_cli_accepts_a_resolving_reply(self):
        with tempfile.TemporaryDirectory() as folder:
            source = self._write(folder, "brief.json", self.reply)
            output = os.path.join(folder, "verified.json")
            code = evidence_verifier.main(["--run", self.run_dir, "--kind", "brief", "--file", source, "--json", output])
            self.assertEqual(code, 0)
            with open(output, encoding="utf-8") as handle:
                verified = json.load(handle)
        self.assertEqual(verified["projects"][0]["claims"][0]["status"], "verified")
        self.assertEqual(len(verified["projects"][0]["statements"]), 2)

    def test_reference_store_matches_the_harness_rejections(self):
        from evidence_verifier import ReferenceStore

        store = ReferenceStore(self.run_dir)
        bad = [
            {"type": "code", "repo": "selfchat", "path": "README.md", "start_line": True, "end_line": 2},
            {"type": "code", "repo": "selfchat", "path": "README.md", "start_line": "1", "end_line": 2},
            {"type": "code", "repo": "selfchat", "path": "../escape.py", "start_line": 1, "end_line": 2},
            {"type": "commit", "repo": "selfchat", "commit": "ABCDEF0"},
            {"type": "answer", "turn": True, "quote": "x"},
        ]
        for value in bad:
            with self.subTest(value=value):
                with self.assertRaises(EvidenceError):
                    store.resolve(value)

    def test_cli_rejects_a_tampered_commit_and_drops_the_claim(self):
        bad = json.loads(json.dumps(self.reply))
        bad["projects"][0]["claims"][0]["evidence"][0]["commit"] = "0" * 40
        with tempfile.TemporaryDirectory() as folder:
            source = self._write(folder, "brief.json", bad)
            output = os.path.join(folder, "verified.json")
            evidence_verifier.main(["--run", self.run_dir, "--kind", "brief", "--file", source, "--json", output])
            with open(output, encoding="utf-8") as handle:
                verified = json.load(handle)
        claim = verified["projects"][0]["claims"][0]
        self.assertEqual(claim["evidence"], [])
        self.assertEqual(claim["status"], "unverifiable")


if __name__ == "__main__":
    unittest.main()
