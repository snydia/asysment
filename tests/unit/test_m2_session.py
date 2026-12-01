"""The seven Copilot methods, the stdio loop, ranking and the LLM backends."""

import json
import os
import subprocess
import sys
import unittest

import m2support
from interviewer import config
from interviewer.llm.runtime import LLM
from interviewer.util.deadline import Deadline

AREAS = ("ownership", "understanding", "design_reasoning", "job_fit")


def _one_line(value):
    return isinstance(value, str) and "\n" not in value and "\r" not in value


class StartAndBriefTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session, cls.params = m2support.new_session(m2support.candidate("candidate_02"))

    def test_brief_has_one_project_per_resume_project(self):
        brief = self.session.brief
        self.assertEqual(set(brief), {"summary", "projects", "plan"})
        self.assertEqual(
            sorted(project["name"] for project in brief["projects"]), ["Campus Eats", "Splitkar"]
        )
        keys = [project.relevance_score.key for project in self.session.projects]
        self.assertEqual(keys, sorted(keys))
        for project in brief["projects"]:
            self.assertIn(project["build_status"], ("success", "failure", "unknown"))
            self.assertTrue(project["overview"])
            self.assertTrue(project["relevance"])
            self.assertTrue(project["statements"])

    def test_build_status_equals_the_harness_result(self):
        with open(os.path.join(m2support.candidate("candidate_02"), "candidate.json"), encoding="utf-8") as handle:
            data = json.load(handle)
        expected = dict((item["repo"], item["status"]) for item in data["build_results"])
        for project in self.session.brief["projects"]:
            self.assertEqual(project["build_status"], expected[project["repo"]])

    def test_every_statement_and_verified_claim_resolves(self):
        for project in self.session.brief["projects"]:
            for statement in project["statements"]:
                self.assertTrue(statement["evidence"])
                for item in statement["evidence"]:
                    self.session.store.resolve(item)
            for claim in project["claims"]:
                if claim["status"] in ("verified", "contradicted"):
                    self.assertTrue(
                        any(item["type"] in ("code", "commit", "build") for item in claim["evidence"])
                    )
                for item in claim["evidence"]:
                    self.session.store.resolve(item)

    def test_failed_build_project_reports_failure_and_quotes_the_log(self):
        session, _params = m2support.new_session(m2support.candidate("candidate_06"))
        projects = dict((project["name"], project) for project in session.brief["projects"])
        self.assertEqual(projects["emberkv"]["build_status"], "failure")
        self.assertEqual(projects["pagesim"]["build_status"], "success")
        build_statements = [
            statement
            for statement in projects["emberkv"]["statements"]
            if any(item["type"] == "build" for item in statement["evidence"])
        ]
        self.assertTrue(build_statements)
        self.assertIn("failure", build_statements[0]["text"])
        quote = [item for item in build_statements[0]["evidence"] if item["type"] == "build"][0]["quote"]
        self.assertIn("fatal error", quote)

    def test_start_with_missing_paths_returns_a_minimal_valid_brief(self):
        from interviewer.api import Session

        session = Session()
        brief = session.start({}, [], {}, [], "copilot")
        self.assertEqual(set(brief), {"summary", "projects", "plan"})
        self.assertTrue(brief["summary"])
        self.assertEqual(brief["projects"], [])


class SuggestAndRecordTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = m2support.candidate("candidate_02")

    def test_suggestion_is_anchored_one_line_and_resolves(self):
        session, _params = m2support.new_session(self.folder)
        suggestion = session.suggest()
        self.assertTrue(suggestion["question"])
        self.assertTrue(_one_line(suggestion["question"]))
        self.assertTrue(_one_line(suggestion["reason"]))
        self.assertIn(suggestion["area"], AREAS)
        self.assertTrue(suggestion["evidence"])
        for item in suggestion["evidence"]:
            session.store.resolve(item)

    def test_asked_increments_and_the_cap_yields_null(self):
        session, _params = m2support.new_session(self.folder)
        for turn in range(config.MAX_QUESTIONS):
            suggestion = session.suggest()
            self.assertTrue(suggestion["question"], turn)
            self.assertEqual(session.asked(suggestion["question"]), {})
            self.assertEqual(session.asked_count, turn + 1)
        capped = session.suggest()
        self.assertIsNone(capped["question"])
        self.assertTrue(_one_line(capped["reason"]))
        self.assertEqual(capped["evidence"], [])

    def test_record_empty_answer(self):
        session, _params = m2support.new_session(self.folder)
        session.suggest()
        feedback = session.record("   ")
        self.assertEqual(feedback["assessment"], "No answer was given.")
        self.assertIsNone(feedback["follow_up"])
        self.assertEqual(feedback["evidence"], [])

    def test_record_non_empty_answer_quotes_the_raw_answer(self):
        session, _params = m2support.new_session(self.folder)
        session.suggest()
        answer = " ".join("word%d" % index for index in range(20))
        feedback = session.record(answer)
        self.assertIsNone(feedback["follow_up"])
        self.assertEqual(len(feedback["evidence"]), 1)
        item = feedback["evidence"][0]
        self.assertEqual(item["type"], "answer")
        self.assertEqual(item["turn"], 1)
        self.assertIn(item["quote"], answer)
        self.assertEqual(len(item["quote"].split(" ")), 12)

    def test_out_of_order_calls_never_raise(self):
        from interviewer.api import Session

        session = Session()
        self.assertIsNone(session.suggest()["question"])
        self.assertEqual(session.asked("anything"), {})
        self.assertEqual(session.record("an answer")["follow_up"], None)
        self.assertEqual(set(session.notes()), {"verified", "contradicted", "unclear"})
        self.assertEqual(session.report()["verdict"], "Inconclusive")
        self.assertEqual(session.rank("jd", [])["ranking"], [])


class NotesAndReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session, _params = m2support.new_session(m2support.candidate("candidate_01"))

    def test_notes_have_all_keys_and_verified_entries_carry_repository_evidence(self):
        notes = self.session.notes()
        self.assertEqual(set(notes), {"verified", "contradicted", "unclear"})
        self.assertTrue(notes["verified"])
        for note in notes["verified"]:
            self.assertTrue(
                any(item["type"] in ("code", "commit", "build") for item in note["evidence"])
            )

    def test_notes_after_an_answer_do_not_claim_verified(self):
        session, _params = m2support.new_session(m2support.candidate("candidate_01"))
        session.suggest()
        session.record("I wrote the storage layer.")
        notes = session.notes()
        self.assertEqual(notes["verified"], [])

    def test_report_is_inconclusive_with_no_levels(self):
        report = self.session.report()
        self.assertEqual(report["verdict"], "Inconclusive")
        self.assertEqual(report["evidence"], [])
        for area, skill in report["skills"].items():
            self.assertIn(area, AREAS)
            self.assertIsNone(skill["level"])
        self.assertEqual(len(report["job_fit"]), len(self.session.requirements))
        for entry in report["job_fit"]:
            self.assertIsNone(entry["level"])
            self.assertEqual([item["type"] for item in entry["evidence"]], ["job_description"])
        for project in report["projects"]:
            self.assertEqual(project["verdict"], "Inconclusive")
        self.assertTrue(report["heuristics"])
        for heuristic in report["heuristics"]:
            self.assertNotIn(heuristic["raw_value"], (None,))
            self.assertNotIn(heuristic["threshold"], (None,))


class RankTest(unittest.TestCase):
    def test_rank_is_a_deterministic_stub_in_candidate_id_order(self):
        from interviewer.api import Session

        session = Session()
        reports = [{"candidate": "candidate_03"}, {"candidate": "candidate_01"}, {"candidate": "candidate_02"}]
        first = session.rank("jd", reports)
        second = session.rank("jd", reports)
        self.assertEqual(first, second)
        self.assertEqual(
            [entry["candidate"] for entry in first["ranking"]],
            ["candidate_01", "candidate_02", "candidate_03"],
        )
        for entry in first["ranking"]:
            self.assertTrue(_one_line(entry["reason"]))

    def test_rank_does_not_import_the_llm_package(self):
        code = (
            "import sys\n"
            "from interviewer.api import Session\n"
            "Session().rank('jd', [{'candidate': 'a'}, {'candidate': 'b'}])\n"
            "bad = [name for name in sys.modules if name.startswith('interviewer.llm')]\n"
            "print(','.join(sorted(bad)))\n"
        )
        env = dict(os.environ)
        env["INTERVIEWER_LLM_BACKEND"] = "template"
        done = subprocess.run(
            [sys.executable, "-c", code],
            cwd=m2support.ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(done.returncode, 0, done.stderr.decode("utf-8", "replace"))
        self.assertEqual(done.stdout.decode().strip(), "")


class LlmBackendTest(unittest.TestCase):
    def test_mock_backend_is_deterministic_and_returns_copies(self):
        env = dict(os.environ)
        env["INTERVIEWER_LLM_BACKEND"] = "mock"
        previous = os.environ.get("INTERVIEWER_LLM_BACKEND")
        os.environ["INTERVIEWER_LLM_BACKEND"] = "mock"
        try:
            backend = LLM.load()
            self.assertEqual(backend.backend, "mock")
            first = backend.generate("claims", {"project": "p"})
            second = backend.generate("claims", {"project": "p"})
            self.assertEqual(first, second)
            self.assertIsNot(first, second)
            first["claims"][0]["text"] = "mutated"
            self.assertNotEqual(backend.generate("claims", {})["claims"][0]["text"], "mutated")
            for kind in ("claims", "jd_requirements", "brief_summary", "question_bank"):
                self.assertIsInstance(backend.generate(kind, {}), dict)
            self.assertEqual(backend.generate("unknown_kind", {}), {})
        finally:
            if previous is None:
                os.environ.pop("INTERVIEWER_LLM_BACKEND", None)
            else:
                os.environ["INTERVIEWER_LLM_BACKEND"] = previous

    def test_template_backend_returns_none(self):
        previous = os.environ.get("INTERVIEWER_LLM_BACKEND")
        os.environ["INTERVIEWER_LLM_BACKEND"] = "template"
        try:
            backend = LLM.load()
            self.assertEqual(backend.backend, "template")
            self.assertIsNone(backend.generate("claims", {}))
        finally:
            if previous is None:
                os.environ.pop("INTERVIEWER_LLM_BACKEND", None)
            else:
                os.environ["INTERVIEWER_LLM_BACKEND"] = previous

    def test_default_backend_degrades_to_template_without_raising(self):
        previous = os.environ.pop("INTERVIEWER_LLM_BACKEND", None)
        try:
            backend = LLM.load()
            self.assertIn(backend.backend, ("llama", "template"))
            if backend.backend == "template":
                self.assertIsNone(backend.generate("claims", {}))
        finally:
            if previous is not None:
                os.environ["INTERVIEWER_LLM_BACKEND"] = previous

    def test_expired_deadline_returns_none(self):
        backend = LLM("mock")
        self.assertIsNone(backend.generate("claims", {}, Deadline(-1)))


class StdioMainTest(unittest.TestCase):
    def test_one_valid_json_line_per_request_and_exit_zero(self):
        requests = [
            "this is not json",
            json.dumps({"method": "unknown", "params": {}}),
            json.dumps({"method": "asked", "params": {}}),
            json.dumps({"method": "suggest", "params": {}}),
            json.dumps(
                {
                    "method": "start",
                    "params": {
                        "resume": {},
                        "repos": [],
                        "job_description": {},
                        "build_results": [],
                        "mode": "copilot",
                    },
                }
            ),
        ]
        env = dict(os.environ)
        env["INTERVIEWER_LLM_BACKEND"] = "template"
        done = subprocess.run(
            [sys.executable, "copilot.py"],
            cwd=m2support.ROOT,
            input=("\n".join(requests) + "\n").encode("utf-8"),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(done.returncode, 0, done.stderr.decode("utf-8", "replace"))
        lines = [line for line in done.stdout.decode("utf-8").split("\n") if line]
        self.assertEqual(len(lines), len(requests))
        payloads = [json.loads(line) for line in lines]
        self.assertIn("error", payloads[0])
        self.assertIn("error", payloads[1])
        self.assertIn("error", payloads[2])
        self.assertIn("result", payloads[3])
        self.assertIn("result", payloads[4])
        self.assertEqual(payloads[3]["result"]["question"], None)
        self.assertTrue(payloads[4]["result"]["summary"])

    def test_copilot_class_delegates_all_seven_methods(self):
        import copilot

        instance = copilot.Copilot()
        self.assertEqual(instance.asked("q"), {})
        self.assertEqual(instance.notes()["contradicted"], [])
        self.assertEqual(instance.report()["verdict"], "Inconclusive")
        self.assertEqual(instance.rank("jd", [])["ranking"], [])
        self.assertIsNone(instance.suggest()["question"])
        self.assertIsNone(instance.record("")["follow_up"])


if __name__ == "__main__":
    unittest.main()
