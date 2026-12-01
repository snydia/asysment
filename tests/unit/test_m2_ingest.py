"""Ingest: sanitized resumes, JD requirements and the build signal."""

import builtins
import json
import os
import tempfile
import unittest
from unittest import mock

import m2support
from interviewer.ingest.build import load_build
from interviewer.ingest.jd import JobDescription, load_jd, requirements
from interviewer.ingest.resume import load_resume, split_projects

EXPECTED_PROJECTS = {
    "candidate_01": [
        ("Tlawng Raft", "https://gitforge.example/puii-chhangte/tlawng-raft"),
        ("selfchat", "https://gitforge.example/puii-chhangte/selfchat"),
    ],
    "candidate_02": [
        ("Campus Eats", "https://gitforge.example/rimjhim-hz/campus-eats"),
        ("Splitkar", "https://gitforge.example/rimjhim-hz/splitkar"),
    ],
    "candidate_03": [
        ("Parcel Tracker", "https://gitforge.example/ruata-pachuau/parcel-tracker"),
        ("Roomsplit", "https://gitforge.example/ruata-pachuau/roomsplit"),
    ],
    "candidate_04": [
        ("Jotter API", "https://gitforge.example/zorosandhu/jotter-api"),
        ("logtally", "https://gitforge.example/zorosandhu/logtally"),
    ],
    "candidate_05": [
        ("SprintBoard", "https://gitforge.example/dvaghela-dev/sprint-board"),
        ("timetable-ics", "https://gitforge.example/dvaghela-dev/timetable-ics"),
    ],
    "candidate_06": [
        ("emberkv", "https://gitforge.example/anjali-nambiar/emberkv"),
        ("pagesim", "https://gitforge.example/anjali-nambiar/pagesim"),
    ],
}


class ResumeProjectsTest(unittest.TestCase):
    def test_all_six_resumes_parse_every_project_exactly_once(self):
        for name, expected in EXPECTED_PROJECTS.items():
            with self.subTest(candidate=name):
                doc = load_resume(os.path.join(m2support.candidate(name), "resume.txt"))
                projects = doc.projects
                self.assertEqual(len(projects), len(expected))
                self.assertEqual([project.name for project in projects], [item[0] for item in expected])
                self.assertEqual([project.url for project in projects], [item[1] for item in expected])
                self.assertEqual([project.resume_order for project in projects], list(range(len(expected))))
                for project in projects:
                    self.assertTrue(project.bullets, project.name)
                    self.assertNotIn("(", project.name)
                    self.assertIn(project.url, project.section_text)
                    for bullet in project.bullets:
                        self.assertIn(bullet, doc.raw)

    def test_expected_urls_come_from_the_candidate_file(self):
        for name in EXPECTED_PROJECTS:
            with self.subTest(candidate=name):
                folder = m2support.candidate(name)
                with open(os.path.join(folder, "candidate.json"), encoding="utf-8") as handle:
                    data = json.load(handle)
                doc = load_resume(os.path.join(folder, "resume.txt"))
                self.assertEqual(
                    sorted(project.url for project in doc.projects),
                    sorted(repo["url"] for repo in data["repos"]),
                )

    def test_resume_identity_fields(self):
        doc = load_resume(os.path.join(m2support.candidate("candidate_02"), "resume.txt"))
        self.assertEqual(doc.name, "Rimjhim Hazarika")
        self.assertIn("rimjhim.hazarika@mailbox.example", doc.emails)
        self.assertIn("rimjhim-hz", doc.handles)

    def test_project_without_a_url_has_no_repo(self):
        folder = m2support.fixture("candidate_no_repo")
        projects = load_resume(os.path.join(folder, "resume.txt")).projects
        self.assertEqual([project.name for project in projects], ["notes-tool", "paper-sketch"])
        self.assertEqual(projects[0].url, "https://gitforge.example/topa-sample/notes-tool")
        self.assertEqual(projects[1].url, "")
        self.assertTrue(projects[1].bullets)

    def test_heading_with_and_without_dates(self):
        raw = (
            "Name\n\nPROJECTS\n"
            "No Dates Here\nhttps://h.example/me/one\n- Did something small.\n\n"
            "With Dates - subtitle (Jan 2026 - Feb 2026)\nhttps://h.example/me/two\n- Did another thing.\n\n"
            "Piped | Mar 2026\nhttps://h.example/me/three\n- Did a third thing.\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as handle:
            handle.write(raw)
            path = handle.name
        try:
            projects = load_resume(path).projects
        finally:
            os.unlink(path)
        self.assertEqual([project.name for project in projects], ["No Dates Here", "With Dates", "Piped"])
        self.assertEqual([project.url for project in projects][1], "https://h.example/me/two")

    def test_split_projects_is_stable(self):
        doc = load_resume(os.path.join(m2support.candidate("candidate_01"), "resume.txt"))
        first = split_projects(doc)
        second = split_projects(doc)
        self.assertEqual(first, second)


class RequirementsTest(unittest.TestCase):
    def test_all_seven_job_descriptions_have_four_must_and_two_nice(self):
        paths = [os.path.join(m2support.candidate("candidate_0%d" % n), "job_description.md") for n in range(1, 7)]
        paths.append(os.path.join(m2support.ROOT, "ranking", "job_description.md"))
        for path in paths:
            with self.subTest(jd=os.path.basename(os.path.dirname(path))):
                parsed = requirements(load_jd(path))
                self.assertEqual(len(parsed), 6)
                self.assertEqual(sum(1 for item in parsed if item.priority == "must"), 4)
                self.assertEqual(sum(1 for item in parsed if item.priority == "nice"), 2)
                self.assertEqual([item.id for item in parsed], ["r1", "r2", "r3", "r4", "r5", "r6"])
                for item in parsed:
                    self.assertIn(
                        item.type,
                        (
                            "programming",
                            "testing",
                            "design",
                            "version_control",
                            "data_storage",
                            "http_api",
                            "collaboration",
                            "language",
                            "other",
                        ),
                    )
                    self.assertTrue(item.text)
                    self.assertTrue(item.jd_quote)

    def test_wrapped_bullets_join_into_one_requirement(self):
        parsed = requirements(load_jd(os.path.join(m2support.candidate("candidate_02"), "job_description.md")))
        self.assertIn("collections and exceptions", parsed[0].text)
        self.assertEqual(parsed[0].type, "language")
        self.assertIn("collections and", parsed[0].jd_quote)

    def test_priorities_default_to_must_and_survive_a_blank_line(self):
        text = (
            "# Role\n\n## Requirements\n\n"
            "- Before any label counts as must.\n\n"
            "Must have:\n\n"
            "- M one.\n"
            "  and its wrapped tail.\n\n"
            "Nice to have:\n\n"
            "- N one.\n\n"
            "- N two after a blank line.\n\n"
            "Must have:\n"
            "- M two.\n"
        )
        parsed = requirements(JobDescription(raw=text, path="", lines=tuple(text.split("\n"))))
        self.assertEqual([item.priority for item in parsed], ["must", "must", "nice", "nice", "must"])
        self.assertIn("and its wrapped tail", parsed[1].text)

    def test_document_without_a_requirements_heading_uses_its_bullets(self):
        text = "- First item.\n- Second item.\n"
        parsed = requirements(JobDescription(raw=text, path="", lines=tuple(text.split("\n"))))
        self.assertEqual(len(parsed), 2)
        self.assertTrue(all(item.priority == "must" for item in parsed))


class BuildSignalTest(unittest.TestCase):
    def _failed_entry(self):
        _run_dir, params = m2support.materialize(m2support.candidate("candidate_06"))
        return [entry for entry in params["build_results"] if entry["repo"] == "emberkv"][0]

    def test_failed_build_has_no_run_output_and_does_not_read_it(self):
        entry = self._failed_entry()
        self.assertIsNone(entry["run_output_path"])
        self.assertIsNone(entry["run_exit_code"])
        real_open = builtins.open

        def guarded(path, *args, **kwargs):
            if str(path).endswith("run_output.txt"):
                raise AssertionError("load_build touched a missing run output file")
            return real_open(path, *args, **kwargs)

        with mock.patch("builtins.open", guarded):
            signal = load_build(entry)
        self.assertEqual(signal.status, "failure")
        self.assertIsNone(signal.run_output_path)
        self.assertIsNone(signal.run_exit_code)
        self.assertEqual(signal.run_output_text, "")
        self.assertIn("fatal error", signal.log_text)

    def test_missing_log_file_is_read_as_empty(self):
        with tempfile.TemporaryDirectory() as folder:
            missing = os.path.join(folder, "nope.log")
            signal = load_build(
                {"repo": "x", "build_exit_code": 2, "build_log_path": missing, "run_output_path": missing}
            )
        self.assertEqual(signal.status, "failure")
        self.assertEqual(signal.log_text, "")
        self.assertEqual(signal.run_output_text, "")

    def test_status_is_copied_from_the_exit_code_never_inferred(self):
        success = load_build({"repo": "x", "status": "failure", "build_exit_code": 0})
        failure = load_build({"repo": "y", "status": "success", "build_exit_code": 2})
        self.assertEqual(success.status, "success")
        self.assertEqual(failure.status, "failure")

    def test_successful_build_reads_the_run_output(self):
        _run_dir, params = m2support.materialize(m2support.candidate("candidate_01"))
        entry = [item for item in params["build_results"] if item["repo"] == "selfchat"][0]
        signal = load_build(entry)
        self.assertEqual(signal.status, "success")
        self.assertIn("Ran 61 tests", signal.run_output_text)


if __name__ == "__main__":
    unittest.main()
