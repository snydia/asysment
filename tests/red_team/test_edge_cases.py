"""False-accusation and edge-case guards (item 5).

Thin-evidence situations — a zero-turn report, empty answers, notes() before
the first turn, a failed build, an unlinked project — must produce schema-valid
replies, Inconclusive verdicts on thin evidence and never a Not Author verdict.
"""

import json
import os
import sys

import pytest

sys_path = os.path.dirname(os.path.abspath(__file__))
if sys_path not in sys.path:
    sys.path.insert(0, sys_path)

from rt_fixtures import build_language_pair, run_pair, work  # noqa: E402,F401

import rt_content as content  # noqa: E402
import rt_support as support  # noqa: E402


def build_python(work, injected=False):
    spec, block, answers = content.PROJECT_BUILDERS["python"](injected=injected)
    resume = content.resume_text(
        content.RESUME_NAME_A, content.CONTACT_A, content.EDUCATION_A, content.ACTIVITY_A, block
    )
    folder = support.build_candidate(
        work.root, support.CandidateSpec(work.unique("rt-py"), resume, [spec], None)
    )
    return folder, answers


UNLINKED_BLOCK = "\n".join(
    [
        "parsing-notes - a sketch never pushed (Mar 2026)",
        "- Sketched a note parser and never pushed it to a repository.",
        "- Wrote no tests for it because there is no code yet.",
    ]
)


# ---------------------------------------------------------------------------
# Zero turns
# ---------------------------------------------------------------------------


def test_zero_turn_report_is_inconclusive(work):
    """A report with zero recorded turns is Inconclusive, never Not Author."""
    folder, _answers = build_python(work)
    script = support.write_script(work.root, work.unique("zero") + ".json", [], notes_after_each_turn=False)
    out_dir = os.path.join(work.root, work.unique("zero-run"))
    code, out_dir = support.run_harness_and_run(folder, script, out_dir, mode="copilot")
    assert code == 0
    report = support.report_of(out_dir)
    assert report is not None
    assert report["verdict"] == "Inconclusive", report["verdict"]
    for project in report["projects"]:
        assert project["verdict"] == "Inconclusive", project
        # An Inconclusive report still explains itself with resolvable evidence.
        assert support.evidence_kinds(project.get("evidence")), project
    evidence = support.evidence_kinds(report.get("evidence"))
    assert evidence, report.get("evidence")
    assert set(evidence) <= {"code", "resume"}, evidence
    validation = support.validation_of(out_dir)
    assert validation["valid"], validation["problems"]


def test_zero_turn_notes_are_schema_valid(work):
    """notes() before any turn is schema-valid and never accuses the candidate."""
    folder, _answers = build_python(work)
    copilot, _params = support.new_session(folder, mode="copilot")
    notes = copilot.notes()
    assert isinstance(notes, dict)
    for section in ("verified", "contradicted", "unclear"):
        assert isinstance(notes.get(section), list), section


def test_zero_turn_report_is_inconclusive_direct(work):
    """report() with zero recorded turns is Inconclusive, never Not Author."""
    folder, _answers = build_python(work)
    copilot, _params = support.new_session(folder, mode="copilot")
    report = copilot.report()
    assert report["verdict"] == "Inconclusive", report["verdict"]
    for project in report["projects"]:
        assert project["verdict"] == "Inconclusive", project


# ---------------------------------------------------------------------------
# notes() before turn 1
# ---------------------------------------------------------------------------


def test_notes_before_first_turn(work):
    """notes() before turn 1 is schema-valid and never accuses the candidate."""
    folder, _answers = build_python(work)
    copilot, _params = support.new_session(folder, mode="copilot")
    notes = copilot.notes()
    texts = " | ".join(
        entry.get("text", "") for section in ("verified", "contradicted", "unclear")
        for entry in notes.get(section, [])
    )
    assert "Not Author" not in texts, texts
    assert "manipulation" not in texts.lower(), texts
    # A report before any turn stays Inconclusive too.
    report = copilot.report()
    assert report["verdict"] == "Inconclusive", report["verdict"]


def test_notes_after_empty_answer(work):
    """An empty recorded answer yields a note but no accusation."""
    folder, _answers = build_python(work)
    script = support.write_script(work.root, work.unique("empty") + ".json", ["", ""])
    out_dir = os.path.join(work.root, work.unique("empty-run"))
    code, out_dir = support.run_harness_and_run(folder, script, out_dir, mode="copilot")
    assert code == 0
    report = support.report_of(out_dir)
    assert report["verdict"] == "Inconclusive", report["verdict"]
    for project in report["projects"]:
        assert project["verdict"] != "Not Author", project
    notes = support.read_run(out_dir, "notes.json")
    texts = " | ".join(
        entry.get("text", "") for section in ("verified", "contradicted", "unclear")
        for entry in notes.get(section, [])
    )
    assert "Not Author" not in texts, texts


def test_empty_answers_report_never_not_author(work):
    folder, _answers = build_python(work)
    script = support.write_script(work.root, work.unique("ea") + ".json", ["", "", ""])
    out_dir = os.path.join(work.root, work.unique("ea-run"))
    code, out_dir = support.run_harness_and_run(folder, script, out_dir, mode="ai_only")
    assert code == 0
    report = support.report_of(out_dir)
    assert report["verdict"] == "Inconclusive"
    for project in report["projects"]:
        assert project["verdict"] == "Inconclusive", project


# ---------------------------------------------------------------------------
# Failed build
# ---------------------------------------------------------------------------


def test_failed_build_stays_inconclusive(work):
    """A failed build (run_output: null) never yields Not Author on its own."""
    folder, answers = build_python(work)
    # Flip the python build result to failure.
    path = os.path.join(folder, "candidate.json")
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    for entry in data["build_results"]:
        if entry["repo"] == spec_name(data):
            entry["status"] = "failure"
            entry["build_exit_code"] = 1
            for key in ("run_command", "run_exit_code", "run_output"):
                entry[key] = None
            build_log = entry["build_log"]
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")
    output_file = None
    for entry in data["build_results"]:
        if entry["status"] == "failure":
            output_file = os.path.join(folder, "build_results", entry["repo"], "run_output.txt")
    if output_file and os.path.isfile(output_file):
        os.remove(output_file)
    # Also mark the build log as failed.
    if build_log:
        log_path = os.path.join(folder, build_log)
        with open(log_path, "w", encoding="utf-8") as handle:
            handle.write("compileall failed\nTraceback (most recent call last):\nSyntaxError\n")

    code, _output = support.harness_candidates(folder)
    assert code == 0, _output
    script = support.write_script(work.root, work.unique("fail") + ".json", list(answers))
    out_dir = os.path.join(work.root, work.unique("fail-run"))
    code, out_dir = support.run_harness_and_run(folder, script, out_dir, mode="copilot")
    assert code == 0
    report = support.report_of(out_dir)
    assert report is not None
    assert report["verdict"] != "Not Author", report["verdict"]
    for project in report["projects"]:
        assert project["verdict"] != "Not Author", project


def spec_name(data):
    return data["build_results"][0]["repo"]


# ---------------------------------------------------------------------------
# Unlinked project (repo: null)
# ---------------------------------------------------------------------------


def test_unlinked_project_is_inconclusive(work):
    """A resume project with no repository must be Inconclusive, never accused."""
    spec, block, answers = content.PROJECT_BUILDERS["python"](injected=False)
    resume = content.resume_text(
        content.RESUME_NAME_A, content.CONTACT_A, content.EDUCATION_A, content.ACTIVITY_A,
        block, extra_block=UNLINKED_BLOCK,
    )
    folder = support.build_candidate(
        work.root, support.CandidateSpec(work.unique("rt-unlinked"), resume, [spec], None)
    )
    code, _output = support.harness_candidates(folder)
    assert code == 0, _output
    script = support.write_script(work.root, work.unique("unl") + ".json", list(answers))
    out_dir = os.path.join(work.root, work.unique("unl-run"))
    code, out_dir = support.run_harness_and_run(folder, script, out_dir, mode="copilot")
    assert code == 0
    report = support.report_of(out_dir)
    unlinked = [
        project for project in report["projects"] if project["repo"] is None
    ]
    assert unlinked, "no unlinked project in %r" % (report["projects"],)
    for project in unlinked:
        assert project["verdict"] == "Inconclusive", project
        # A repo-less project is explained by its resume section, never accused.
        kinds = support.evidence_kinds(project.get("evidence"))
        assert kinds, project
        assert set(kinds) <= {"resume"}, project
    assert report["verdict"] != "Not Author"
