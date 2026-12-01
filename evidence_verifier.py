"""Public verifier entry point (DESIGN section 6.5).

The same rules the reply builders use, exposed as functions and as a CLI that
checks a saved reply against one harness run folder.
"""

import argparse
import json
import os
import sys

from interviewer.evidence.store import EvidenceError, path_problem
from interviewer.evidence.verify import verify_reply
from interviewer.util.text import normalize_ws


class ReferenceStore(object):
    """Resolve evidence against a harness run folder without touching git clones."""

    def __init__(self, run_dir, answers=None):
        from harness.reference import Reference

        self.reference = Reference(run_dir)
        self.answers = dict(answers or {})

    def _build_texts(self, repo):
        return [normalize_ws(text) for text in self.reference.build_texts(repo)]

    def resolve(self, value):
        if not isinstance(value, dict):
            raise EvidenceError("an evidence entry is not an object")
        kind = value.get("type")
        if kind == "code":
            repo = value.get("repo")
            path = value.get("path")
            start = value.get("start_line")
            end = value.get("end_line")
            if not isinstance(start, int) or isinstance(start, bool) or not isinstance(
                end, int
            ) or isinstance(end, bool):
                raise EvidenceError("a code evidence object needs integer line numbers")
            if not isinstance(path, str) or not path:
                raise EvidenceError("a code evidence object needs a path")
            reason = path_problem(path)
            if reason is not None:
                raise EvidenceError("the path %r cannot be used: %s" % (path, reason))
            try:
                count, problem = self.reference.line_count(repo, path)
            except Exception as exc:
                raise EvidenceError("the repository or file cannot be read: %s" % (exc,))
            if problem is not None:
                raise EvidenceError(problem)
            if start < 1 or end < start or end > count:
                raise EvidenceError("the line range does not fit the file")
            return value
        if kind == "commit":
            from harness.reference import is_commit_id

            repo = value.get("repo")
            commit = value.get("commit")
            if not isinstance(commit, str) or not is_commit_id(commit):
                raise EvidenceError(
                    "a commit evidence object needs a 7 to 40 character lowercase hex id"
                )
            try:
                problem = self.reference.commit_problem(repo, commit)
            except Exception as exc:
                raise EvidenceError("the repository cannot be read: %s" % (exc,))
            if problem is not None:
                raise EvidenceError(problem)
            return value
        if kind == "build":
            repo = value.get("repo")
            if repo not in self.reference.repo_names:
                raise EvidenceError("the repository %r is unknown" % (repo,))
            quote = value.get("quote")
            if quote is not None:
                wanted = normalize_ws(quote)
                try:
                    sources = self._build_texts(repo)
                except Exception as exc:
                    raise EvidenceError("the build texts cannot be read: %s" % (exc,))
                if not wanted or not any(wanted in text for text in sources):
                    raise EvidenceError("the build quote was not found")
            return value
        if kind == "resume":
            wanted = normalize_ws(value.get("quote"))
            if not wanted or wanted not in normalize_ws(self.reference.resume_text()):
                raise EvidenceError("the resume quote was not found")
            return value
        if kind == "job_description":
            wanted = normalize_ws(value.get("quote"))
            if not wanted or wanted not in normalize_ws(self.reference.job_description_text()):
                raise EvidenceError("the job-description quote was not found")
            return value
        if kind == "answer":
            turn = value.get("turn")
            if not isinstance(turn, int) or isinstance(turn, bool):
                raise EvidenceError("the answer turn is not an integer")
            raw = self.answers.get(turn)
            wanted = normalize_ws(value.get("quote"))
            if not raw or not wanted or wanted not in normalize_ws(raw):
                raise EvidenceError("the answer quote of turn %d was not found" % turn)
            return value
        raise EvidenceError("unknown evidence type %r" % (kind,))


def _run(kind, reply, store, turns=None):
    return verify_reply(kind, reply, store, turns)


def verify_brief(reply, store, turns=None):
    return _run("brief", reply, store, turns)


def verify_suggestion(reply, store, turns=None):
    return _run("suggestion", reply, store, turns)


def verify_feedback(reply, store, turns=None):
    return _run("feedback", reply, store, turns)


def verify_notes(reply, store, turns=None):
    return _run("notes", reply, store, turns)


def verify_report(reply, store, turns=None):
    return _run("report", reply, store, turns)


def verify_ranking(reply, store, turns=None):
    return _run("ranking", reply, store, turns)


KINDS = {
    "brief": verify_brief,
    "suggestion": verify_suggestion,
    "feedback": verify_feedback,
    "notes": verify_notes,
    "report": verify_report,
    "ranking": verify_ranking,
}


def _answers_from_transcript(run_dir):
    path = os.path.join(run_dir, "transcript.json")
    answers = {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            transcript = json.load(handle)
    except (OSError, ValueError):
        return answers
    turn = 0
    for call in transcript.get("calls") or []:
        if not isinstance(call, dict) or call.get("method") != "record":
            continue
        turn += 1
        params = call.get("params") or {}
        if isinstance(params.get("candidate_answer"), str):
            answers[turn] = params["candidate_answer"]
    return answers


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verify one saved reply against a harness run.")
    parser.add_argument("--run", required=True, help="a harness run folder")
    parser.add_argument("--kind", required=True, choices=sorted(KINDS))
    parser.add_argument("--file", required=True, help="the reply JSON file")
    parser.add_argument("--json", help="write the verified reply here")
    args = parser.parse_args(argv)
    with open(args.file, "r", encoding="utf-8") as handle:
        reply = json.load(handle)
    answers = _answers_from_transcript(args.run)
    store = ReferenceStore(args.run, answers)
    verified, downgrades = KINDS[args.kind](reply, store, answers)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(verified, handle, indent=1, sort_keys=True)
            handle.write("\n")
    for item in downgrades:
        sys.stderr.write("evidence_verifier: %s: %s\n" % (item.get("where"), item.get("message")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
