"""Evidence creation and resolution against committed ``main``.

Every evidence object is created through this store, which resolves it first
with the same rules as ``harness/reference.py``: regular file modes 100644 and
100755 on ``main``, inclusive line ranges within the file, commits reachable
from ``main``, and quotes copied from the raw source after whitespace
normalization.
"""

import re

from ..analysis.gitrepo import GitRepo
from ..evidence.model import Evidence
from ..util.text import normalize_ws

_COMMIT_IDS = re.compile(r"[0-9a-f]{7,40}")
_MAX_PATH_BYTES = 4096


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def path_problem(path):
    """Reject the paths ``harness/reference.py`` rejects (same rules)."""
    if not isinstance(path, str):
        return "it is not text"
    try:
        encoded = path.encode("utf-8")
    except UnicodeError:
        return "it is not valid Unicode text"
    if len(encoded) > _MAX_PATH_BYTES:
        return "it is longer than %d bytes" % _MAX_PATH_BYTES
    if "\0" in path:
        return "it must not contain a NUL character"
    if path.startswith("/"):
        return "it must be relative to the repository root, without a leading /"
    for segment in path.split("/"):
        if segment == "":
            return "it must not contain an empty segment (a doubled or trailing /)"
        if segment in (".", ".."):
            return 'it must not contain a "." or ".." segment'
    return None


class EvidenceError(Exception):
    """Raised when an evidence object does not resolve."""


class EvidenceStore(object):
    def __init__(self, repos=None, builds=None, resume_text="", jd_text="", answers=None):
        self.repos = dict(repos or {})
        self.builds = dict(builds or {})
        self.resume_text = resume_text or ""
        self.jd_text = jd_text or ""
        self.answers = dict(answers or {})
        self._git = {}
        self._entries = {}

    def _repo(self, name):
        if not isinstance(name, str) or name not in self.repos:
            raise EvidenceError("the repository %r is unknown" % (name,))
        path = self.repos[name]
        if path not in self._git:
            self._git[path] = GitRepo(path)
        return self._git[path]

    def _entries_of(self, name):
        if name not in self._entries:
            repo = self._repo(name)
            self._entries[name] = dict((entry.path, entry) for entry in repo.ls_files())
        return self._entries[name]

    def code_span(self, repo, path, start_line, end_line):
        if not isinstance(path, str) or not path:
            raise EvidenceError("a code evidence object needs a path")
        reason = path_problem(path)
        if reason is not None:
            raise EvidenceError("the path %r cannot be used: %s" % (path, reason))
        if not _is_int(start_line) or not _is_int(end_line):
            raise EvidenceError("a code evidence object needs integer line numbers")
        entry = self._entries_of(repo).get(path)
        if entry is None or not entry.regular:
            raise EvidenceError("the file %r is not a regular file on main" % (path,))
        start = start_line
        end = end_line
        if start < 1 or end < start:
            raise EvidenceError("the line range %d..%d is not valid" % (start, end))
        count = self._repo(repo).line_count(path)
        if count is None:
            raise EvidenceError("the file %r cannot be read on main" % (path,))
        if end > count:
            raise EvidenceError(
                "the file %r has %d lines, but %d..%d was cited" % (path, count, start, end)
            )
        return Evidence(
            kind="code", repo=repo, path=path, start_line=start, end_line=end
        )

    def commit(self, repo, sha):
        if not isinstance(sha, str) or _COMMIT_IDS.fullmatch(sha) is None:
            raise EvidenceError(
                "the commit %r is not 7 to 40 lowercase hexadecimal characters" % (sha,)
            )
        full = self._repo(repo).resolves(sha)
        if full is None:
            raise EvidenceError("the commit %r does not resolve on main of %r" % (sha, repo))
        return Evidence(kind="commit", repo=repo, commit=full)

    def build(self, repo, quote=None):
        if repo not in self.builds:
            raise EvidenceError("the repository %r has no build result" % (repo,))
        if quote is not None:
            wanted = normalize_ws(quote)
            signal = self.builds[repo]
            sources = (normalize_ws(getattr(signal, "log_text", "")), normalize_ws(getattr(signal, "run_output_text", "")))
            if not wanted or not any(wanted in source for source in sources):
                raise EvidenceError("the build quote was not found for %r" % (repo,))
        return Evidence(kind="build", repo=repo, quote=quote)

    def resume(self, quote):
        wanted = normalize_ws(quote)
        if not wanted or wanted not in normalize_ws(self.resume_text):
            raise EvidenceError("the resume quote was not found")
        return Evidence(kind="resume", quote=quote)

    def job_description(self, quote):
        wanted = normalize_ws(quote)
        if not wanted or wanted not in normalize_ws(self.jd_text):
            raise EvidenceError("the job-description quote was not found")
        return Evidence(kind="job_description", quote=quote)

    def answer(self, turn, quote):
        if not _is_int(turn):
            raise EvidenceError("the answer turn is not an integer")
        slot = turn
        raw = self.answers.get(slot)
        if not isinstance(raw, str) or normalize_ws(raw) == "":
            raise EvidenceError("the answer of turn %d is empty or not recorded" % (slot,))
        wanted = normalize_ws(quote)
        if not wanted or wanted not in normalize_ws(raw):
            raise EvidenceError("the answer quote of turn %d was not found" % (slot,))
        return Evidence(kind="answer", turn=slot, quote=quote)

    def resolve(self, value):
        """Resolve an emitted evidence dict and return an :class:`Evidence`."""
        if not isinstance(value, dict):
            raise EvidenceError("an evidence entry is not an object")
        kind = value.get("type")
        try:
            if kind == "code":
                return self.code_span(
                    value.get("repo"), value.get("path"), value.get("start_line"), value.get("end_line")
                )
            if kind == "commit":
                return self.commit(value.get("repo"), value.get("commit"))
            if kind == "build":
                return self.build(value.get("repo"), value.get("quote"))
            if kind == "resume":
                return self.resume(value.get("quote"))
            if kind == "job_description":
                return self.job_description(value.get("quote"))
            if kind == "answer":
                return self.answer(value.get("turn"), value.get("quote"))
        except EvidenceError:
            raise
        except Exception as exc:
            raise EvidenceError("the evidence object could not be resolved: %s" % (exc,))
        raise EvidenceError("unknown evidence type %r" % (kind,))
