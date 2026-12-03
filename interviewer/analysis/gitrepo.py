"""Read-only git plumbing on branch ``main`` (DESIGN section 4.3).

Every call is read-only, uses ``--no-pager --no-ext-diff --no-textconv
--literal-pathspecs`` and the hardening ``-c`` settings, and has a 20 s
timeout.  There is no checkout, no hook, no build and no import of candidate
code.  A git failure returns an empty or neutral value; it never raises.
"""

import os
import subprocess
from dataclasses import dataclass
from typing import Optional, Tuple

from ..config import GIT_TIMEOUT_SECONDS

_BASE = (
    "git",
    "--no-pager",
    "--no-replace-objects",
    "--literal-pathspecs",
    "-c",
    "safe.directory=*",
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.hooksPath=/dev/null",
)

_DIFF_COMMANDS = ("log", "blame", "diff", "show")

_GIT_ENV = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_SYSTEM": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_TERMINAL_PROMPT": "0",
    "LC_ALL": "C",
}


@dataclass(frozen=True)
class Commit(object):
    sha: str
    name: str
    email: str
    author_date: str
    subject: str


@dataclass(frozen=True)
class TreeEntry(object):
    mode: str
    path: str
    size: Optional[int] = None

    @property
    def regular(self):
        return self.mode in ("100644", "100755")


def _env():
    env = dict((key, value) for key, value in os.environ.items() if not key.startswith("GIT_"))
    env.update(_GIT_ENV)
    return env


class GitRepo(object):
    def __init__(self, path):
        self.path = path
        self.ok = os.path.isdir(path)

    def _run(self, args, text=True):
        command = list(_BASE) + ["-C", self.path]
        if args and args[0] in _DIFF_COMMANDS:
            command.extend([args[0], "--no-ext-diff", "--no-textconv"])
            command.extend(args[1:])
        else:
            command.extend(args)
        try:
            done = subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=GIT_TIMEOUT_SECONDS,
                env=_env(),
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return 1, b""
        if done.returncode != 0:
            return done.returncode, b""
        return 0, done.stdout

    def head(self):
        code, out = self._run(["rev-parse", "main"])
        if code != 0:
            return None
        value = out.decode("ascii", "replace").strip()
        return value or None

    def commits(self):
        fmt = "%H%x1f%an%x1f%ae%x1f%aI%x1f%s"
        code, out = self._run(["log", "--first-parent", "--format=" + fmt, "main"])
        if code != 0:
            return []
        result = []
        for line in out.decode("utf-8", "replace").splitlines():
            parts = line.split("\x1f")
            if len(parts) < 5 or not parts[0]:
                continue
            result.append(Commit(parts[0], parts[1], parts[2], parts[3], parts[4]))
        return result

    def messages(self):
        """Return ``{sha: full_message}`` for the first-parent log."""
        fmt = "%x1e%H%x1f%B"
        code, out = self._run(["log", "--first-parent", "--format=" + fmt, "main"])
        if code != 0:
            return {}
        result = {}
        for record in out.decode("utf-8", "replace").split("\x1e"):
            record = record.strip("\n")
            if not record:
                continue
            sha, separator, message = record.partition("\x1f")
            sha = sha.strip()
            if separator and sha:
                result[sha] = message
        return result

    def commit_count(self):
        code, out = self._run(["rev-list", "--count", "main"])
        if code != 0:
            return 0
        try:
            return int(out.decode("ascii", "replace").strip())
        except ValueError:
            return 0

    def merge_count(self):
        code, out = self._run(["rev-list", "--merges", "--count", "main"])
        if code != 0:
            return 0
        try:
            return int(out.decode("ascii", "replace").strip())
        except ValueError:
            return 0

    def numstat(self):
        """Return ``{sha: [(path, added, deleted), ...]}`` for the first-parent log."""
        fmt = "%x1e%H"
        code, out = self._run(["log", "--first-parent", "--numstat", "--format=" + fmt, "main"])
        if code != 0:
            return {}
        result = {}
        current = None
        # Use ``split("\n")`` rather than ``splitlines()``: \x1e is a Unicode
        # line boundary for ``str.splitlines`` and it is our record marker.
        for line in out.decode("utf-8", "replace").split("\n"):
            if line.startswith("\x1e"):
                current = line[1:].strip()
                if current:
                    result[current] = []
                continue
            if current is None or not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                continue
            added, deleted, path = parts
            try:
                added_value = int(added)
                deleted_value = int(deleted)
            except ValueError:
                added_value, deleted_value = 0, 0
            result[current].append((path, added_value, deleted_value))
        return result

    def ls_files(self):
        # ``-l`` gives the blob size, so the indexer can skip an oversized file
        # without reading it with ``cat-file blob`` first.
        code, out = self._run(["ls-tree", "-r", "-l", "-z", "main"])
        if code != 0:
            return []
        entries = []
        for record in out.split(b"\0"):
            if not record:
                continue
            meta, _tab, name = record.partition(b"\t")
            fields = meta.split(b" ")
            if len(fields) < 1:
                continue
            try:
                path = name.decode("utf-8")
            except UnicodeDecodeError:
                continue
            size = None
            if len(fields) >= 4:
                try:
                    size = int(fields[3])
                except ValueError:
                    size = None
            entries.append(
                TreeEntry(fields[0].decode("ascii", "replace"), path, size)
            )
        return entries

    def show(self, path):
        code, out = self._run(["cat-file", "blob", "main:" + path])
        if code != 0:
            return None
        return out

    def line_count(self, path):
        data = self.show(path)
        if data is None:
            return None
        lines = data.split(b"\n")
        if lines and lines[-1] == b"":
            lines.pop()
        return len(lines)

    def blame(self, path):
        """Return a list of ``(sha, author_email)`` per surviving line."""
        code, out = self._run(["blame", "--line-porcelain", "main", "--", path])
        if code != 0:
            return []
        rows = []
        sha = ""
        email = ""
        for line in out.decode("utf-8", "replace").splitlines():
            if line.startswith("\t"):
                rows.append((sha, email))
                continue
            parts = line.split(" ")
            if len(parts) >= 3 and len(parts[0]) == 40 and all(
                character in "0123456789abcdef" for character in parts[0]
            ):
                sha = parts[0]
                continue
            if line.startswith("author-mail "):
                email = line[len("author-mail "):].strip().strip("<>")
        return rows

    def resolves(self, commit):
        if not commit:
            return None
        code, out = self._run(["rev-parse", "--verify", "--quiet", commit + "^{commit}"])
        if code != 0:
            return None
        full = out.decode("ascii", "replace").strip()
        if not full:
            return None
        code, _out = self._run(["merge-base", "--is-ancestor", full, "main"])
        if code != 0:
            return None
        return full

    def patch(self, sha, path=None, *, context=0):
        """Return the unified diff of one commit, optionally for one path.

        Runs through the same hardening as every other git call and returns
        an empty string on any failure, so callers never need a try block.
        """
        if not sha:
            return ""
        sha = str(sha)
        if sha.startswith("-"):
            # A revision can never begin with a dash, so this is option
            # injection rather than a commit id.
            return ""
        args = ["show", "--format=", "--unified=%d" % max(0, int(context))]
        # ``--end-of-options`` keeps the sha from being parsed as a flag on
        # the git versions that support it; older versions still reject the
        # dash-prefixed sha above.
        args.extend(["--end-of-options", sha])
        if path:
            args.extend(["--", path])
        code, out = self._run(args)
        if code != 0:
            return ""
        return out.decode("utf-8", "replace")

    def blame_range(self, path, start_line, end_line):
        """Return ``[(sha, author_email), ...]`` for one inclusive line range."""
        try:
            start = max(1, int(start_line))
            end = max(start, int(end_line))
        except (TypeError, ValueError):
            return []
        code, out = self._run(
            ["blame", "--line-porcelain", "-L", "%d,%d" % (start, end), "main", "--", path]
        )
        if code != 0:
            return []
        rows = []
        sha = ""
        email = ""
        for line in out.decode("utf-8", "replace").splitlines():
            if line.startswith("\t"):
                rows.append((sha, email))
                continue
            parts = line.split(" ")
            if len(parts) >= 3 and len(parts[0]) == 40 and all(
                character in "0123456789abcdef" for character in parts[0]
            ):
                sha = parts[0]
                continue
            if line.startswith("author-mail "):
                email = line[len("author-mail "):].strip().strip("<>")
        return rows
