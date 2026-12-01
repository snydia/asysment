"""History features for ownership heuristics (DESIGN section 4.3).

A git failure returns neutral features with ``None`` values; it never raises.
Vendored and generated paths are excluded from the surviving-line share.
"""

from datetime import datetime

from ..config import BLAME_FILE_CAP, MAX_FILE_BYTES
from ..evidence.model import HistoryFeatures

_VENDORED_SEGMENTS = ("node_modules", "dist", "build", "target", ".git", "vendor")
_VENDORED_SUFFIXES = (".min.js", ".lock", "package-lock.json", "yarn.lock", "poetry.lock")
_CODE_SUFFIXES = (
    ".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".c", ".h", ".cpp", ".cc", ".hpp", ".hxx",
)


def _excluded(path):
    segments = path.lower().split("/")[:-1]
    if any(segment in _VENDORED_SEGMENTS for segment in segments):
        return True
    lowered = path.lower()
    if any(lowered.endswith(suffix) for suffix in _VENDORED_SUFFIXES):
        return True
    return False


def _is_test_path(path):
    lowered = path.lower()
    pieces = lowered.split("/")
    if any(piece in ("test", "tests", "__tests__") for piece in pieces):
        return True
    name = pieces[-1] if pieces else ""
    return ".test." in name or ".spec." in name or name.startswith("test_") or "test." in name


def _parse_date(value):
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _author_matches(commit, identity):
    email = (commit.email or "").lower()
    local = email.split("@", 1)[0]
    if email and email in set(value.lower() for value in identity.emails):
        return True
    if local and local in set(value.lower() for value in identity.handles):
        return True
    name = (commit.name or "").strip().lower()
    if name and name in set(value.strip().lower() for value in identity.names):
        return True
    return False


def _neutral(repo_name, latest):
    return HistoryFeatures(repo=repo_name, ok=False, latest_commit=latest)


def analyze_history(repo, identity):
    """Return :class:`HistoryFeatures` for ``repo``."""
    try:
        repo_name = getattr(repo, "name", None)
        if not repo_name:
            repo_name = getattr(repo, "path", "").rstrip("/").split("/")[-1]
        commits = repo.commits()
        latest = repo.head()
        if not commits:
            return _neutral(repo_name, latest)
        ordered = list(reversed(commits))  # oldest first
        first = _parse_date(ordered[0].author_date)
        last = _parse_date(ordered[-1].author_date)
        span_days = None
        if first is not None and last is not None:
            span_days = max(0, (last - first).days)
        candidate_commits = sum(1 for commit in commits if _author_matches(commit, identity))
        commit_share = round(float(candidate_commits) / len(commits), 6)
        stats = repo.numstat()
        total_added = 0
        largest = 0
        code_commits = 0
        test_commits = 0
        for sha in sorted(stats):
            rows = stats[sha]
            added = 0
            touches_code = False
            touches_test = False
            for path, add, _delete in rows:
                if _excluded(path):
                    continue
                added += add
                if path.lower().endswith(_CODE_SUFFIXES):
                    touches_code = True
                if _is_test_path(path):
                    touches_test = True
            total_added += added
            largest = max(largest, added)
            if touches_code:
                code_commits += 1
            if touches_test:
                test_commits += 1
        bulk_ratio = round(float(largest) / total_added, 6) if total_added else None
        test_coevolution = round(float(test_commits) / code_commits, 6) if code_commits else None
        line_share = _line_share(repo, identity)
        return HistoryFeatures(
            repo=repo_name,
            ok=True,
            commit_count=len(commits),
            candidate_commits=candidate_commits,
            commit_share=commit_share,
            line_share=line_share,
            first_date=ordered[0].author_date or None,
            last_date=ordered[-1].author_date or None,
            span_days=span_days,
            bulk_ratio=bulk_ratio,
            test_coevolution=test_coevolution,
            merge_count=repo.merge_count(),
            latest_commit=latest,
            file_count=len(repo.ls_files()),
        )
    except Exception:
        name = getattr(repo, "path", "").rstrip("/").split("/")[-1]
        return _neutral(name, None)


def _line_share(repo, identity):
    emails = set(value.lower() for value in identity.emails)
    handles = set(value.lower() for value in identity.handles)
    # ``blame`` reports the author email; a medium identity match only has
    # names, so map each blamed commit back to its author name as well.
    names = set(value.strip().lower() for value in identity.names)
    name_by_sha = {}
    try:
        for commit in repo.commits():
            name_by_sha[commit.sha] = (commit.name or "").strip().lower()
    except Exception:
        name_by_sha = {}
    candidate_lines = 0
    total_lines = 0
    checked = 0
    for entry in sorted(repo.ls_files(), key=lambda item: item.path):
        if checked >= BLAME_FILE_CAP:
            break
        if not entry.regular or _excluded(entry.path):
            continue
        if not entry.path.lower().endswith(_CODE_SUFFIXES):
            continue
        size = getattr(entry, "size", None)
        if size is not None and size > MAX_FILE_BYTES:
            continue
        data = repo.show(entry.path)
        if data is None or len(data) > MAX_FILE_BYTES:
            continue
        checked += 1
        for sha, email in repo.blame(entry.path):
            total_lines += 1
            lowered = (email or "").lower()
            matched = lowered in emails or lowered.split("@", 1)[0] in handles
            if not matched and names and name_by_sha.get(sha) in names:
                matched = True
            if matched:
                candidate_lines += 1
    if total_lines == 0:
        return None
    return round(float(candidate_lines) / total_lines, 6)
