"""One rule table for job-description requirements (DESIGN 6.3).

Both the question bank and the job-fit table use this module, so a requirement
can never be attached to a question it does not fit and a level can never be
awarded without genuine substantiation.  A requirement is proven when the
turn's verbatim answer quote names its own technology or when the resolved code
or commit anchor carries that evidence.  Every check is deterministic and
explainable in one line.
"""

import re

from ..analysis.centrality import is_demoted
from ..analysis.gitrepo import GitRepo

_SOURCE_SUFFIXES = (
    ".py",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".ts",
    ".tsx",
    ".java",
    ".c",
    ".h",
    ".cc",
    ".cpp",
    ".hpp",
    ".go",
    ".rs",
)
_SCAN_LIMIT = 25

_SQL = re.compile(
    r"\b(?:sqlite3?|psycopg2?|sqlalchemy|mysql|postgres(?:ql)?|database|relational)\b"
    r"|\bselect\b[^\n]{0,120}\bfrom\b"
    r"|\bcreate\s+(?:table|index)\b"
    r"|\binsert\s+into\b"
    r"|\bpragma\b",
    re.IGNORECASE,
)
_HTTP = re.compile(
    r"\b(?:http\.server|httpserver|basehttprequesthandler|flask|fastapi|express"
    r"|requests|urllib|fetch|router|endpoint|api)\b"
    r"|\b(?:app|router)\.(?:get|post|put|delete|patch|route)\s*\("
    r"|\blisten\s*\(",
    re.IGNORECASE,
)
_TESTING = re.compile(r"\b(?:unittest|pytest|assert|def\s+test_|describe\s*\()", re.IGNORECASE)
_SCHEDULE = re.compile(r"\b(?:cron|scheduler?|apscheduler|periodic|Timer\s*\()", re.IGNORECASE)
_ETL = re.compile(r"\b(?:etl|pipeline|extract|transform|load)\b", re.IGNORECASE)
_QUALITY = re.compile(
    r"\b(?:duplicates?|missing|validat(?:e|ion)|quality|wrong\s+type|ValueError)\b",
    re.IGNORECASE,
)
_DESIGN = re.compile(
    r"\b(?:design|architecture|trade-?offs?|refactor|module|interface|class)\b",
    re.IGNORECASE,
)


class Rule(object):
    """One requirement family: answer terms, anchor evidence and an explanation."""

    __slots__ = ("tag", "triggers", "terms", "anchor", "explanation")

    def __init__(self, tag, triggers, terms, anchor, explanation):
        self.tag = tag
        self.triggers = tuple(triggers)
        self.terms = tuple(terms)
        self.anchor = anchor
        self.explanation = explanation


def _path_suffix(path):
    lowered = (path or "").lower()
    return lowered.endswith(_SOURCE_SUFFIXES)


def _sql_anchor(path, text):
    if (path or "").lower().endswith(".sql"):
        return True
    return bool(_SQL.search(text or ""))


def _python_anchor(path, text):
    del text
    return (path or "").lower().endswith(".py")


def _javascript_anchor(path, text):
    del text
    return (path or "").lower().endswith((".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx"))


def _testing_anchor(path, text):
    lowered = (path or "").lower()
    base = lowered.rsplit("/", 1)[-1]
    if base.startswith("test_") or base.endswith(("_test.py", ".test.js", ".spec.js", ".test.ts")):
        return True
    if "test" in lowered.split("/")[:-1] or "tests" in lowered.split("/")[:-1]:
        return True
    return bool(_TESTING.search(text or ""))


def _always(path, text):
    del path, text
    return True


def _version_control_anchor(path, text):
    """A commit anchor, a .gitignore or a changelog proves version control."""
    del text
    if not path:
        return True
    lowered = (path or "").lower()
    return lowered.endswith(".gitignore") or "changelog" in lowered


_RULES = (
    Rule(
        "sql",
        ("sql", "database", "relational", "postgres", "postgresql", "sqlite", "query", "queries"),
        (
            "sql",
            "sqlite",
            "sqlite3",
            "postgres",
            "postgresql",
            "psycopg",
            "psycopg2",
            "mysql",
            "database",
            "relational",
            "query",
            "queries",
            "select",
            "join",
            "schema",
            "table",
        ),
        _sql_anchor,
        "SQL needs a SQL/SQLite/PostgreSQL term in the answer or SQL statements in the anchored code.",
    ),
    Rule(
        "http",
        ("http", "rest", "api", "endpoint", "endpoints", "server"),
        ("http", "rest", "api", "endpoint", "endpoints", "server", "request", "response", "route", "url"),
        lambda path, text: bool(_HTTP.search(text or "")) or bool(_HTTP.search(path or "")),
        "The HTTP/API requirement needs request-handling evidence in the answer or the anchored code.",
    ),
    Rule(
        "python",
        ("python", "python3"),
        ("python", "python3", "stdlib", "standard library"),
        _python_anchor,
        "A Python requirement is proven by a Python term in the answer or a Python file anchor.",
    ),
    Rule(
        "javascript",
        ("javascript", "node", "node.js", "typescript"),
        ("javascript", "node", "node.js", "typescript"),
        _javascript_anchor,
        "A JavaScript requirement is proven by a JavaScript term in the answer or a JavaScript file anchor.",
    ),
    Rule(
        "testing",
        ("test", "tests", "tested", "unittest", "pytest", "coverage"),
        ("test", "tests", "tested", "unittest", "pytest", "coverage", "assert", "assertion"),
        _testing_anchor,
        "A testing requirement needs a test term in the answer or test/assert evidence in the anchored code.",
    ),
    Rule(
        "storage",
        ("storage", "persist", "append-only", "file", "files"),
        ("storage", "persist", "append", "append-only", "jsonl", "file", "files", "disk", "save", "saved"),
        lambda path, text: bool(
            re.search(r"\b(?:open\s*\(|json\.dumps|jsonl|persist|fs\.write|writeFile)", text or "")
        ),
        "A storage requirement needs a storage term in the answer or write/append evidence in the anchored code.",
    ),
    Rule(
        "version_control",
        ("git", "commit", "commits", "branch", "merge", "code review"),
        ("git", "commit", "commits", "branch", "merge", "merge request", "pull request", "review"),
        _version_control_anchor,
        "A version-control requirement is proven by a git term in the answer or a commit anchor.",
    ),
    Rule(
        "scheduling",
        ("cron", "schedule", "scheduler", "automation", "automate"),
        ("cron", "schedule", "scheduler", "automation", "automated", "periodic"),
        lambda path, text: bool(_SCHEDULE.search(text or "")),
        "A scheduling requirement needs a cron/schedule term in the answer or scheduler code in the anchor.",
    ),
    Rule(
        "etl",
        ("etl", "pipeline", "extract", "transform"),
        ("etl", "pipeline", "extract", "transform", "load"),
        lambda path, text: bool(_ETL.search(text or "")),
        "An ETL requirement needs an ETL/pipeline term in the answer or pipeline code in the anchor.",
    ),
    Rule(
        "data_quality",
        ("data quality", "duplicate", "duplicates", "missing", "validation", "validate"),
        ("duplicate", "duplicates", "missing", "validation", "validate", "quality", "wrong type"),
        lambda path, text: bool(_QUALITY.search(text or "")),
        "A data-quality requirement needs a validation term in the answer or validation code in the anchor.",
    ),
    Rule(
        "design",
        ("design", "architecture", "trade-off", "tradeoff", "object-oriented", "classes"),
        ("design", "architecture", "trade-off", "tradeoff", "refactor", "module", "interface", "class"),
        lambda path, text: bool(_DESIGN.search(path or "")) or text is not None,
        "A design requirement is proven by a design term in the answer or an anchored code span.",
    ),
    Rule(
        "generic",
        (),
        (),
        _always,
        "The requirement needs one of its own terms in the answer or a resolving code anchor.",
    ),
)

_STOPWORDS = frozenset(
    (
        "about",
        "after",
        "again",
        "also",
        "because",
        "been",
        "before",
        "being",
        "between",
        "could",
        "does",
        "each",
        "from",
        "have",
        "into",
        "more",
        "most",
        "must",
        "nice",
        "only",
        "other",
        "over",
        "should",
        "such",
        "than",
        "that",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "under",
        "understand",
        "using",
        "very",
        "what",
        "when",
        "where",
        "which",
        "while",
        "will",
        "with",
        "work",
        "write",
        "writing",
        "written",
        "your",
    )
)


def rule_for(requirement):
    """Return the :class:`Rule` whose triggers the requirement text names."""
    text = (getattr(requirement, "text", "") or "").lower()
    for rule in _RULES:
        if not rule.triggers:
            continue
        if any(trigger in text for trigger in rule.triggers):
            return rule
    return _RULES[-1]


def explain(requirement):
    """One line explaining what would substantiate this requirement."""
    return rule_for(requirement).explanation


def _generic_terms(text):
    terms = []
    for token in re.findall(r"[A-Za-z][A-Za-z0-9+#._-]{3,}", text or ""):
        lowered = token.casefold()
        if lowered in _STOPWORDS or lowered in terms:
            continue
        terms.append(lowered)
    return tuple(terms[:8])


def _terms(requirement):
    rule = rule_for(requirement)
    if rule.terms:
        return rule.terms
    return _generic_terms(getattr(requirement, "text", ""))


def _pattern(term):
    words = [re.escape(piece) for piece in str(term).split()]
    return re.compile(
        r"(?<![A-Za-z0-9_])" + r"\s+".join(words) + r"(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )


def quote_names_requirement(requirement, quote):
    """True when the verbatim answer quote names the requirement's technology."""
    if not isinstance(quote, str) or not quote.strip():
        return False
    for term in _terms(requirement):
        if _pattern(term).search(quote):
            return True
    return False


def anchor_proves(requirement, path, text):
    """True when the anchored code or commit carries the requirement evidence."""
    rule = rule_for(requirement)
    try:
        return bool(rule.anchor(path or "", text or ""))
    except Exception:
        return False


def requirement_proven(requirement, quote, anchor_items):
    """``(proven, explanation)`` for one graded turn against one requirement."""
    if quote_names_requirement(requirement, quote):
        return True, explain(requirement)
    for path, text in anchor_items or ():
        if anchor_proves(requirement, path, text):
            return True, explain(requirement)
    return False, explain(requirement)


# -- repository evidence -------------------------------------------------


def project_evidence(project, code_reader=None):
    """Paths, import spellings and core-file texts for one project.

    The scan reads only the core, non-demoted source files (at most
    ``_SCAN_LIMIT``), so the same call is cheap and deterministic.
    """
    facts = getattr(project, "facts_map", None) or {}
    paths = list(facts.get("files") or ())
    if not paths:
        paths = sorted((facts.get("file_lines") or {}).keys())
    ranked = [path for path in (facts.get("ranked_files") or ()) if path in set(paths)]
    ordered = ranked + [path for path in paths if path not in set(ranked)]
    imports = [str(item) for item in (facts.get("imports") or ())]
    texts = {}
    reader = code_reader or facts.get("code_reader")
    if callable(reader):
        repo = getattr(project, "repo", None)
        scanned = 0
        for path in ordered:
            if not _path_suffix(path) or is_demoted(path):
                continue
            if scanned >= _SCAN_LIMIT:
                break
            scanned += 1
            try:
                text = reader(repo, path)
            except Exception:
                text = ""
            if isinstance(text, str) and text:
                texts[path] = text
    return {"paths": paths, "imports": imports, "texts": texts}


def attachable(requirement, evidence):
    """True only when this project can honestly substantiate the requirement."""
    rule = rule_for(requirement)
    paths = (evidence or {}).get("paths") or ()
    imports = (evidence or {}).get("imports") or ()
    texts = (evidence or {}).get("texts") or {}
    tag = rule.tag
    if tag == "generic" or tag in ("version_control", "design", "storage"):
        return True
    if tag == "python":
        return any(path.lower().endswith(".py") for path in paths)
    if tag == "javascript":
        return any(
            path.lower().endswith((".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx"))
            for path in paths
        )
    if tag == "testing":
        return any(anchor_proves(requirement, path, texts.get(path, "")) for path in paths)
    if tag == "sql":
        if any(path.lower().endswith(".sql") for path in paths):
            return True
        if any(anchor_proves(requirement, "", module) for module in imports):
            return True
        return any(anchor_proves(requirement, path, text) for path, text in texts.items())
    if tag == "http":
        if any(anchor_proves(requirement, "", module) for module in imports):
            return True
        return any(anchor_proves(requirement, path, text) for path, text in texts.items())
    return any(anchor_proves(requirement, path, text) for path, text in texts.items())


# -- resolved anchor evidence -------------------------------------------


def _git_text(repo_path, path):
    try:
        data = GitRepo(repo_path).show(path)
    except Exception:
        return ""
    if not data:
        return ""
    return data.decode("utf-8", "replace")


def _project_facts(facts, repo):
    if isinstance(facts, dict) and repo in facts:
        return facts.get(repo) or {}
    return {}


def anchor_items(store, anchor, facts=None):
    """``[(path, text)]`` for a resovling code span or commit anchor."""
    if not isinstance(anchor, dict):
        return []
    repo = anchor.get("repo")
    kind = anchor.get("type")
    repo_path = (getattr(store, "repos", None) or {}).get(repo) if store is not None else None
    if kind == "code":
        path = anchor.get("path")
        start = anchor.get("start_line")
        end = anchor.get("end_line")
        if not isinstance(path, str) or not isinstance(start, int) or not isinstance(end, int):
            return []
        project_facts = _project_facts(facts, repo)
        reader = project_facts.get("code_reader")
        text = ""
        if callable(reader):
            try:
                text = reader(repo, path)
            except Exception:
                text = ""
        if not text and repo_path:
            text = _git_text(repo_path, path)
        lines = text.splitlines() if text else []
        span = "\n".join(lines[max(0, start - 1) : max(0, end)])
        return [(path, span)]
    if kind == "commit":
        sha = anchor.get("commit")
        if not repo_path or not isinstance(sha, str) or not sha:
            return []
        items = []
        try:
            git = GitRepo(repo_path)
            message = (git.messages() or {}).get(sha) or ""
            if message:
                items.append(("", message))
            changed = []
            for entry in (git.numstat() or {}).get(sha) or ():
                if entry:
                    changed.append(entry[0])
            for path in changed:
                items.append((path, ""))
        except Exception:
            return items
        return items
    return []


def facts_by_repo(projects):
    """``{repo: facts_map}`` for the projects of one session."""
    result = {}
    for project in projects or ():
        repo = getattr(project, "repo", None)
        if repo and repo not in result:
            result[repo] = getattr(project, "facts_map", None) or {}
    return result
