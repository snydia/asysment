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
from ..heuristics import constant_value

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
_SCAN_LIMIT = constant_value("requirement_evidence_scan_limit", 25)

_SQL = re.compile(
    r"\b(?:sqlite3?|psycopg2?|sqlalchemy|mysql|postgres(?:ql)?)\b"
    r"|\bselect\b[^;\n]{0,120}\bfrom\b"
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
# ``load`` alone is a function name (``store.load``) and ``pipeline`` alone is a
# build pipeline, so ETL needs a second, data-movement word in the same line.
_ETL = re.compile(
    r"\betl\b"
    r"|\b(?:extract|transform)\b[^;]{0,80}\b(?:transform|load|pipeline|warehouse)\b"
    r"|\b(?:pipeline|warehouse|dataframe)\b[^;]{0,80}\b(?:extract|transform|load|etl)\b",
    re.IGNORECASE,
)
_QUALITY = re.compile(
    r"\b(?:duplicates?|missing|validat(?:e|ion)|quality|wrong\s+type|ValueError)\b",
    re.IGNORECASE,
)
_DESIGN = re.compile(
    r"\b(?:design|architecture|trade-?offs?|refactor|module|interface|class)\b",
    re.IGNORECASE,
)
_STORAGE = re.compile(
    r"\b(?:open\s*\(|json\.dumps|jsonl|persist|fs\.write|writeFile|append\w*"
    r"|\.write\s*\()",
    re.IGNORECASE,
)
# Only container-technology names prove a Docker requirement: "containers" is
# ordinary C++/data-structure vocabulary (``std::vector`` is a container), so it
# can never carry a container requirement on its own.
_DOCKER = re.compile(
    r"\b(?:docker|dockerfile|kubernetes|kubectl|k8s)\b",
    re.IGNORECASE,
)
_REDIS = re.compile(
    r"\b(?:redis|memcached|cach(?:e|ing)|ttl)\b|\.setex\s*\(",
    re.IGNORECASE,
)
_JAVA = re.compile(r"\b(?:public|private|protected)\s+(?:static\s+)?class\b|\bimport\s+java\.")
_CPP = re.compile(r"#include\s*[<\"]|\bstd::|\btemplate\s*<")
# Generic file-write/open/append code is ordinary Python and proves nothing
# about Linux, so the anchor needs a real OS/shell/system signal.
_LINUX = re.compile(
    r"\b(?:linux|posix|unix|shell|bash|systemd|syscall|kernel)\b"
    r"|(?:^|[\s\"'`(])(?:/proc|/etc|/dev|/var)(?:/|\b)"
    r"|\b(?:chmod|chown|apt-get)\b"
    r"|\b(?:alpine|debian|ubuntu)\b"
    r"|#!\s*/bin/(?:sh|bash)\b"
    r"|\b(?:dockerfile|docker-compose)\b",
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


def _design_anchor(path, text):
    """Only an actual design term proves a design requirement.

    The anchor text is the resolved code span (or commit message); an unrelated
    span with no design vocabulary proves nothing.
    """
    return bool(_DESIGN.search(path or "")) or bool(_DESIGN.search(text or ""))


def _storage_anchor(path, text):
    del path
    return bool(_STORAGE.search(text or ""))


def _version_control_anchor(path, text):
    """A commit message, a .gitignore or a changelog proves version control.

    An empty path is the commit-message anchor, so the message itself must be
    present: an empty commit message proves nothing.
    """
    if not path:
        return bool(text)
    lowered = (path or "").lower()
    return lowered.endswith(".gitignore") or "changelog" in lowered


def _is_dockerfile(path):
    """True for a Dockerfile or compose file name.

    Only these file names can carry a container definition.  In particular a
    ``FROM`` line means nothing outside them: Python's ``from pathlib import
    Path`` starts with the same three letters.
    """
    base = (path or "").lower().rsplit("/", 1)[-1]
    return base == "dockerfile" or base.startswith("dockerfile.") or base.startswith("docker-compose")


def _docker_anchor(path, text):
    if _is_dockerfile(path):
        return True
    return bool(_DOCKER.search(text or ""))


def _redis_anchor(path, text):
    lowered = (path or "").lower()
    if "redis" in lowered.rsplit("/", 1)[-1]:
        return True
    return bool(_REDIS.search(text or ""))


def _java_anchor(path, text):
    lowered = (path or "").lower()
    if lowered.endswith(".java"):
        return True
    return bool(_JAVA.search(text or ""))


def _cpp_anchor(path, text):
    lowered = (path or "").lower()
    if lowered.endswith((".c", ".h", ".cc", ".cpp", ".hpp")):
        return True
    return bool(_CPP.search(text or ""))


def _linux_anchor(path, text):
    """A Linux requirement needs a real OS/shell/system signal.

    Generic file-write/open/append code is ordinary Python and proves nothing
    here; a Dockerfile, a shell script, a system path, a distro/package command
    or POSIX/syscall/systemd vocabulary does.
    """
    lowered = (path or "").lower()
    if _is_dockerfile(path):
        return True
    if lowered.endswith((".sh", ".bash")):
        return True
    return bool(_LINUX.search(text or ""))


# Order is precedence: the first rule whose triggers the requirement text names
# wins.  Language rules and ``testing`` come before ``docker`` and ``http``, so a
# "C++17 ... standard containers" requirement resolves to ``cpp`` rather than
# ``docker`` and "unit tests or API tests" resolves to ``testing`` rather than
# ``http``.
_RULES = (
    Rule(
        "sql",
        ("sql", "database", "relational", "postgres", "postgresql", "sqlite", "query", "queries"),
        (
            # Only distinctive SQL evidence: a generic noun (table, query,
            # schema, ...) also names JSON, lists, CLI output and parcels, so it
            # can never prove SQL on its own.  A term containing ``...`` is a
            # SQL select shape: its words in order around a real column list.
            "sql",
            "sqlite",
            "sqlite3",
            "postgres",
            "postgresql",
            "psycopg",
            "psycopg2",
            "mysql",
            "relational database",
            "select ... from",
            "insert into",
            "create table",
        ),
        _sql_anchor,
        "SQL needs a SQL/SQLite/PostgreSQL term in the answer or SQL statements in the anchored code.",
    ),
    Rule(
        "python",
        ("python", "python3"),
        ("python", "python3", "stdlib", "standard library"),
        _python_anchor,
        "A Python requirement is proven by a Python term in the answer or a Python file anchor.",
    ),
    Rule(
        "java",
        ("java", "jvm"),
        ("java", "jdk", "jvm", "maven", "gradle"),
        _java_anchor,
        "A Java requirement is proven by a Java term in the answer or a Java file anchor.",
    ),
    Rule(
        "cpp",
        ("c++", "cpp", "c plus plus"),
        ("c++", "cpp", "std::", "template"),
        _cpp_anchor,
        "A C++ requirement is proven by a C++ term in the answer or a C/C++ file anchor.",
    ),
    Rule(
        "testing",
        ("test", "tests", "tested", "unittest", "pytest", "coverage"),
        ("test", "tests", "tested", "unittest", "pytest", "coverage", "assert", "assertion"),
        _testing_anchor,
        "A testing requirement needs a test term in the answer or test/assert evidence in the anchored code.",
    ),
    Rule(
        "http",
        # A requirement only asks for HTTP when it names the protocol or its
        # request-handling vocabulary; a bare "API" also appears in "API
        # documentation", which is a writing requirement, not a server one.
        ("http", "rest", "endpoint", "endpoints", "server"),
        ("http", "rest", "api", "endpoint", "endpoints", "server", "request", "response", "route", "url"),
        lambda path, text: bool(_HTTP.search(text or "")) or bool(_HTTP.search(path or "")),
        "The HTTP/API requirement needs request-handling evidence in the answer or the anchored code.",
    ),
    Rule(
        "javascript",
        ("javascript", "node", "node.js", "typescript"),
        ("javascript", "node", "node.js", "typescript"),
        _javascript_anchor,
        "A JavaScript requirement is proven by a JavaScript term in the answer or a JavaScript file anchor.",
    ),
    Rule(
        "storage",
        ("storage", "persist", "append-only", "file", "files"),
        ("storage", "persist", "append", "append-only", "jsonl", "file", "files", "disk", "save", "saved"),
        _storage_anchor,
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
        _design_anchor,
        "A design requirement is proven by a design term in the answer or in the anchored code span.",
    ),
    Rule(
        "docker",
        # A requirement asks for containers only when it names the technology:
        # "container"/"containers" alone is C++ and data-structure vocabulary.
        ("docker", "dockerfile", "kubernetes", "k8s"),
        ("docker", "dockerfile", "container", "containers", "kubernetes", "k8s", "deployment"),
        _docker_anchor,
        "A container requirement needs Docker/Kubernetes evidence in the answer or the anchored file.",
    ),
    Rule(
        "redis",
        ("redis", "memcached", "caching", "cache"),
        ("redis", "memcached", "cache", "caching", "ttl", "key-value"),
        _redis_anchor,
        "A caching requirement needs Redis/cache evidence in the answer or the anchored code.",
    ),
    Rule(
        "linux",
        # Specific technology rules win first: "JavaScript on Linux" resolves to
        # javascript and "Docker containers on Linux" to docker, while a
        # requirement that names only Linux/POSIX resolves here.
        ("linux", "posix", "unix", "shell", "bash", "systemd", "syscall", "kernel"),
        (
            "linux",
            "posix",
            "unix",
            "shell",
            "bash",
            "systemd",
            "syscall",
            "kernel",
            "/proc",
            "/etc",
            "/dev",
            "/var",
            "chmod",
            "chown",
            "apt-get",
            "alpine",
            "debian",
            "ubuntu",
        ),
        _linux_anchor,
        "A Linux requirement needs Linux/POSIX/shell/systemd/syscall evidence in the answer or the anchored code.",
    ),
    Rule(
        "generic",
        (),
        (),
        None,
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
    """Return the :class:`Rule` whose triggers the requirement text names.

    Every trigger is matched on word boundaries, exactly like ``_pattern``, so
    ``test`` never fires inside ``latest`` and ``api`` never inside ``rapid``.
    """
    text = getattr(requirement, "text", "") or ""
    for rule, patterns in _TRIGGER_PATTERNS:
        if patterns and any(pattern.search(text) for pattern in patterns):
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


_COLUMN_REF = r"(?:[A-Za-z_][A-Za-z0-9_]*\s*\.\s*)?[A-Za-z_][A-Za-z0-9_]*"
_SQL_SELECT_LIST = (
    r"\s*(?:\*|"
    + _COLUMN_REF
    + r"(?:\s*\([^)\n]*\))?(?:\s*,\s*"
    + _COLUMN_REF
    + r"(?:\s*\([^)\n]*\))?)*)\s+"
)


def _pattern(term):
    """Case-insensitive whole-word/phrase pattern for one answer term.

    A term containing ``...`` is a SQL select shape: its left word, a real
    column list, then its right word (``select ... from``).  Requiring the
    column list keeps generic English such as "select a file from the menu"
    from reading as SQL while ``select id, name from notes`` still matches.
    """
    text = str(term)
    if text.casefold() == "c++":
        # ``C++17``/``C++20`` name the language together with its standard, so
        # the two-digit version follows the name and must not break the match.
        body = r"c\+\+(?:\d{2})?"
    elif "..." in text:
        left, right = text.split("...", 1)
        body = r"\s+".join(re.escape(piece) for piece in left.split())
        body += _SQL_SELECT_LIST
        body += r"\s+".join(re.escape(piece) for piece in right.split())
    else:
        body = r"\s+".join(re.escape(piece) for piece in text.split())
    return re.compile(
        r"(?<![A-Za-z0-9_])" + body + r"(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )


_TRIGGER_PATTERNS = tuple(
    (rule, tuple(_pattern(trigger) for trigger in rule.triggers)) for rule in _RULES
)


def _terms_in(requirement, chunks):
    """True when one of the requirement's own terms appears in ``chunks``.

    Used for the requirement families that have no dedicated technology anchor
    (``generic``, and the project-level checks for ``design`` and
    ``version_control``): they are attachable only when the requirement's own
    vocabulary actually occurs in the project or anchor evidence.
    """
    patterns = tuple(_pattern(term) for term in _terms(requirement))
    if not patterns:
        return False
    for chunk in chunks:
        text = chunk if isinstance(chunk, str) else ""
        if not text:
            continue
        if any(pattern.search(text) for pattern in patterns):
            return True
    return False

# A negator that scopes over a matched term turns it into a denial, never
# evidence: "I did not use SQL" must not prove SQL.  The contraction form has to
# be matched without a leading word boundary ("didn't" is one word run).
_NEGATOR = re.compile(
    r"\b(?:not|no|never|without)\b|n['\u2019]t\b", re.IGNORECASE
)
# Clauses inside one sentence: a negator after a comma/contrast does not scope
# back over a positive mention ("I was not sure, but we used PostgreSQL").
_CLAUSE_SPLIT = re.compile(
    r"[,;]|\b(?:but|however|yet|although|though|whereas)\b", re.IGNORECASE
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _clause_starts(sentence):
    """Offsets where each clause of ``sentence`` begins."""
    starts = [0]
    for separator in _CLAUSE_SPLIT.finditer(sentence):
        starts.append(separator.end())
    return starts


def _negated_at(sentence, offset):
    """True when a negator in the clause that holds ``offset`` scopes over it."""
    start = 0
    for candidate in _clause_starts(sentence):
        if candidate <= offset:
            start = candidate
        else:
            break
    clause_end = len(sentence)
    for separator in _CLAUSE_SPLIT.finditer(sentence, offset):
        clause_end = separator.start()
        break
    return bool(_NEGATOR.search(sentence[start:clause_end]))


def quote_names_requirement(requirement, quote):
    """True when the verbatim answer quote names the requirement's technology.

    Matching is case-insensitive on word boundaries, and a term a negator scopes
    over does not count: an explicit denial never proves a requirement.
    """
    if not isinstance(quote, str) or not quote.strip():
        return False
    patterns = tuple(_pattern(term) for term in _terms(requirement))
    for sentence in _SENTENCE_SPLIT.split(quote):
        if not sentence:
            continue
        for pattern in patterns:
            for match in pattern.finditer(sentence):
                if not _negated_at(sentence, match.start()):
                    return True
    return False


def anchor_proves(requirement, path, text):
    """True when the anchored code or commit carries the requirement evidence."""
    rule = rule_for(requirement)
    if rule.anchor is None:
        # A generic requirement is proven only by its own vocabulary: the
        # anchor path or text must actually carry one of its terms.
        return _terms_in(requirement, (path or "", text or ""))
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
    paths = list((evidence or {}).get("paths") or ())
    imports = [str(item) for item in ((evidence or {}).get("imports") or ())]
    texts = dict((evidence or {}).get("texts") or {})
    tag = rule.tag
    if tag == "generic":
        return _terms_in(requirement, paths + imports + list(texts.keys()) + list(texts.values()))
    if tag == "design" or tag == "version_control":
        # The requirement's own vocabulary (design terms, git terms) has to
        # occur in the project evidence; an unrelated project proves neither.
        return _terms_in(requirement, paths + imports + list(texts.values()))
    if tag == "storage":
        # Storage needs real write/append/persist evidence in the scanned code,
        # not merely a file that happens to live under a storage-sounding name.
        return any(_storage_anchor(path, text) for path, text in texts.items())
    if tag == "python":
        return any(path.lower().endswith(".py") for path in paths)
    if tag == "javascript":
        return any(
            path.lower().endswith((".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx"))
            for path in paths
        )
    if tag == "testing":
        return any(anchor_proves(requirement, path, texts.get(path, "")) for path in paths)
    if tag == "docker":
        # A Dockerfile or compose file is direct container evidence even when
        # the scanned sources never mention Docker; otherwise the scanned code
        # must name the technology itself.
        if any(_is_dockerfile(path) for path in paths):
            return True
        return any(_docker_anchor(path, text) for path, text in texts.items())
    if tag == "linux":
        # A shell script, Dockerfile or compose file is direct Linux evidence
        # even when there is no scanned text; otherwise the code must carry a
        # real OS/shell/system signal.
        if any(_linux_anchor(path, "") for path in paths):
            return True
        return any(_linux_anchor(path, text) for path, text in texts.items())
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
        lines = text.split("\n") if text else []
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
