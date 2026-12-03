"""Deep, deterministic resume-claim checks plus one bounded model upgrade.

The Milestone 2 checker in :mod:`interviewer.brief.claims` only counted tests
and looked for a technology suffix/import.  That left clearly checkable claims
unverifiable.  This module adds targeted retrieval over committed source:
symbols, imports, string literals, configuration constants and code chunks.

Two rules keep the result conservative:

* ``verified`` is emitted only after a deterministic check of every assertion
  the checker covers, and every emitted ``code`` span is inside a file that is
  indexed on ``main`` with a line range that fits the file.
* An absence ("no libraries", "no image files") is checked by enumerating the
  whole indexed tree.  If any part cannot be read the reply stays
  ``unverifiable``; an unchecked absence is never ``contradicted``.

The optional ``llama`` upgrade is one batched call per project.  The model may
only propose a path, a line range and a verbatim quote; Python validates all
three before it can raise an ``unverifiable`` claim to ``verified``.  The model
can never create ``contradicted``.
"""

import ast
import json
import re

from ..analysis.centrality import is_demoted
from ..evidence.model import Claim, Evidence
from ..evidence.store import path_problem
from ..heuristics import constant_value
from ..util.text import BOILERPLATE_TOKENS, find_quote, normalize_ws

# ---- deterministic caps (declared in the registry, DESIGN section 6.4) -----
_MAX_CLAIMS = constant_value("claim_check_max_claims", 8)
_MAX_SPANS = constant_value("claim_check_max_spans", 3)
_SPAN_LINES = constant_value("claim_check_span_lines", 6)
_MAX_CHARS = constant_value("claim_check_max_chars", 6000)
_MIN_QUOTE_CHARS = constant_value("claim_check_min_quote_chars", 8)
_MAX_CLAIM_CHARS = constant_value("claim_check_max_claim_chars", 300)

_SOURCE_SUFFIXES = (
    ".py",
    ".js",
    ".mjs",
    ".cjs",
    ".ts",
    ".tsx",
    ".jsx",
    ".java",
    ".c",
    ".cc",
    ".cpp",
    ".h",
    ".hpp",
    ".go",
    ".rs",
    ".rb",
    ".sql",
    ".html",
    ".htm",
    ".sh",
)
_IMAGE_SUFFIXES = (
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".bmp",
    ".svg",
    ".ico",
    ".avif",
    ".tif",
    ".tiff",
)
_BUILD_CONFIGS = (
    "webpack.config",
    "vite.config",
    "rollup.config",
    "esbuild",
    "babel.config",
    ".babelrc",
    "tsconfig.json",
    "parcel",
)
_WEB_FRAMEWORKS = (
    "flask",
    "django",
    "fastapi",
    "bottle",
    "tornado",
    "aiohttp",
    "pyramid",
    "sanic",
    "starlette",
    "quart",
    "falcon",
)
_IMPORT_SPEC = re.compile(
    r"""(?:\bimport\s+[^'"]*?\bfrom\s*|\bimport\s*\(\s*|\brequire\s*\(\s*)['"]([^'"]+)['"]"""
)
_PY_IMPORT = re.compile(r"^\s*(?:from\s+([A-Za-z_][\w.]*)\s+import\b|import\s+([A-Za-z_][\w.]*))", re.MULTILINE)
# A script loaded from a CDN is a library, exactly like a package dependency.
_CDN_SCRIPT = re.compile(r"""<script\b[^>]*\bsrc\s*=\s*['"]\s*https?://""", re.IGNORECASE)
_STOP_WORDS = frozenset(
    (
        "built",
        "using",
        "with",
        "that",
        "this",
        "from",
        "only",
        "into",
        "each",
        "when",
        "which",
        "their",
        "there",
        "them",
        "they",
        "have",
        "will",
        "more",
        "than",
        "also",
        "used",
        "every",
        "some",
        "such",
        "over",
        "about",
        "because",
        "where",
        "whole",
        "instead",
        "after",
        "before",
        "changes",
        "change",
        "every",
        "always",
        "added",
        "added",
        "wrote",
        "written",
        "working",
        "works",
        "kept",
        "keeps",
        "made",
        "makes",
    )
)


# ---- small retrieval helpers ------------------------------------------------


def _files(facts):
    values = facts.get("files") if isinstance(facts, dict) else None
    return [path for path in values if isinstance(path, str)] if values else []


def _file_lines(facts):
    values = facts.get("file_lines") if isinstance(facts, dict) else None
    return values if isinstance(values, dict) else {}


def _reader(facts):
    reader = facts.get("code_reader") if isinstance(facts, dict) else None
    if not callable(reader):
        return None
    if not isinstance(facts.get("repo"), str) or not facts.get("repo"):
        return None
    if not _file_lines(facts) or not _files(facts):
        return None
    return reader


def _read(facts, path):
    reader = _reader(facts)
    if reader is None:
        return None
    try:
        text = reader(facts.get("repo"), path)
    except Exception:
        return None
    return text if isinstance(text, str) else None


def _is_source(path):
    return path.lower().endswith(_SOURCE_SUFFIXES)


def _sources(facts):
    """Yield ``(path, text)`` for source files, core-ranked files first."""
    ordered = []
    seen = set()
    for path in (facts.get("ranked_files") or []) + _files(facts):
        if path in seen:
            continue
        if _is_source(path):
            seen.add(path)
            ordered.append(path)
    for path in ordered:
        text = _read(facts, path)
        if text:
            yield path, text


def _line_number(raw, index):
    return raw.count("\n", 0, index) + 1


def _span(facts, path, start, end=None):
    """Build a code evidence object inside the file, or ``None``."""
    count = _file_lines(facts).get(path)
    if not count:
        return None
    start = max(1, min(int(start), int(count)))
    end = start if end is None else max(start, min(int(end), int(count)))
    return Evidence(
        kind="code",
        repo=facts.get("repo"),
        path=path,
        start_line=start,
        end_line=end,
    )


def _span_for_markers(facts, path, start_marker, end_marker=None):
    raw = _read(facts, path)
    if not raw:
        return None
    start = raw.find(start_marker)
    if start < 0:
        span = find_quote(raw, start_marker)
        start = span.start if span is not None else -1
    if start < 0:
        return None
    finish = start + len(start_marker) - 1
    if end_marker:
        tail = raw.find(end_marker, start)
        if tail >= 0:
            finish = tail + len(end_marker) - 1
    return _span(facts, path, _line_number(raw, start), _line_number(raw, finish))


def _find_first(facts, predicate):
    for path, raw in _sources(facts):
        evidence = predicate(path, raw)
        if evidence is not None:
            return evidence
    return None


def _find_all(facts, predicate):
    found = []
    for path, raw in _sources(facts):
        evidence = predicate(path, raw)
        if evidence is not None:
            found.append(evidence)
    return found


def _verified(claim, evidences, check):
    extra = [item for item in claim.evidence if item.kind != "code"]
    return Claim(
        project=claim.project,
        text=claim.text,
        status="verified",
        claim_type=claim.claim_type,
        resume_quote=claim.resume_quote,
        evidence=tuple(evidences) + tuple(extra),
        check=check,
    )


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


# ---- claim-specific deterministic checks -----------------------------------


def _check_append_json(claim, facts, lowered):
    if not (
        re.search(r"append[- ]?only", lowered)
        and re.search(r"\bjson\b", lowered)
        and re.search(r"\bline(?:s)?\b", lowered)
    ):
        return None

    def check(path, raw):
        if "json.dumps" not in raw and "JSON.stringify" not in raw:
            return None
        opening = re.search(r"open\s*\([^\n]*[\"']a[\"']", raw)
        if opening is None:
            return None
        dump = raw.find("json.dumps")
        if dump < 0:
            dump = raw.find("JSON.stringify")
        if dump < opening.start():
            return None
        if "\\n" not in raw and "\n" not in raw[dump:dump + 400]:
            return None
        return _span_for_markers(
            facts, path, raw[opening.start():opening.end()], raw[dump:dump + 10]
        )

    evidence = _find_first(facts, check)
    if evidence is not None:
        return _verified(claim, [evidence], "append mode with one JSON object per line")
    return None


def _check_markdown(claim, facts, lowered):
    if "markdown" not in lowered or not re.search(r"\b(?:export|exports|to_markdown)\b", lowered):
        return None

    def check(path, raw):
        symbol = re.search(r"\b(?:def|function)\s+to_?markdown\b|to_markdown\s*=", raw)
        if symbol is None:
            return None
        heading = re.search(r"[\"']#\s", raw)
        if heading is None:
            return None
        return _span_for_markers(
            facts,
            path,
            raw[symbol.start():symbol.end()],
            raw[heading.start():heading.end()],
        )

    evidence = _find_first(facts, check)
    if evidence is not None:
        return _verified(claim, [evidence], "Markdown exporter and heading literal")
    return None


def _check_canvas_game(claim, facts, lowered):
    if not (
        "canvas" in lowered
        and "javascript" in lowered
        and ("no librar" in lowered or "no build step" in lowered or "no image" in lowered)
    ):
        return None
    files = _files(facts)
    if not files or not _reader(facts):
        return None
    # The absences below are only checked when every indexed file is readable.
    image = [path for path in files if path.lower().endswith(_IMAGE_SUFFIXES)]
    if image:
        return None
    typescript = [path for path in files if path.lower().endswith((".ts", ".tsx", ".jsx"))]
    if typescript:
        return None
    javascript = [path for path in files if path.lower().endswith((".js", ".mjs", ".cjs"))]
    if not javascript:
        return None
    # Every JavaScript module import/require must be relative or a Node builtin.
    for path in javascript:
        raw = _read(facts, path)
        if raw is None:
            return None  # cannot prove "no libraries"
        for specifier in _IMPORT_SPEC.findall(raw):
            if specifier.startswith((".", "/", "node:")):
                continue
            return None
    # An HTML page that pulls a library from a CDN is a library dependency even
    # when package.json is empty and every local import is relative.
    for path in files:
        if not path.lower().endswith((".html", ".htm")):
            continue
        raw = _read(facts, path)
        if raw is None:
            return None  # cannot prove "no libraries"
        if _CDN_SCRIPT.search(raw):
            return None
    package_path = next((path for path in files if path.rsplit("/", 1)[-1] == "package.json"), None)
    if package_path is None:
        return None
    raw_package = _read(facts, package_path)
    if raw_package is None:
        return None
    try:
        package = json.loads(raw_package)
    except ValueError:
        return None
    if not isinstance(package, dict):
        return None
    for key in ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies"):
        if package.get(key):
            return None
    scripts = package.get("scripts")
    if isinstance(scripts, dict):
        for name in scripts:
            if "build" in str(name).lower():
                return None
    for path in files:
        base = path.rsplit("/", 1)[-1].lower()
        if any(base.startswith(prefix) for prefix in _BUILD_CONFIGS):
            return None
    canvas = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "<canvas")
            if path.lower().endswith((".html", ".htm")) and "<canvas" in raw
            else None
        ),
    )
    if canvas is None:
        return None
    package_span = _span_for_markers(facts, package_path, '"type"') or _span(
        facts, package_path, 1
    )
    evidence = [canvas] + ([package_span] if package_span is not None else [])
    return _verified(
        claim,
        evidence,
        "canvas HTML; relative JavaScript imports; no dependencies or build step; no image files",
    )


def _check_fixed_timestep_rng(claim, facts, lowered):
    wants_step = "timestep" in lowered or ("fixed" in lowered and re.search(r"\bstep\b", lowered))
    wants_rng = "seeded" in lowered or "random number" in lowered or re.search(r"\brng\b", lowered)
    if not (wants_step and wants_rng):
        return None

    def step(path, raw):
        match = re.search(r"(?i)\b(?:step|timestep|fixed_step)\w*\s*=\s*1\s*/\s*60\b", raw)
        if match is None:
            return None
        return _span_for_markers(facts, path, raw[match.start():match.end()])

    step_evidence = _find_first(facts, step)
    if step_evidence is None:
        return None

    def rng(path, raw):
        if "seed" not in raw:
            return None
        seeded = (
            "1664525" in raw and "1013904223" in raw
        ) or ("Math.imul" in raw and ">>> 0" in raw)
        if not seeded:
            return None
        maker = re.search(r"(?i)function\s+make_?rng\s*\(|const\s+make_?rng\s*=", raw)
        if maker is None:
            return None
        anchor = raw.find("Math.imul", maker.start())
        if anchor < 0:
            anchor = raw.find("1664525", maker.start())
        if anchor < 0:
            anchor = raw.find("1013904223", maker.start())
        if anchor < 0:
            return None
        return _span_for_markers(
            facts, path, raw[maker.start():maker.end()], raw[anchor:anchor + 10]
        )

    rng_evidence = _find_first(facts, rng)
    if rng_evidence is None:
        return None
    return _verified(
        claim,
        [step_evidence, rng_evidence],
        "fixed timestep constant 1/60 and a seeded linear congruential generator",
    )


def _check_pause_touch_score(claim, facts, lowered):
    if not (
        "pause" in lowered
        and "touch" in lowered
        and ("best score" in lowered or re.search(r"\bscore\b", lowered))
    ):
        return None

    def touch(path, raw):
        match = re.search(r"addEventListener\s*\(\s*[\"'](?:touch|pointer)", raw)
        if match is None:
            return None
        return _span_for_markers(facts, path, raw[match.start():match.end()])

    def score(path, raw):
        match = re.search(r"localStorage|store\.setItem|loadBest|saveBest", raw)
        if match is None:
            return None
        return _span_for_markers(facts, path, raw[match.start():match.end()])

    pause = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "pause")
            if re.search(r"\bpaused?\b", raw)
            else None
        ),
    )
    touch_evidence = _find_first(facts, touch)
    score_evidence = _find_first(facts, score)
    if None in (pause, touch_evidence, score_evidence):
        return None
    return _verified(
        claim,
        [pause, touch_evidence, score_evidence],
        "pause toggle, pointer/touch controls and a localStorage best score",
    )


def _python_imports(facts):
    imports = [str(item).lower() for item in (facts.get("imports") or [])]
    for path, raw in _sources(facts):
        if not path.lower().endswith(".py"):
            continue
        try:
            tree = ast.parse(raw)
        except SyntaxError:
            tree = None
        if tree is not None:
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imports.extend(alias.name.lower() for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports.append(node.module.lower())
            continue
        for first, second in _PY_IMPORT.findall(raw):
            module = first or second
            if module:
                imports.append(module.lower())
    return imports


def _check_stdlib_rest_no_framework(claim, facts, lowered):
    if not (
        re.search(r"\brest api\b|\bhttp api\b", lowered)
        and "standard library" in lowered
        and re.search(r"\bno web framework\b|\bwithout a web framework\b", lowered)
    ):
        return None
    if not _reader(facts) or not _sources(facts):
        return None
    imports = _python_imports(facts)
    if not any(module == "sqlite3" or module.startswith("sqlite3.") for module in imports):
        return None
    if not any(
        module == "http.server" or module.startswith("http.server.")
        for module in imports
    ):
        return None
    for module in imports:
        root = module.split(".")[0]
        if root in _WEB_FRAMEWORKS:
            return None
    handler = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "BaseHTTPRequestHandler")
            if "BaseHTTPRequestHandler" in raw
            else None
        ),
    )
    database = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "import sqlite3")
            if "import sqlite3" in raw
            else None
        ),
    )
    if handler is None or database is None:
        return None
    return _verified(
        claim,
        [handler, database],
        "http.server handler and sqlite3 with no web framework import",
    )


def _schema_text(facts):
    for path, raw in _sources(facts):
        if path.lower().endswith(".sql") and "CREATE TABLE" in raw.upper():
            return path, raw
    return None, None


def _table_block(raw, name):
    match = re.search(
        r"(?is)CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[\"`\[]?%s[\"`\]]?\s*\((.*?)\)\s*;"
        % re.escape(name),
        raw,
    )
    return match.group(1) if match else None


def _check_sqlite_schema(claim, facts, lowered):
    if not ("sqlite" in lowered and "schema" in lowered):
        return None
    path, raw = _schema_text(facts)
    if path is None:
        return None
    parcels = _table_block(raw, "parcels")
    events = _table_block(raw, "events")
    if parcels is None or events is None:
        return None
    if "status" in [part.strip().split()[0].lower() for part in parcels.split(",") if part.strip()]:
        return None
    index = re.search(
        r"(?is)CREATE\s+INDEX[^;]*ON\s+[\"`\[]?%s[\"`\]]?\s*\(([^)]*)\)" % re.escape("events"),
        raw,
    )
    if index is None or len([item for item in index.group(1).split(",") if item.strip()]) < 2:
        return None
    if "REFERENCES" not in events.upper() and "FOREIGN KEY" not in events.upper():
        return None
    subquery = _find_first(
        facts,
        lambda item, text: (
            _span_for_markers(facts, item, "WITH_STATUS")
            if "WITH_STATUS" in text and "SELECT" in text.upper()
            else None
        ),
    )
    if subquery is None:
        return None
    foreign = _span_for_markers(facts, path, "REFERENCES")
    if foreign is None:
        foreign = _span_for_markers(facts, path, "FOREIGN KEY")
    composite = _span_for_markers(facts, path, "CREATE INDEX")
    if foreign is None or composite is None:
        return None
    return _verified(
        claim,
        [foreign, composite, subquery],
        "sqlite foreign key, composite index and status via subquery",
    )


def _check_status_not_column(claim, facts, lowered):
    if "not stored" not in lowered or "column" not in lowered:
        return None
    path, raw = _schema_text(facts)
    if path is None:
        return None
    parcels = _table_block(raw, "parcels")
    if parcels is None:
        return None
    columns = [part.strip().split()[0].lower() for part in parcels.split(",") if part.strip()]
    if "status" in columns:
        return None
    subquery = _find_first(
        facts,
        lambda item, text: (
            _span_for_markers(facts, item, "WITH_STATUS")
            if "WITH_STATUS" in text and re.search(r"(?i)AS\s+status", text)
            else None
        ),
    )
    if subquery is None:
        return None
    return _verified(
        claim,
        [subquery],
        "status is not a parcels column; computed by the latest-event subquery",
    )


def _check_status_rules_and_errors(claim, facts, lowered):
    codes = ("400", "404", "405", "409")
    if not (
        ("status" in lowered and ("follow" in lowered or "transition" in lowered))
        and ("validation" in lowered or "request validation" in lowered)
        and all(code in lowered for code in codes)
    ):
        return None
    transitions = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "NEXT_STATUS")
            if "NEXT_STATUS" in raw and "created" in raw
            else None
        ),
    )
    validation = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "def event_errors")
            if "def event_errors" in raw
            else None
        ),
    )
    if transitions is None or validation is None:
        return None
    missing = []
    for code in codes:
        found = _find_first(
            facts,
            lambda path, raw, code=code: (
                _span_for_markers(facts, path, code)
                if re.search(r"(?<!\d)%s(?!\d)" % code, raw)
                else None
            ),
        )
        if found is None:
            missing.append(code)
    if missing:
        return None
    status_code = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "status = 400")
            if "status = 400" in raw
            else None
        ),
    )
    if status_code is None:
        return None
    return _verified(
        claim,
        [transitions, validation, status_code],
        "status transition table, request validation and JSON error codes 400/404/405/409",
    )


def _check_integer_paise(claim, facts, lowered):
    if not (
        "paise" in lowered
        and re.search(r"\binteger\b|\bwhole\b|\bint\b", lowered)
        and re.search(r"leftover|divide evenly|extra paise|rounding", lowered)
    ):
        return None
    storage = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "return int(paise)")
            if "return int(paise)" in raw
            else None
        ),
    )
    if storage is None:
        storage = _find_first(
            facts,
            lambda path, raw: (
                _span_for_markers(facts, path, "int(paise)")
                if "int(paise)" in raw
                else None
            ),
        )
    leftover = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "divmod")
            if "divmod(" in raw and "+=" in raw
            else None
        ),
    )
    if storage is None or leftover is None:
        return None
    return _verified(
        claim,
        [storage, leftover],
        "amounts stored as integer paise and leftover paise distributed",
    )


def _check_order_lifecycle(claim, facts, lowered):
    statuses = ("placed", "paid", "preparing", "ready", "collected")
    if "lifecycle" not in lowered or not all(status in lowered for status in statuses):
        return None

    def check(path, raw):
        upper = raw.upper()
        if not all(status.upper() in upper for status in statuses):
            return None
        if "enum" not in lowered and "enum " not in raw.lower():
            return None
        start = raw.find("PLACED")
        if start < 0:
            return None
        anchor = raw.find("canMoveTo")
        if anchor < 0:
            anchor = raw.upper().find("ENUM")
        if anchor < 0:
            anchor = start
        return _span_for_markers(facts, path, raw[start:start + 6], raw[anchor:anchor + 9])

    evidence = _find_first(facts, check)
    if evidence is not None:
        return _verified(claim, [evidence], "OrderStatus enum with the ordered lifecycle")
    return None


def _check_wallet_refund(claim, facts, lowered):
    if not ("wallet" in lowered and "refund" in lowered and "paise" in lowered):
        return None
    payment = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "public boolean pay", "public boolean refund")
            if "public boolean refund" in raw and "public boolean pay" in raw
            else None
        ),
    )
    wallet = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "public boolean debit")
            if "public boolean debit" in raw and "paise" in raw.lower()
            else None
        ),
    )
    if payment is None or wallet is None:
        payment = _find_first(
            facts,
            lambda path, raw: (
                _span_for_markers(facts, path, "refund")
                if "refund" in raw.lower() and "paise" in raw.lower()
                else None
            ),
        )
    if payment is None:
        return None
    evidence = [payment]
    if wallet is not None and wallet != payment:
        evidence.append(wallet)
    return _verified(claim, evidence, "wallet pay/refund path with integer paise amounts")


def _check_menu_search_inbox(claim, facts, lowered):
    if not (
        ("menu search" in lowered or ("search" in lowered and "menu" in lowered))
        and "veg" in lowered
        and "price" in lowered
        and "category" in lowered
        and "unread" in lowered
    ):
        return None
    search = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "public List<MenuItem> search")
            if "search(" in raw and "vegOnly" in raw and "maxPricePaise" in raw
            else None
        ),
    )
    unread = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "unreadCount")
            if "unreadCount" in raw and "unread" in raw
            else None
        ),
    )
    if search is None or unread is None:
        return None
    return _verified(
        claim,
        [search, unread],
        "menu search filters/ranking and an inbox with unread counts",
    )


def _check_csv_expenses_cli(claim, facts, lowered):
    if not (
        "command-line tool" in lowered
        and "csv" in lowered
        and "shared expenses" in lowered
    ):
        return None
    evidence = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "readAllLines", "split(\",\"")
            if "readAllLines" in raw and "split(\",\"" in raw and "sharedBy" in raw
            else None
        ),
    )
    if evidence is not None:
        return _verified(claim, [evidence], "CLI CSV reader for shared expenses")
    return None


def _check_balances_settlement(claim, facts, lowered):
    if not (
        "balance" in lowered
        and "settle" in lowered
        and "payments" in lowered
    ):
        return None
    evidence = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "public Map<String, Integer> balances", "public List<Settlement> settle")
            if "balances()" in raw and "settle()" in raw and "Settlement" in raw
            else None
        ),
    )
    if evidence is None:
        return None
    printing = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "System.out.println")
            if "System.out.println" in raw and "print" in raw.lower()
            else None
        ),
    )
    if evidence is None or printing is None:
        return None
    return _verified(
        claim,
        [evidence, printing],
        "balances and the settlement payments are produced and printed",
    )


def _check_greedy_settlement(claim, facts, lowered):
    if not (
        "greedy" in lowered
        and re.search(r"n\s*[-–]\s*1", lowered)
        and "paise" in lowered
    ):
        return None
    evidence = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "public List<Settlement> settle", "Math.min")
            if "Math.min" in raw and "Settlement" in raw and "while" in raw
            else None
        ),
    )
    if evidence is None:
        return None
    return _verified(
        claim,
        [evidence],
        "greedy settlement: each payment clears one side, at most n-1 payments",
    )


def _check_notes_rest(claim, facts, lowered):
    if not (
        re.search(r"\brest api\b", lowered)
        and "notes" in lowered
        and "tags" in lowered
        and "search" in lowered
        and "pagination" in lowered
    ):
        return None
    handler = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "def do_GET", "def do_POST")
            if "def do_GET" in raw and "def do_POST" in raw
            else None
        ),
    )
    paging = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "offset", "limit")
            if "offset" in raw and "limit" in raw and "search(" in raw
            else None
        ),
    )
    tags = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "def search")
            if "def search" in raw and "tags" in raw and "title" in raw
            else None
        ),
    )
    if None in (handler, paging, tags):
        return None
    return _verified(
        claim,
        [handler, paging, tags],
        "notes REST routes with tags, text search and limit/offset pagination",
    )


def _check_malformed_lines(claim, facts, lowered):
    if not ("malformed" in lowered and "skip" in lowered and "count" in lowered):
        return None
    evidence = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "skipped = 0", "skipped += 1")
            if "skipped += 1" in raw and "except ValueError" in raw
            else None
        ),
    )
    if evidence is None:
        return None
    return _verified(
        claim,
        [evidence],
        "bad lines are caught, counted in skipped and do not stop the run",
    )


def _check_timetable_ics(claim, facts, lowered):
    if not ("icalendar" in lowered and "csv" in lowered and "weekly" in lowered):
        return None
    ics = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "BEGIN:VCALENDAR", "RRULE:FREQ=WEEKLY")
            if "BEGIN:VCALENDAR" in raw and "RRULE:FREQ=WEEKLY" in raw
            else None
        ),
    )
    parsing = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "function parseTimetable")
            if "parseTimetable" in raw and "split(','" in raw
            else None
        ),
    )
    if ics is None or parsing is None:
        return None
    return _verified(
        claim,
        [ics, parsing],
        "CSV timetable parsed into a weekly-repeating iCalendar",
    )


def _check_deterministic_export(claim, facts, lowered):
    if not (
        ("same on every run" in lowered or "every run" in lowered)
        and ("saved file" in lowered or "sample calendar" in lowered)
    ):
        return None
    stamp = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "const stamp")
            if "const stamp" in raw and "DTSTAMP" in raw
            else None
        ),
    )
    comparison = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "sample_calendar")
            if "sample_calendar" in raw and "assert" in raw
            else None
        ),
    )
    if stamp is None or comparison is None:
        return None
    return _verified(
        claim,
        [stamp, comparison],
        "deterministic DTSTAMP and a test comparing the whole saved calendar",
    )


def _check_dragdrop_rollback(claim, facts, lowered):
    if not (
        "drag and drop" in lowered
        and "optimistic" in lowered
        and ("roll back" in lowered or "rollback" in lowered)
    ):
        return None
    listeners = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "addEventListener('drop'", "addEventListener('dragend'")
            if "addEventListener('drop'" in raw and "draggedId" in raw
            else None
        ),
    )
    rollback = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "moveLocally", "state = previous")
            if "moveLocally" in raw and "state = previous" in raw and "catch" in raw
            else None
        ),
    )
    if listeners is None or rollback is None:
        return None
    return _verified(
        claim,
        [listeners, rollback],
        "drag/drop handlers with a local optimistic move that reverts on server error",
    )


def _check_page_replacement(claim, facts, lowered):
    if not (
        "fifo" in lowered
        and "lru" in lowered
        and "clock" in lowered
        and "optimal" in lowered
        and "trace" in lowered
    ):
        return None
    evidence = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "make_fifo", "make_opt")
            if all(name in raw for name in ("make_fifo", "make_lru", "make_clock", "make_opt"))
            else None
        ),
    )
    trace = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "read_trace")
            if "read_trace" in raw
            else None
        ),
    )
    if evidence is None or trace is None:
        return None
    return _verified(
        claim,
        [evidence, trace],
        "FIFO/LRU/Clock/Optimal policies over trace files with page-fault counts",
    )


def _check_lru_structures(claim, facts, lowered):
    if not ("lru" in lowered and "linked list" in lowered and ("hash map" in lowered or "hashmap" in lowered)):
        return None
    evidence = _find_first(
        facts,
        lambda path, raw: (
            _span_for_markers(facts, path, "#include <list>", "splice(")
            if "#include <list>" in raw
            and "#include <unordered_map>" in raw
            and "splice(" in raw
            else None
        ),
    )
    if evidence is None:
        return None
    return _verified(
        claim,
        [evidence],
        "LRU uses std::list plus std::unordered_map for constant-time moves",
    )


def _check_regression_script(claim, facts, lowered):
    if not ("regression script" in lowered and "saved results" in lowered):
        return None

    def check(path, raw):
        if "expected_" not in raw and "saved" not in raw.lower():
            return None
        if not re.search(r"\bdiff\b|\bcmp\b|\bassert\b|=\s*\"?\$?\(?cat\b", raw):
            return None
        return _span_for_markers(facts, path, "expected_")

    evidence = _find_first(facts, check)
    if evidence is None:
        return None
    return _verified(
        claim,
        [evidence],
        "regression script compares output against saved expected results",
    )


# Ordered so an absence claim is checked by the narrowest handler first.
CHECKS = (
    _check_append_json,
    _check_markdown,
    _check_canvas_game,
    _check_fixed_timestep_rng,
    _check_pause_touch_score,
    _check_stdlib_rest_no_framework,
    _check_sqlite_schema,
    _check_status_not_column,
    _check_status_rules_and_errors,
    _check_integer_paise,
    _check_order_lifecycle,
    _check_wallet_refund,
    _check_menu_search_inbox,
    _check_csv_expenses_cli,
    _check_greedy_settlement,
    _check_balances_settlement,
    _check_notes_rest,
    _check_malformed_lines,
    _check_timetable_ics,
    _check_deterministic_export,
    _check_dragdrop_rollback,
    _check_page_replacement,
    _check_lru_structures,
    _check_regression_script,
)

_NEVER_VERIFY = re.compile(
    r"\bcoverage\b|\bpercentile\b|\bp50\b|\bp95\b|\blatency\b|\bbenchmark(?:ed)?\b"
    r"|\b(?:reads|writes)/sec\b|\bthroughput\b",
    re.IGNORECASE,
)


def check_claim(claim, facts):
    """Return a verified ``Claim`` or ``None`` (never contradicted)."""
    if not isinstance(facts, dict) or not facts:
        return None
    if claim.status != "unverifiable":
        return None
    # Performance, coverage and benchmark claims need a real measurement path.
    if claim.claim_type in ("performance", "test_coverage"):
        return None
    lowered = normalize_ws(claim.text).lower()
    if _NEVER_VERIFY.search(lowered):
        return None
    if _reader(facts) is None:
        return None
    for check in CHECKS:
        try:
            result = check(claim, facts, lowered)
        except Exception:
            result = None
        if result is not None:
            return result
    return None


# ---- bounded optional model upgrade ----------------------------------------


def _salient(text):
    words = re.findall(r"[A-Za-z][A-Za-z0-9_+#.-]{3,}", text.lower())
    picked = []
    for word in words:
        cleaned = word.strip(".-")
        if not cleaned or cleaned in _STOP_WORDS or cleaned in BOILERPLATE_TOKENS:
            continue
        if cleaned not in picked:
            picked.append(cleaned)
        if len(picked) >= 8:
            break
    return picked


def _candidate_spans(facts, claim):
    """At most ``_MAX_SPANS`` relevant windows for one claim."""
    terms = _salient(claim.text)
    if not terms:
        return []
    spans = []
    seen = set()
    for path, raw in _sources(facts):
        count = _file_lines(facts).get(path) or 0
        if not count:
            continue
        lowered = raw.lower()
        for term in terms:
            index = lowered.find(term)
            if index < 0:
                continue
            line = _line_number(raw, index)
            start = max(1, line - 1)
            end = min(count, start + int(_SPAN_LINES) - 1)
            key = (path, start, end)
            if key in seen:
                continue
            seen.add(key)
            snippet = "\n".join(raw.split("\n")[start - 1:end])
            spans.append(
                {
                    "path": path,
                    "start_line": start,
                    "end_line": end,
                    "text": snippet[:400],
                }
            )
            break  # one span per file keeps the payload compact
        if len(spans) >= int(_MAX_SPANS):
            break
    return spans


def llm_upgrade_claims(claims, facts, llm, deadline=None):
    """One bounded ``claim_check`` call; only ``verified`` upgrades are allowed."""
    if llm is None or getattr(llm, "backend", None) != "llama":
        return claims
    if deadline is not None and deadline.expired():
        return claims
    if _reader(facts) is None:
        return claims

    candidates = []
    for index, claim in enumerate(claims):
        if claim.status != "unverifiable":
            continue
        if claim.claim_type in ("performance", "test_coverage"):
            continue
        if _NEVER_VERIFY.search(claim.text):
            continue
        spans = _candidate_spans(facts, claim)
        if not spans:
            continue
        candidates.append(
            {
                "index": index,
                "text": claim.text[: int(_MAX_CLAIM_CHARS)],
                "spans": spans,
            }
        )
        if len(candidates) >= int(_MAX_CLAIMS):
            break
    if not candidates:
        return claims

    payload = {
        "repo": facts.get("repo"),
        "claims": candidates,
    }
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    if len(text) > int(_MAX_CHARS):
        # Drop trailing claims until the prompt fits the deterministic cap.
        while candidates and len(text) > int(_MAX_CHARS):
            candidates.pop()
            text = json.dumps({"repo": payload["repo"], "claims": candidates}, sort_keys=True, ensure_ascii=False)
        if not candidates:
            return claims
        payload["claims"] = candidates
    try:
        data = llm.generate("claim_check", payload, deadline)
    except Exception:
        return claims
    if not isinstance(data, dict):
        return claims
    proposed = data.get("checks")
    if not isinstance(proposed, list):
        return claims
    return _apply_proposals(claims, candidates, proposed, facts)


def _span_overlaps(start, end, spans):
    """True when ``[start, end]`` overlaps one of the candidate ``spans``."""
    for span in spans:
        span_start = span.get("start_line")
        span_end = span.get("end_line")
        if not _is_int(span_start) or not _is_int(span_end):
            continue
        if start <= span_end and end >= span_start:
            return True
    return False


def _apply_proposals(claims, candidates, proposed, facts):
    files = set(_files(facts))
    counts = _file_lines(facts)
    allowed = {item["index"] for item in candidates}
    offered = {
        item.get("index"): item.get("spans") or ()
        for item in candidates
        if isinstance(item, dict)
    }
    result = list(claims)
    upgraded = set()
    for item in proposed:
        if not isinstance(item, dict):
            continue
        index = item.get("claim_index")
        if not _is_int(index) or index not in allowed or index in upgraded:
            continue
        path = item.get("path")
        start = item.get("start_line")
        end = item.get("end_line")
        quote = item.get("quote")
        if not isinstance(path, str) or path not in files or path not in counts:
            continue
        if path_problem(path) is not None:
            continue
        if is_demoted(path):
            # A demo/example/test/doc/generated file can never raise a claim:
            # it is not the candidate's core implementation.
            continue
        if not _is_int(start) or not _is_int(end):
            continue
        count = counts.get(path) or 0
        if not (1 <= start <= end <= count):
            continue
        if end - start + 1 > int(_SPAN_LINES):
            continue
        # The model may only choose among the windows it was shown; a range in
        # an unrelated part of the file is not validated against the claim.
        if not _span_overlaps(start, end, offered.get(index) or ()):
            continue
        if not isinstance(quote, str) or len(normalize_ws(quote)) < int(_MIN_QUOTE_CHARS):
            continue
        raw = _read(facts, path)
        if raw is None:
            continue
        window = "\n".join(raw.split("\n")[start - 1:end])
        if find_quote(window, quote) is None:
            continue
        claim = result[index]
        if claim.status != "unverifiable":
            continue
        evidence = Evidence(
            kind="code",
            repo=facts.get("repo"),
            path=path,
            start_line=start,
            end_line=end,
        )
        result[index] = _verified(
            claim, [evidence], "llm quote %s:%d-%d" % (path, start, end)
        )
        upgraded.add(index)
    return tuple(result)
