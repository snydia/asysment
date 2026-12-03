"""Resume claims: extraction, deterministic typing and conservative verification.

The hard rule from the brief: ``contradicted`` only from a failed programmatic
check, ``verified`` only when a deterministic check passed, everything else is
``unverifiable``.  The LLM never invents a verdict in M2.
"""

import re
from dataclasses import dataclass

from ..evidence.model import Claim, Evidence
from ..heuristics import constant_value
from ..util.text import normalize_ws
from .claim_checks import check_claim as deep_check_claim
from .claim_checks import llm_upgrade_claims

_BULLET_PREFIX = re.compile(r"^[-*\u2022][ \t]+")
_COUNT = re.compile(r"(?<![0-9A-Za-z_+#])\d+(?:,\d{3})*")
_PERCENT_AFTER = re.compile(r"\s*(?:%|percent\b)", re.IGNORECASE)
_VERSION_AFTER = re.compile(r"\.\d")
_TESTS_AFTER = re.compile(r"[ \t]+(?:\w+[ \t]+){0,3}tests?\b", re.IGNORECASE)
_PASSED_AFTER = re.compile(r"[ \t]+passed\b", re.IGNORECASE)
_TESTS_BEFORE = re.compile(r"(?:\btests?|#\s*tests?)[ \t:#]*$", re.IGNORECASE)
_TESTS_PASS = re.compile(
    r"(?:all\s+)?tests?\s+pass(?:es|ed|ing)?\b"
    r"|\bpass(?:es|ed)?\s+in\s+ci\b"
    r"|\bpassing\s+tests?\b",
    re.IGNORECASE,
)
# A technology claim that also asserts something the deterministic detectors
# cannot check (a scope word, a duration, or an absence) must stay
# unverifiable: verifying the technology would over-claim the sentence.
_TECH_OVERCLAIM = re.compile(
    r"\bcomplete\b"
    r"|\b(?:over|for)\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|several|many)"
    r"\s+(?:days?|weeks?|months?|years?)\b"
    r"|\bno\s+(?:image|images|build step|libraries|frameworks?|external libraries|web framework|third-party\S*)\b"
    r"|\bfrom scratch\b",
    re.IGNORECASE,
)
_FINITE_VERB = re.compile(
    r"\b(?:is|are|was|were|has|have|had|built|builds|wrote|written|uses|used|adds|added|"
    r"implements|implemented|designed|created|makes|made|keeps|kept|handles|handled|"
    r"supports|stores|stored|prints|reads|runs|finds|found|fixes|fixed|tests|tested|"
    r"pass|passes|passed|simplifies|simplified|converts|converted|provides|provided)\b",
    re.IGNORECASE,
)

# Count tolerances live in the registry so a reply-affecting threshold has one
# declared source (DESIGN section 6.4).
_COUNT_TOLERANCE_PASS = constant_value("count_tolerance_pass", 0.10)
_COUNT_TOLERANCE_CONTRADICT = constant_value("count_tolerance_contradict", 0.50)

TECHNOLOGIES = (
    ("python", "python"),
    ("javascript", "javascript"),
    ("typescript", "typescript"),
    ("java", "java"),
    ("c++", "cpp"),
    ("c++17", "cpp"),
    ("sql", "sql"),
    ("docker", "docker"),
    ("redis", "redis"),
    ("postgresql", "postgres"),
    ("postgres", "postgres"),
    ("sqlite", "sqlite"),
    ("node.js", "javascript"),
    ("html", "html"),
    ("css", "css"),
    ("c", "c"),
)

_TECH_PATTERNS = {
    # A bare C must not match inside "C++" or "C#".
    "c": r"(?<![a-z0-9+#])c(?![a-z0-9+#])",
}

_TECH_SUFFIXES = {
    "python": (".py",),
    "javascript": (".js", ".jsx", ".mjs", ".cjs"),
    "typescript": (".ts", ".tsx"),
    "java": (".java",),
    "cpp": (".cpp", ".cc", ".cxx", ".hpp", ".hh", ".hxx"),
    "c": (".c",),
    "sql": (".sql",),
    "html": (".html", ".htm"),
    "css": (".css",),
    "sqlite": (".sqlite", ".sqlite3", ".db"),
    "postgres": (".sql",),
}

_TECH_IMPORTS = {
    "sql": ("sqlite", "sqlalchemy", "psycopg"),
    "sqlite": ("sqlite3", "sqlite"),
    "postgres": ("psycopg", "postgres", "postgresql"),
    "redis": ("redis",),
    "docker": ("docker",),
}


@dataclass(frozen=True)
class ClaimCheck(object):
    claim_type: str
    status: str
    check: str


def _mentions(name, lowered):
    pattern = _TECH_PATTERNS.get(name)
    if pattern is not None:
        return re.search(pattern, lowered) is not None
    pattern = r"(?<![a-z0-9])%s(?![a-z0-9])" % re.escape(name)
    return re.search(pattern, lowered) is not None


def _bullet_text(line):
    return _BULLET_PREFIX.sub("", line.strip())


def _split_on_semicolon(text):
    """Split at ``; `` only when every piece keeps a finite verb."""
    if "; " not in text:
        return [text]
    pieces = [piece.strip() for piece in text.split("; ") if piece.strip()]
    if len(pieces) <= 1:
        return [text]
    if all(_FINITE_VERB.search(piece) for piece in pieces):
        return pieces
    return [text]


def _split_on_and_verb(text):
    """Split at `` and <verb>`` when both halves keep a finite verb."""
    # "found and fixed" is one bug-fix idiom, classified as a single claim.
    masked = re.sub(
        r"(?i)(found) and (fixed)",
        lambda match: match.group(1) + " \x00nd " + match.group(2),
        text,
    )
    boundaries = [
        match.start()
        for match in re.finditer(r" and (?=([A-Za-z]+))", masked)
        if _FINITE_VERB.fullmatch(match.group(1))
    ]
    if not boundaries:
        return [text]
    pieces = []
    last = 0
    for boundary in boundaries:
        pieces.append(text[last:boundary].strip())
        last = boundary + len(" and ")
    pieces.append(text[last:].strip())
    pieces = [piece for piece in pieces if piece]
    if len(pieces) <= 1:
        return [text]
    if all(_FINITE_VERB.search(piece) for piece in pieces):
        return pieces
    return [text]


def _split_atomic(text):
    """Split a resume bullet into atomic claims.

    A ``; `` or an `` and <verb>`` boundary only splits when every piece still
    contains a finite verb, so noun phrases such as "wallet payment and refund
    logic" stay together.
    """
    pieces = []
    for piece in _split_on_semicolon(text):
        pieces.extend(_split_on_and_verb(piece))
    return pieces


def classify_claim(text):
    lowered = text.lower()
    # A coverage claim is never a test count.  A percentage (``95%``) or the
    # word ``percent`` is a coverage figure, and this milestone does not
    # measure coverage, so the claim can only be unverifiable.
    if "coverage" in lowered:
        return "test_coverage"
    if _COUNT.search(lowered) and re.search(r"\btests?\b", lowered):
        return "count"
    if "found and fixed" in lowered or re.search(r"\bbug\b", lowered):
        return "bugfix"
    if re.search(r"\b(?:reads/sec|writes/sec|latency|benchmark|percentile|p95|p50)\b", lowered):
        return "performance"
    if any(_mentions(name, lowered) for name, _value in TECHNOLOGIES):
        if not re.search(r"\b(?:built|implements?|designed|created|wrote)\b", lowered):
            return "technology"
        if re.search(r"\b(?:using|with|in)\b", lowered) and re.search(
            r"\b(?:standard library|no external|plain)\b", lowered
        ):
            return "technology"
    return "feature"


def extract_claims(project, facts=None, llm=None, deadline=None):
    """Return the claims of one resume project in resume order.

    ``facts`` is optional: calling with only the project (as ``doc/roadmap.md``
    documents) still extracts and types every claim, leaving them unverifiable
    because no programmatic check can run without repository facts.

    ``llm`` and ``deadline`` are optional too.  In ``llama`` mode the model gets
    one bounded batch per project to propose a resolving span for a claim the
    deterministic checks could not verify.  It can only raise a claim to
    ``verified``; template and mock backends never call it.
    """
    result = []
    for bullet in project.bullets:
        base = _bullet_text(bullet)
        for piece in _split_atomic(base):
            text = normalize_ws(piece)
            if not text:
                continue
            resume_quote = piece.strip()
            if resume_quote not in bullet:
                resume_quote = bullet.strip()
            claim_type = classify_claim(text)
            claim = Claim(
                project=project.name,
                text=text,
                status="unverifiable",
                claim_type=claim_type,
                resume_quote=resume_quote,
                evidence=(Evidence(kind="resume", quote=resume_quote),),
            )
            result.append(verify_claim(claim, facts))
    return list(llm_upgrade_claims(tuple(result), facts, llm, deadline))


def _stated_count(text):
    """Return the test count stated in ``text``, or ``None``.

    The number must be adjacent to a test word ("52 tests", "tests: 27",
    "# tests 27", "N passed").  A percentage, a four-digit year and a
    version-like number are never test counts.
    """
    for match in _COUNT.finditer(text):
        start, end = match.span()
        # A number followed by "%" or "percent" is a coverage or performance
        # figure, never a test count.
        if _PERCENT_AFTER.match(text, end):
            continue
        before = text[:start]
        after = text[end:]
        # Version-like: "3.12", "HTTP/1.1", "v2".
        if _VERSION_AFTER.match(text, end):
            continue
        if before.endswith(".") or before.endswith("/"):
            continue
        if before and before[-1] in ("v", "V") and (
            len(before) == 1 or not before[-2].isalnum()
        ):
            continue
        digits = match.group(0).replace(",", "")
        value = int(digits)
        # A year-like four-digit number is a date, not a test count.
        if len(digits) == 4 and 1900 <= value <= 2099:
            continue
        if (
            _TESTS_AFTER.match(after)
            or _PASSED_AFTER.match(after)
            or _TESTS_BEFORE.search(before)
        ):
            return value
    return None


def _code_evidence(facts, path, line, span=2):
    repo = facts.get("repo")
    if not repo or not path:
        return None
    lines = facts.get("file_lines") or {}
    count = lines.get(path)
    if not count:
        return None
    start = max(1, int(line))
    end = min(count, start + span)
    return Evidence(kind="code", repo=repo, path=path, start_line=start, end_line=end)


def _first_test_file(facts):
    files = facts.get("test_files") or []
    return files[0] if files else None


def _technology_anchor(kind, facts):
    """Return a cited file path that evidences ``kind``, or ``None``."""
    files = list((facts.get("file_lines") or {}).keys())
    suffixes = _TECH_SUFFIXES.get(kind, ())
    if kind == "docker":
        for path in files:
            base = path.lower().rsplit("/", 1)[-1]
            if base == "dockerfile" or base.endswith(".dockerfile"):
                return path
    for path in files:
        lowered = path.lower()
        if any(lowered.endswith(suffix) for suffix in suffixes):
            return path
    imports = " ".join(facts.get("imports") or []).lower()
    build_files = " ".join(facts.get("build_files") or []).lower()
    needles = _TECH_IMPORTS.get(kind, ())
    if needles and (any(needle in imports for needle in needles)
                    or any(needle in build_files for needle in needles)):
        return (facts.get("language_file") or {}).get(kind) or (files[0] if files else None)
    detected = facts.get("languages") or {}
    if kind in detected:
        picked = (facts.get("language_file") or {}).get(kind)
        if picked:
            return picked
        return files[0] if files else None
    return None


def _contradicted(claim, evidence, check):
    return Claim(
        project=claim.project,
        text=claim.text,
        status="contradicted",
        claim_type=claim.claim_type,
        resume_quote=claim.resume_quote,
        evidence=evidence,
        check=check,
    )


def _verify_core(claim, facts):
    """Apply the programmatic checks of DESIGN section 4.6."""
    if not isinstance(facts, dict) or not facts:
        return claim
    claim_type = claim.claim_type
    resume_evidence = claim.evidence[0] if claim.evidence else None
    # A failed build contradicts any claim that says the tests pass, whatever
    # its type.  The contradicted status needs the build evidence to resolve.
    if facts.get("build_status") == "failure" and _TESTS_PASS.search(claim.text):
        build = facts.get("build_evidence")
        evidence = tuple(item for item in (build, resume_evidence) if item is not None)
        return _contradicted(claim, evidence, "failed build")
    if claim_type == "count":
        stated = _stated_count(claim.text)
        observed = facts.get("test_count") or 0
        run_count = facts.get("run_test_count")
        if run_count:
            observed = max(observed, run_count)
        if stated is None or observed <= 0:
            return claim
        if abs(stated - observed) <= _COUNT_TOLERANCE_PASS * stated:
            test_file = _first_test_file(facts)
            code = _code_evidence(facts, test_file, facts.get("first_test_line") or 1)
            evidence = tuple(item for item in (code, resume_evidence) if item is not None)
            return Claim(
                project=claim.project,
                text=claim.text,
                status="verified",
                claim_type=claim.claim_type,
                resume_quote=claim.resume_quote,
                evidence=evidence,
                check="count %d observed %d" % (stated, observed),
            )
        if observed < _COUNT_TOLERANCE_CONTRADICT * stated:
            test_file = _first_test_file(facts)
            code = _code_evidence(facts, test_file, facts.get("first_test_line") or 1)
            evidence = tuple(item for item in (code, resume_evidence) if item is not None)
            return _contradicted(claim, evidence, "count %d observed %d" % (stated, observed))
        return claim
    if claim_type == "technology":
        lowered = claim.text.lower()
        # Never verify a sentence that asserts something the detectors cannot
        # see (a scope word, a duration, or an absence).
        if _TECH_OVERCLAIM.search(lowered):
            return claim
        named = sorted(set(kind for name, kind in TECHNOLOGIES if _mentions(name, lowered)))
        if not named:
            return claim
        anchors = {}
        for kind in named:
            anchor = _technology_anchor(kind, facts)
            if anchor is None:
                return claim
            anchors[kind] = anchor
        matched = []
        for kind in named:
            code = _code_evidence(facts, anchors[kind], 1)
            if code is None:
                return claim
            matched.append(code)
        evidence = tuple(matched) + tuple(
            item for item in (resume_evidence,) if item is not None
        )
        return Claim(
            project=claim.project,
            text=claim.text,
            status="verified",
            claim_type=claim.claim_type,
            resume_quote=claim.resume_quote,
            evidence=evidence,
            check="technology " + ",".join(named),
        )
    return claim


def verify_claim(claim, facts):
    """Apply the core checks, then the deep deterministic retrieval.

    The deep checker can only raise an unverifiable claim to ``verified`` and
    only from a resolving span.  When it cannot fully check a claim the claim
    is returned unchanged, so an unchecked absence is never contradicted.
    """
    updated = _verify_core(claim, facts)
    if updated.status != "unverifiable":
        return updated
    deep = deep_check_claim(updated, facts)
    return deep if deep is not None else updated
