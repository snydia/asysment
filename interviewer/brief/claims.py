"""Resume claims: extraction, deterministic typing and conservative verification.

The hard rule from the brief: ``contradicted`` only from a failed programmatic
check, ``verified`` only when a deterministic check passed, everything else is
``unverifiable``.  The LLM never invents a verdict in M2.
"""

import re
from dataclasses import dataclass

from ..evidence.model import Claim, Evidence
from ..util.text import normalize_ws

_BULLET_PREFIX = re.compile(r"^[-*\u2022][ \t]+")
_COUNT = re.compile(r"\b(\d+)\b")
_PERCENT_AFTER = re.compile(r"\s*(?:%|percent\b)", re.IGNORECASE)
_FINITE_VERB = re.compile(
    r"\b(?:is|are|was|were|has|have|had|built|builds|wrote|written|uses|used|adds|added|"
    r"implements|implemented|designed|created|makes|made|keeps|kept|handles|handled|"
    r"supports|stores|stored|prints|reads|runs|finds|found|fixes|fixed|tests|tested|"
    r"simplifies|simplified|converts|converted|provides|provided)\b",
    re.IGNORECASE,
)

TECHNOLOGIES = (
    ("python", "python"),
    ("javascript", "javascript"),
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
)


@dataclass(frozen=True)
class ClaimCheck(object):
    claim_type: str
    status: str
    check: str


def _mentions(name, lowered):
    pattern = r"(?<![a-z0-9])%s(?![a-z0-9])" % re.escape(name)
    return re.search(pattern, lowered) is not None


def _bullet_text(line):
    return _BULLET_PREFIX.sub("", line.strip())


def _split_atomic(text):
    """Split at ``; `` when both halves still contain a finite verb."""
    if "; " not in text:
        return [text]
    pieces = [piece.strip() for piece in text.split("; ")]
    pieces = [piece for piece in pieces if piece]
    if len(pieces) <= 1:
        return [text]
    if all(_FINITE_VERB.search(piece) for piece in pieces):
        return pieces
    return [text]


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


def extract_claims(project, facts):
    """Return the claims of one resume project in resume order."""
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
    return result


def _stated_count(text):
    lowered = text.lower()
    for match in _COUNT.finditer(text):
        # A number followed by "%" or "percent" is a coverage or performance
        # figure, never a test count.
        if _PERCENT_AFTER.match(text, match.end()):
            continue
        value = int(match.group(1))
        tail = lowered[match.end(): match.end() + 24]
        if "test" in tail or re.search(r"\btests?\b", lowered):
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


def verify_claim(claim, facts):
    """Apply the programmatic checks of DESIGN section 4.6."""
    claim_type = claim.claim_type
    if claim_type == "count":
        stated = _stated_count(claim.text)
        observed = facts.get("test_count") or 0
        run_count = facts.get("run_test_count")
        if run_count:
            observed = max(observed, run_count)
        if stated is None or observed <= 0:
            return claim
        if abs(stated - observed) <= 0.10 * stated:
            test_file = _first_test_file(facts)
            code = _code_evidence(facts, test_file, facts.get("first_test_line") or 1)
            evidence = tuple(item for item in (code, claim.evidence[0]) if item is not None)
            return Claim(
                project=claim.project,
                text=claim.text,
                status="verified",
                claim_type=claim.claim_type,
                resume_quote=claim.resume_quote,
                evidence=evidence,
                check="count %d observed %d" % (stated, observed),
            )
        if observed < 0.50 * stated:
            test_file = _first_test_file(facts)
            code = _code_evidence(facts, test_file, facts.get("first_test_line") or 1)
            evidence = tuple(item for item in (code, claim.evidence[0]) if item is not None)
            return Claim(
                project=claim.project,
                text=claim.text,
                status="contradicted",
                claim_type=claim.claim_type,
                resume_quote=claim.resume_quote,
                evidence=evidence,
                check="count %d observed %d" % (stated, observed),
            )
        return claim
    if claim_type == "technology":
        lowered = claim.text.lower()
        detected = facts.get("languages") or {}
        imports = " ".join(facts.get("imports") or []).lower()
        build_files = " ".join(facts.get("build_files") or []).lower()
        matched = []
        for name, kind in TECHNOLOGIES:
            if not _mentions(name, lowered):
                continue
            if kind in detected or kind in imports or kind in build_files:
                matched.append(kind)
        named = [kind for name, kind in TECHNOLOGIES if _mentions(name, lowered)]
        if named and matched and len(set(matched)) >= len(set(named)):
            file_path = facts.get("language_file") or {}
            picked = None
            for kind in sorted(set(matched)):
                picked = file_path.get(kind)
                if picked:
                    break
            code = _code_evidence(facts, picked, 1) if picked else None
            if code is not None:
                return Claim(
                    project=claim.project,
                    text=claim.text,
                    status="verified",
                    claim_type=claim.claim_type,
                    resume_quote=claim.resume_quote,
                    evidence=(code, claim.evidence[0]),
                    check="technology " + ",".join(sorted(set(matched))),
                )
        return claim
    if claim_type == "test_coverage":
        lowered = claim.text.lower()
        passes_tests = re.search(r"(?:all\s+)?tests?\s+pass|passing\s+tests?", lowered) is not None
        if passes_tests and facts.get("build_status") == "failure":
            build = facts.get("build_evidence")
            evidence = tuple(item for item in (build, claim.evidence[0]) if item is not None)
            return Claim(
                project=claim.project,
                text=claim.text,
                status="contradicted",
                claim_type=claim.claim_type,
                resume_quote=claim.resume_quote,
                evidence=evidence,
                check="failed build",
            )
        return claim
    return claim
