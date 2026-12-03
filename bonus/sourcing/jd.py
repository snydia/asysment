"""Deterministic job-description gate and requirement extraction.

Two jobs:

1. Refuse a vague job description with a readable reason instead of raising.
2. Split concrete requirements into must-have and good-to-have, with the exact
   JD substring that supports each one.
"""

from __future__ import annotations

import re

from .lexicon import SPECIAL_ALIASES, detect_terms
from .models import JDAnalysis, MUST, NICE, STATUS_OK, STATUS_REFUSED, Requirement

MIN_WORDS = 25

ROLE_NOUNS = re.compile(
    r"\b(engineer|developer|programmer|scientist|analyst|architect|designer|"
    r"administrator|manager|lead|intern|consultant|specialist|sre|devops|"
    r"researcher|technician|qa)\b",
    re.IGNORECASE,
)
SCOPE_PATTERNS = (
    re.compile(r"\byears? of (?:professional )?experience\b", re.IGNORECASE),
    re.compile(r"\bexperience (?:with|in|building|designing|shipping)\b", re.IGNORECASE),
    re.compile(r"\byou(?:'|’)ll (?:build|design|own|lead|ship)\b", re.IGNORECASE),
    re.compile(r"\byou will\b", re.IGNORECASE),
    re.compile(r"\bresponsibilit(?:y|ies)\b", re.IGNORECASE),
    re.compile(r"\bresponsible for\b", re.IGNORECASE),
    re.compile(r"\bown (?:the|our|a)\b", re.IGNORECASE),
    re.compile(r"\b(?:design|build|maintain|ship|deliver) (?:and|our|the|a|scalable|production)\b", re.IGNORECASE),
    re.compile(r"\bfull[\s-]time\b", re.IGNORECASE),
)
GENERIC_ADJECTIVES = re.compile(
    r"\b(rockstar|ninja|guru|passionate|dynamic|self[\s-]starter|team player|"
    r"go[\s-]getter|hungry|humble|smart|driven|enthusiastic|motivated|"
    r"hard[\s-]working|creative|excellent|amazing|awesome|great)\b",
    re.IGNORECASE,
)

MUST_SECTION_RE = re.compile(
    r"\b(required|requirements|must[\s-]+have|essential|mandatory|"
    r"minimum qualifications|basic qualifications|qualifications|"
    r"what you(?:'|’)ll need|what we(?:'|’)re looking for)\b",
    re.IGNORECASE,
)
NICE_SECTION_RE = re.compile(
    r"\b(nice[\s-]+to[\s-]+have|good[\s-]+to[\s-]+have|preferred|"
    r"bonus|desirable|optional|ideally)\b",
    re.IGNORECASE,
)
NICE_MARKER_RE = re.compile(
    r"\b(nice[\s-]+to[\s-]+have|good[\s-]+to[\s-]+have|preferred|"
    r"a plus|is a plus|bonus|desirable|optional|ideally)\b",
    re.IGNORECASE,
)
MUST_MARKER_RE = re.compile(
    r"\b(must|required|require[sd]?|essential|mandatory|minimum|"
    r"need(?:ed|s)?|proficien(?:t|cy)|strong (?:knowledge|experience))\b",
    re.IGNORECASE,
)

HEADING_RE = re.compile(r"^#{1,6}\s+(.*?)\s*#*\s*$")
BULLET_RE = re.compile(r"^(?P<prefix>\s*(?:[-*+]|\d+[.)])\s+)(?P<body>.*)$")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+")
WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9+#._-]*")


def _section_kind(heading: str) -> str:
    if NICE_SECTION_RE.search(heading):
        return NICE
    if MUST_SECTION_RE.search(heading):
        return MUST
    return ""


def _looks_like_heading(stripped: str) -> bool:
    if not stripped:
        return False
    if HEADING_RE.match(stripped):
        return True
    if len(stripped) <= 70 and (stripped.endswith(":") or stripped.isupper()):
        return bool(_section_kind(stripped))
    return False


def _heading_text(stripped: str) -> str:
    match = HEADING_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped.rstrip(":").strip()


def _word_count(text: str) -> int:
    return len(WORD_RE.findall(text))


def _scope_quote(text: str) -> str:
    match = ROLE_NOUNS.search(text)
    if match:
        return match.group(0)
    for pattern in SCOPE_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(0)
    return ""


def _refusal(reason: str, signal: str, signals: list[str]) -> JDAnalysis:
    ordered = [signal, *[s for s in signals if s != signal]]
    return JDAnalysis(
        status=STATUS_REFUSED,
        source="jd",
        reason=reason,
        signals=tuple(ordered),
    )


def gate(text: str, *, min_words: int = MIN_WORDS) -> JDAnalysis:
    """Run only the vagueness gate and return a decision."""
    words = _word_count(text)
    if words < min_words:
        return _refusal(
            f"Refused: job description is too short ({words} words, "
            f"minimum {min_words}); there is not enough text to extract requirements.",
            "too_short",
            [],
        )

    all_terms = detect_terms(text)
    concrete = [term for term in all_terms if term not in SPECIAL_ALIASES]
    signals: list[str] = []
    if not concrete:
        if GENERIC_ADJECTIVES.search(text):
            return _refusal(
                "Refused: the text lists only generic adjectives or personality "
                "words (for example rockstar, passionate, team player) and no "
                "concrete skill or technology.",
                "generic_adjectives_only",
                signals,
            )
        return _refusal(
            "Refused: no concrete skill or technology was found; the request "
            "cannot be matched against public repositories.",
            "no_concrete_skills",
            signals,
        )

    scope = _scope_quote(text)
    if not scope:
        return _refusal(
            "Refused: no role or scope was found (no role title, responsibility "
            "or experience statement), so the search has no target.",
            "no_role_scope",
            signals,
        )

    return JDAnalysis(
        status=STATUS_OK,
        source="jd",
        role_scope=scope,
        signals=tuple(signals),
        requirements=(),
    )


def _classify(item: str, section_kind: str) -> tuple[str, str]:
    if NICE_MARKER_RE.search(item):
        return NICE, "nice-marker"
    if MUST_MARKER_RE.search(item) and section_kind != NICE:
        return MUST, "must-marker"
    if section_kind:
        return section_kind, "section"
    return MUST, "default"


def _add(
    requirements: list[Requirement],
    seen: set[str],
    text: str,
    start: int,
    end: int,
    section_kind: str,
    section_label: str,
    full_text: str,
) -> None:
    quote = full_text[start:end].strip()
    if not quote:
        return
    if _word_count(quote) < 2:
        return
    key = quote.lower()
    if key in seen:
        return
    seen.add(key)
    kind, modality = _classify(quote, section_kind)
    terms = tuple(detect_terms(quote))
    requirements.append(
        Requirement(
            id=f"r{len(requirements) + 1:02d}",
            text=quote,
            kind=kind,
            terms=terms,
            verifiable=bool(terms),
            section=section_label,
            modality=modality,
            evidence_quote=quote,
        )
    )


def extract_requirements(text: str) -> tuple[Requirement, ...]:
    """Extract requirements with verbatim evidence quotes, in document order."""
    requirements: list[Requirement] = []
    seen: set[str] = set()
    section_kind = ""
    section_label = ""
    offset = 0

    for raw_line in text.splitlines(keepends=True):
        line = raw_line.rstrip("\r\n")
        stripped = line.strip()
        if not stripped:
            offset += len(raw_line)
            continue

        if _looks_like_heading(stripped):
            section_label = _heading_text(stripped)
            detected = _section_kind(section_label)
            if detected:
                section_kind = detected
            offset += len(raw_line)
            continue

        bullet = BULLET_RE.match(line)
        if bullet:
            body_start = offset + bullet.start("body")
            body_end = body_start + len(bullet.group("body").rstrip())
            _add(
                requirements,
                seen,
                bullet.group("body"),
                body_start,
                body_end,
                section_kind,
                section_label,
                text,
            )
            offset += len(raw_line)
            continue

        # Plain prose: split into sentences but keep exact source spans.
        cursor = 0
        for sentence in SENTENCE_SPLIT_RE.split(stripped):
            if not sentence:
                continue
            index = stripped.find(sentence, cursor)
            if index < 0:
                index = cursor
            start = offset + (len(line) - len(line.lstrip())) + index
            _add(
                requirements,
                seen,
                sentence,
                start,
                start + len(sentence),
                section_kind,
                section_label,
                text,
            )
            cursor = index + len(sentence)
        offset += len(raw_line)

    return tuple(requirements)


def analyze(text: str, *, min_words: int = MIN_WORDS) -> JDAnalysis:
    """Gate then extract.  A refusal is a normal result, never an exception."""
    decision = gate(text, min_words=min_words)
    if decision.refused:
        return decision
    return JDAnalysis(
        status=STATUS_OK,
        source="jd",
        role_scope=decision.role_scope,
        signals=decision.signals,
        requirements=extract_requirements(text),
    )


__all__ = [
    "MIN_WORDS",
    "analyze",
    "extract_requirements",
    "gate",
]
