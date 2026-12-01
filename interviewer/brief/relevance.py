"""Relevance scoring and the stable sort key (DESIGN sections 4.8 and 3).

``RelevanceKey = (-must_coverage, -nice_coverage, -keyword_score, resume_order)``.
Repo projects and repo-less projects use the same key; a repo-less project
sorts after a repo project with equal coverage because its resume order and
keyword score are lower.  Iteration is over sorted requirement ids and closed
sets, never over a set in hash order.
"""

from dataclasses import dataclass
from typing import Tuple

from ..analysis.detectors import requirement_hits
from ..heuristics import constant_value
from ..util.text import normalize_ws

# Every reply-affecting threshold is read from the registry (DESIGN 6.4).
_KEYWORD_MIN_CHARS = constant_value("resume_keyword_min_chars", 3)
_KEYWORD_MIN_HITS = constant_value("resume_keyword_hits", 2)
_KEYWORD_MAX_WORDS = constant_value("resume_keyword_max_words", 12)
_TOKEN_MIN_CHARS = constant_value("relevance_token_min_chars", 4)


@dataclass(frozen=True)
class RelevanceScore(object):
    must_coverage: int
    nice_coverage: int
    keyword_score: int
    key: Tuple[int, int, int, int]


def _resume_hits(section_text, requirement):
    lowered = normalize_ws(section_text).lower()
    words = [
        word
        for word in normalize_ws(requirement.text).lower().split(" ")
        if len(word) > _KEYWORD_MIN_CHARS
    ]
    if not words:
        return False
    hits = sum(1 for word in words[:_KEYWORD_MAX_WORDS] if word in lowered)
    return hits >= _KEYWORD_MIN_HITS


def score(name, section_text, requirements, facts, has_repo, resume_order, history=None):
    """Return the relevance score of one project."""
    detector_types = requirement_hits(facts or [])
    if history is not None and getattr(history, "commit_count", 0) > 0:
        detector_types.add("version_control")
    must = 0
    nice = 0
    keyword = 0
    for requirement in requirements:
        covered = False
        if has_repo:
            covered = requirement.type in detector_types
        if not covered:
            covered = _resume_hits(section_text, requirement)
        if covered:
            if requirement.priority == "must":
                must += 1
            elif requirement.priority == "nice":
                nice += 1
        lowered = normalize_ws(section_text).lower()
        tokens = [
            token
            for token in normalize_ws(requirement.text).lower().split(" ")
            if len(token) > _TOKEN_MIN_CHARS
        ]
        keyword += sum(1 for token in set(tokens) if token in lowered)
    key = (-must, -nice, -keyword, resume_order)
    return RelevanceScore(must_coverage=must, nice_coverage=nice, keyword_score=keyword, key=key)
