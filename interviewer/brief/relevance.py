"""Relevance scoring and the stable sort key (DESIGN sections 4.8 and 3).

``RelevanceKey = (-must_coverage, -nice_coverage, -round(bm25, 6), resume_order)``.
BM25 is deterministic over the project documents and one requirement query at a
time: ``k1`` and ``b`` come from the heuristics registry, the same document set
is used for every query, and tokens are visited in sorted order.  Repo projects
and repo-less projects use the same key; a repo-less project sorts after a repo
project with equal coverage because its resume order is higher.
"""

import math
import re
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
_BM25_K1 = constant_value("bm25_k1", 1.2)
_BM25_B = constant_value("bm25_b", 0.75)

_TOKEN = re.compile(r"[a-z0-9][a-z0-9_+#.]*")


@dataclass(frozen=True)
class RelevanceScore(object):
    must_coverage: int
    nice_coverage: int
    keyword_score: int
    bm25: float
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


def _tokens(text):
    """Return deterministic tokens of at least ``_TOKEN_MIN_CHARS`` characters."""
    result = []
    for token in _TOKEN.findall((text or "").lower()):
        token = token.strip(".")
        if len(token) >= _TOKEN_MIN_CHARS:
            result.append(token)
    return result


def _fact_text(facts):
    pieces = []
    for fact in facts or []:
        pieces.append(getattr(fact, "kind", ""))
        pieces.append(getattr(fact, "detail", ""))
        pieces.append(getattr(fact, "path", ""))
    return " ".join(piece for piece in pieces if piece)


def _document_tokens(document):
    """Document tokens = project name + section text + detector facts + languages."""
    pieces = [
        document.get("name") or "",
        document.get("section_text") or "",
        _fact_text(document.get("facts") or ()),
        " ".join(document.get("languages") or ()),
    ]
    return _tokens(" ".join(pieces))


def _query_tokens(requirement):
    # ``sorted(set(...))`` removes hash-order dependence; BM25 only needs each
    # query term once because the query term frequency cancels out of the sum.
    return sorted(set(_tokens(requirement.text)))


def _coverage(document, requirements):
    facts = list(document.get("facts") or ())
    detector_types = requirement_hits(facts)
    history = document.get("history")
    if history is not None and getattr(history, "commit_count", 0) > 0:
        detector_types.add("version_control")
    has_repo = bool(document.get("has_repo"))
    must = 0
    nice = 0
    for requirement in requirements:
        covered = False
        if has_repo:
            covered = requirement.type in detector_types
        if not covered:
            covered = _resume_hits(document.get("section_text") or "", requirement)
        if covered:
            if requirement.priority == "must":
                must += 1
            elif requirement.priority == "nice":
                nice += 1
    return must, nice


def _bm25_scores(documents, requirements):
    """Return one summed BM25 score per document, in document order."""
    token_lists = [_document_tokens(document) for document in documents]
    lengths = [len(tokens) for tokens in token_lists]
    total_documents = len(token_lists)
    if total_documents == 0:
        return []
    average_length = float(sum(lengths)) / total_documents if total_documents else 0.0
    if average_length <= 0.0:
        average_length = 1.0
    totals = [0.0] * total_documents
    for requirement in requirements:
        query = _query_tokens(requirement)
        if not query:
            continue
        document_frequency = {}
        for term in query:
            document_frequency[term] = sum(
                1 for tokens in token_lists if term in tokens
            )
        for term in query:
            df = document_frequency[term]
            idf = math.log(1.0 + (total_documents - df + 0.5) / (df + 0.5))
            if idf == 0.0:
                continue
            for index, tokens in enumerate(token_lists):
                term_frequency = tokens.count(term)
                if term_frequency == 0:
                    continue
                length = lengths[index] if lengths[index] > 0 else 1
                denominator = term_frequency + _BM25_K1 * (
                    1.0 - _BM25_B + _BM25_B * length / average_length
                )
                totals[index] += idf * (
                    term_frequency * (_BM25_K1 + 1.0)
                ) / denominator
    return totals


def score_documents(documents, requirements):
    """Score every project document against the requirements, in input order."""
    documents = list(documents)
    requirements = list(requirements)
    bm25 = _bm25_scores(documents, requirements)
    results = []
    for index, document in enumerate(documents):
        must, nice = _coverage(document, requirements)
        raw = bm25[index] if index < len(bm25) else 0.0
        keyword = int(round(raw * 1000.0))
        key = (-must, -nice, -round(raw, 6), int(document.get("resume_order", 0)))
        results.append(
            RelevanceScore(
                must_coverage=must,
                nice_coverage=nice,
                keyword_score=keyword,
                bm25=raw,
                key=key,
            )
        )
    return results


def score(name, section_text, requirements, facts, has_repo, resume_order, history=None):
    """Return the relevance score of one project.

    The session scores every project together with :func:`score_documents`; this
    single-document wrapper keeps the historical signature usable for callers
    that only have one project.
    """
    document = {
        "name": name,
        "section_text": section_text,
        "facts": facts,
        "has_repo": has_repo,
        "resume_order": resume_order,
        "history": history,
    }
    return score_documents([document], requirements)[0]
