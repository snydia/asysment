"""Evidence pairing helpers for the calibrated report.

Every decided value in the report needs a repository evidence object
(``code``, ``commit`` or ``build``) and, once an answer exists, an ``answer``
object whose quote is copied verbatim from that turn (DESIGN sections 1.2 and
6.5).  These helpers only ever return evidence that resolves, and they return
``None`` when no such evidence exists so the caller can stay ``Inconclusive``
instead of guessing.
"""

import re

from ..heuristics import constant_value

_COMMIT = re.compile(r"[0-9a-f]{7,40}")
_REPOSITORY_ANCHORS = ("code", "commit")


def as_int(value, default=None):
    """Coerce an integer-like value without accepting booleans."""
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def graded_grade(turn):
    """Return the grade dict of a graded turn, or ``None``.

    A graded turn has a non-empty answer and a grade dict; an empty answer is
    never evidence about a level or authorship (DESIGN section 5.3).
    """
    grade = getattr(turn, "grade", None)
    if not isinstance(grade, dict):
        return None
    answer = getattr(turn, "answer", "")
    if not isinstance(answer, str) or not answer.strip():
        return None
    return grade


def turn_project(turn):
    """The project a turn belongs to, from the record or its grade."""
    project = getattr(turn, "project", "")
    if isinstance(project, str) and project:
        return project
    grade = getattr(turn, "grade", None)
    if isinstance(grade, dict) and isinstance(grade.get("project"), str):
        return grade.get("project")
    return ""


def effective_level(turn):
    """The level a graded turn shows, capped at ``target_level + 1`` and 4."""
    grade = graded_grade(turn)
    if grade is None:
        return None
    level = as_int(grade.get("level_shown"))
    if level is None or level < 1:
        return None
    target = as_int(
        grade.get("target_level"),
        as_int(getattr(turn, "target_level", 2), 2),
    )
    if target is None:
        target = 2
    return min(4, level, min(4, target + 1))


def anchor_evidence(store, anchor):
    """Return the turn's code/commit anchor if it resolves, else ``None``."""
    if not isinstance(anchor, dict):
        return None
    kind = anchor.get("type")
    if kind not in _REPOSITORY_ANCHORS:
        return None
    if store is not None:
        try:
            store.resolve(anchor)
        except Exception:
            return None
        return dict(anchor)
    # Shape-only fallback for direct callers that pass no store.
    if not isinstance(anchor.get("repo"), str) or not anchor.get("repo").strip():
        return None
    if kind == "code":
        if not isinstance(anchor.get("path"), str) or not anchor.get("path").strip():
            return None
        start = anchor.get("start_line")
        end = anchor.get("end_line")
        if not isinstance(start, int) or isinstance(start, bool):
            return None
        if not isinstance(end, int) or isinstance(end, bool):
            return None
        if start < 1 or end < start:
            return None
        return dict(anchor)
    commit = anchor.get("commit")
    if not isinstance(commit, str) or _COMMIT.fullmatch(commit) is None:
        return None
    return dict(anchor)


def answer_evidence(store, turn):
    """Return a verbatim answer evidence object for one turn, or ``None``."""
    answer = getattr(turn, "answer", "")
    if not isinstance(answer, str) or not answer.strip():
        return None
    number = as_int(getattr(turn, "turn", None))
    if number is None or number < 1:
        return None
    grade = getattr(turn, "grade", None) or {}
    candidates = []
    quotes = grade.get("quotes") if isinstance(grade, dict) else None
    for quote in quotes or ():
        if isinstance(quote, str) and quote.strip() and quote not in candidates:
            candidates.append(quote)
    recorded = getattr(turn, "quote", "")
    if isinstance(recorded, str) and recorded.strip() and recorded not in candidates:
        candidates.append(recorded)
    words = answer.split()
    if words:
        limit = as_int(constant_value("grader_quote_max_words", 40), 40) or 40
        derived = " ".join(words[: max(1, limit)])
        if derived and derived not in candidates:
            candidates.append(derived)
    for quote in candidates:
        if store is not None:
            try:
                return store.answer(number, quote).to_json()
            except Exception:
                continue
        return {"type": "answer", "turn": number, "quote": quote}
    return None


def turn_evidence(store, turn):
    """``(evidence, anchor, answer)`` for one turn; only resolvable objects."""
    anchor = anchor_evidence(store, getattr(turn, "anchor", None))
    answer = answer_evidence(store, turn)
    evidence = []
    if anchor is not None:
        evidence.append(anchor)
    if answer is not None:
        evidence.append(answer)
    return evidence, anchor, answer


def posterior_value(belief, project_name):
    """Return the authorship posterior for a project, or ``None``."""
    if belief is None or not project_name:
        return None
    try:
        return float(belief.posterior(project_name))
    except Exception:
        return None


def forensic_negative(belief, project_name):
    """True only when the forensic channel says the project is negative."""
    if belief is None:
        return False
    values = getattr(belief, "forensic_negative", None)
    if not isinstance(values, dict):
        return False
    return values.get(project_name) is True
