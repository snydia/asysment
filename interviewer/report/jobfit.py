"""Job-fit levels: one entry per job-description requirement (DESIGN 6.3).

Entries keep their JD order and their ``job_description`` quote even when the
level is null.  A level appears only when a graded turn linked to the
requirement has a ``code``/``commit`` anchor, a verbatim answer quote, and
genuine substantiation of that requirement's own technology.  The
substantiation rules live in :mod:`requirement_evidence` and are shared with
the question bank, so attachment and evidence cannot drift apart.
"""

from ._evidence import effective_level, graded_grade, turn_evidence
from .requirement_evidence import anchor_items, facts_by_repo, requirement_proven


def _requirement_ids(turn):
    grade = getattr(turn, "grade", None) or {}
    ids = []
    for value in getattr(turn, "requirement_ids", ()) or ():
        if value not in ids:
            ids.append(value)
    for value in grade.get("requirement_ids") or ():
        if value not in ids:
            ids.append(value)
    return ids


def _job_description_evidence(store, quote):
    if not isinstance(quote, str) or not quote.strip():
        return []
    if store is not None:
        try:
            return [store.job_description(quote).to_json()]
        except Exception:
            return []
    return [{"type": "job_description", "quote": quote}]


def job_fit(requirements, state, facts=None):
    """Return one job-fit entry per requirement, in JD order."""
    turns = list(getattr(state, "turns", ()) or ())
    store = getattr(state, "store", None)
    by_repo = facts if isinstance(facts, dict) else facts_by_repo(
        getattr(state, "projects", ()) or ()
    )
    rows = []
    for requirement in requirements or ():
        requirement_id = getattr(requirement, "id", "")
        text = getattr(requirement, "text", "")
        quote = getattr(requirement, "jd_quote", "")
        jd_evidence = _job_description_evidence(store, quote)
        best_level = None
        best_evidence = []
        for turn in turns:
            if requirement_id not in _requirement_ids(turn):
                continue
            if graded_grade(turn) is None:
                continue
            level = effective_level(turn)
            if level is None:
                continue
            evidence, anchor, answer = turn_evidence(store, turn)
            if anchor is None or answer is None:
                continue
            answer_quote = answer.get("quote") if isinstance(answer, dict) else ""
            proven, _explanation = requirement_proven(
                requirement,
                answer_quote,
                anchor_items(store, anchor, by_repo),
            )
            if not proven:
                continue
            if best_level is None or level > best_level:
                best_level = level
                best_evidence = evidence
        rows.append(
            {
                "requirement": text,
                "level": best_level,
                "evidence": (best_evidence + jd_evidence)
                if best_level is not None
                else jd_evidence,
            }
        )
    return rows
