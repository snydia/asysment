"""Skill levels for the three skill areas (DESIGN section 6.3).

A level exists only when a graded turn shows it, the turn anchor resolves as
``code`` or ``commit`` and the turn has a verbatim answer quote.  A level is
capped at ``target_level + 1`` and at 4.  Null means the area was not covered
or the candidate was asked but stayed below level 1.
"""

from ._evidence import effective_level, graded_grade, turn_evidence

SKILL_AREAS = ("ownership", "understanding", "design_reasoning")


def skill_levels(state):
    """Return ``{area: {"level": int|None, "evidence": [...]}}``."""
    turns = list(getattr(state, "turns", ()) or ())
    store = getattr(state, "store", None)
    result = {}
    for area in SKILL_AREAS:
        best_level = None
        best_evidence = []
        for turn in turns:
            if getattr(turn, "area", "") != area:
                continue
            if graded_grade(turn) is None:
                continue
            level = effective_level(turn)
            if level is None:
                continue
            evidence, anchor, answer = turn_evidence(store, turn)
            if anchor is None or answer is None:
                continue
            if best_level is None or level > best_level:
                best_level = level
                best_evidence = evidence
        result[area] = {"level": best_level, "evidence": best_evidence}
    return result


def area_status(state):
    """Return ``{area: "not covered"|"asked, below level 1"|None}``."""
    turns = list(getattr(state, "turns", ()) or ())
    status = {}
    for area in SKILL_AREAS:
        asked = any(getattr(turn, "area", "") == area for turn in turns)
        status[area] = None if asked else "not covered"
    return status
