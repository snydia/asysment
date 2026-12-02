"""Shared builders for the Milestone 3 engine tests."""

import types

from interviewer.engine.state import QuestionCandidate, TurnRecord


def project(name="Alpha", claims=(), identity=None, history=None):
    return types.SimpleNamespace(
        name=name, claims=tuple(claims), identity=identity, history=history
    )


def requirement(requirement_id, text="Requirement", kind="design"):
    return types.SimpleNamespace(id=requirement_id, text=text, type=kind)


def candidate(
    identifier,
    template_id="understanding_symbol",
    project_name="Alpha",
    area="understanding",
    target=2,
    question=None,
    relevance_rank=0,
    anchor=None,
    answer_key=(),
    requirement_ids=(),
):
    return QuestionCandidate(
        id=identifier,
        project=project_name,
        area=area,
        target_level=target,
        template_id=template_id,
        question=question or ("Question %s?" % identifier),
        reason="",
        anchor=anchor,
        answer_key=tuple(answer_key),
        requirement_ids=tuple(requirement_ids),
        relevance_rank=relevance_rank,
    )


def turn(
    answer="",
    answer_key=(),
    project_name="Alpha",
    area="understanding",
    target=2,
    anchor=None,
    requirement_ids=(),
):
    if anchor is None:
        anchor = {
            "type": "code",
            "repo": "alpha",
            "path": "core.py",
            "start_line": 1,
            "end_line": 2,
        }
    return TurnRecord(
        turn=1,
        question="",
        area=area,
        project=project_name,
        target_level=target,
        answer=answer,
        answer_key=tuple(answer_key),
        anchor=anchor,
        requirement_ids=tuple(requirement_ids),
    )


def grade(
    project_name="Alpha",
    area="understanding",
    target=2,
    level=2,
    consistency="consistent",
    matched=1,
    disclosure="none",
    answer_words=20,
    requirement_ids=(),
    anchor=True,
):
    return {
        "project": project_name,
        "area": area,
        "target_level": target,
        "level_shown": level,
        "consistency": consistency,
        "self_disclosure": disclosure,
        "matched_keys": matched,
        "answer_words": answer_words,
        "requirement_ids": tuple(requirement_ids),
        "anchor": {
            "type": "code",
            "repo": "alpha",
            "path": "core.py",
            "start_line": 1,
            "end_line": 2,
        }
        if anchor
        else None,
    }
