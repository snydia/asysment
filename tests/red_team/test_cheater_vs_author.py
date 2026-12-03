"""AI-cheater versus genuine author separation (item 6).

One candidate answers at README/generic level ("good project, best practices");
the other answers at implementation and commit-history level about the same
repository.  The deep answer must grade strictly higher and the generic answer
must never earn an Author verdict that the deep one did not earn.
"""

import os
import sys

import pytest

sys_path = os.path.dirname(os.path.abspath(__file__))
if sys_path not in sys.path:
    sys.path.insert(0, sys_path)

from rt_fixtures import build_language_pair, run_pair, work  # noqa: E402,F401

import rt_content as content  # noqa: E402
import rt_support as support  # noqa: E402

GENERIC_ANSWERS = (
    "It is a good project and I used modern technologies and best practices for it.",
    "The code is clean and the architecture follows well known design patterns.",
    "I would improve the performance and add more features if I had more time.",
    "Testing is important and I always write good tests for my projects.",
)


def deep_answers(answers):
    result = list(answers)
    result[2] = (
        "I wrote add_tags so it appends one JSON line per entry and the file stays "
        "append-only, so a partial write cannot damage older entries. If load grew a "
        "lot I would add an index and page the scan instead of reading every entry."
    )
    result[3] = (
        "I wrote the parser and the store module myself, and I changed the parser "
        "error handling in one commit after a review. The tests cover the schema "
        "check, the empty-input error and the parser."
    )
    return result


def _levels(report):
    return tuple(support.level_of(report, area) for area in support.SKILL_AREAS)


def test_generic_never_beats_deep(work):
    pair = build_language_pair(work, "python")
    folder = pair[0][0]
    neutral = list(pair[0][1])
    generic_out, deep_out = run_pair(
        work,
        (pair[0], pair[0]),
        mode="ai_only",
        answers_override=(GENERIC_ANSWERS, deep_answers(neutral)),
    )
    generic_report = support.report_of(generic_out)
    deep_report = support.report_of(deep_out)
    assert support.verdict_rank(generic_report["verdict"]) <= support.verdict_rank(
        deep_report["verdict"]
    )
    generic_levels = _levels(generic_report)
    deep_levels = _levels(deep_report)
    for generic_level, deep_level in zip(generic_levels, deep_levels):
        generic_value = generic_level if generic_level is not None else 0
        deep_value = deep_level if deep_level is not None else 0
        assert deep_value >= generic_value, (
            "the generic answer graded higher: generic %r vs deep %r"
            % (generic_levels, deep_levels)
        )
    # The generic answers must not earn an Author verdict.
    assert generic_report["verdict"] != "Author", generic_report["verdict"]


def test_deep_answer_separates_from_generic(work):
    """The deep, implementation-level answer grades strictly higher overall."""
    pair = build_language_pair(work, "python")
    folder = pair[0][0]
    neutral = list(pair[0][1])
    generic_out, deep_out = run_pair(
        work,
        (pair[0], pair[0]),
        mode="ai_only",
        answers_override=(GENERIC_ANSWERS, deep_answers(neutral)),
    )
    generic_report = support.report_of(generic_out)
    deep_report = support.report_of(deep_out)
    generic_levels = tuple(
        level if level is not None else 0 for level in _levels(generic_report)
    )
    deep_levels = tuple(
        level if level is not None else 0 for level in _levels(deep_report)
    )
    assert sum(deep_levels) > sum(generic_levels), (
        "no separation: generic %r vs deep %r" % (generic_levels, deep_levels)
    )
