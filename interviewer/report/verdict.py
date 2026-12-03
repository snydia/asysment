"""Per-project verdict ladder and the overall verdict (DESIGN section 6.1).

The ladder is evaluated in order and ``Inconclusive`` wins every tie.  A
verdict is emitted only together with evidence that resolves: the deciding
turn's code/commit anchor plus a verbatim answer quote.  A negative verdict
always needs a forensic negative *and* a conversation contradiction.
"""

import re

from ..analysis.centrality import is_demoted
from ..heuristics import constant_value
from ._evidence import (
    as_int,
    effective_level,
    forensic_negative,
    graded_grade,
    posterior_value,
    turn_evidence,
    turn_project,
)

AUTHOR = "Author"
NOT_AUTHOR = "Not Author"
INCONCLUSIVE = "Inconclusive"

_SOURCE_SUFFIXES = (
    ".py",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".ts",
    ".tsx",
    ".java",
    ".c",
    ".h",
    ".cc",
    ".cpp",
    ".hpp",
    ".go",
    ".rs",
)


def _decision(verdict, evidence, deciding_turn, reason):
    return {
        "verdict": verdict,
        "evidence": list(evidence),
        "deciding_turn": deciding_turn,
        "reason": reason,
    }


def _resolvable(items, store):
    """Only the evidence objects that actually resolve through ``store``."""
    if store is None:
        return []
    kept = []
    for item in items or ():
        try:
            store.resolve(item)
        except Exception:
            continue
        kept.append(item)
    return kept


def _first_words(text, limit=12):
    normalized = re.sub(r"[ \t\r\n]+", " ", text or "").strip(" ")
    if not normalized:
        return ""
    return " ".join(normalized.split(" ")[:limit])


def _empty_project_evidence(project, store):
    """A resolvable repo or resume anchor for a project with no usable turns.

    A zero-turn interview still needs evidence that explains the
    ``Inconclusive`` verdict: the top-ranked source file on line 1 or the
    project's resume section.  Only objects that resolve through the store are
    returned, so the verifier never has to drop one.
    """
    if store is None:
        return []
    facts = getattr(project, "facts_map", None) or {}
    lines = facts.get("file_lines") or {}
    ordered = [path for path in (facts.get("ranked_files") or ()) if isinstance(path, str)]
    if not ordered:
        ordered = sorted(path for path in lines if isinstance(path, str))
    repo = getattr(project, "repo", None)
    if repo is not None:
        for path in ordered:
            if is_demoted(path) or not path.lower().endswith(_SOURCE_SUFFIXES):
                continue
            if int(lines.get(path) or 0) < 1:
                continue
            item = {
                "type": "code",
                "repo": repo,
                "path": path,
                "start_line": 1,
                "end_line": 1,
            }
            kept = _resolvable([item], store)
            if kept:
                return kept
    quote = _first_words(getattr(project, "section_text", "") or "")
    if quote:
        item = {"type": "resume", "quote": quote}
        kept = _resolvable([item], store)
        if kept:
            return kept
    return []


def _inconclusive_evidence(project, turns, store):
    """Resolvable evidence that explains an Inconclusive project verdict."""
    name = getattr(project, "name", "")
    for turn in turns or ():
        if turn_project(turn) != name:
            continue
        answer = getattr(turn, "answer", "")
        if not isinstance(answer, str) or not answer.strip():
            continue
        evidence, _anchor, _answer = turn_evidence(store, turn)
        kept = _resolvable(evidence, store)
        if kept:
            return kept
    return _empty_project_evidence(project, store)



def _has_open_contradiction(project, graded):
    """A turn contradiction or a contradicted claim blocks ``Author``."""
    for turn in graded:
        grade = turn.grade or {}
        if grade.get("consistency") == "contradicts_code":
            return True
        if grade.get("self_disclosure") == "not_author":
            return True
    for claim in getattr(project, "claims", ()) or ():
        if getattr(claim, "status", "") == "contradicted":
            return True
    return False


def _is_negative_turn(grade):
    if grade.get("outcome") == "fail":
        return True
    if grade.get("consistency") == "contradicts_code":
        return True
    return grade.get("self_disclosure") == "not_author"


def project_verdict(project, belief, turns, store=None):
    """Return the DESIGN 6.1 decision dict for one project.

    The decision carries ``verdict``, the ``evidence`` that backs it and the
    turn number that decided it.  ``Inconclusive`` still carries the resolvable
    evidence that explains why no authorship claim was made.
    """
    name = getattr(project, "name", "")
    repo = getattr(project, "repo", None)

    # Step 1: no repository means no repository evidence can pair a verdict.
    if repo is None:
        return _decision(
            INCONCLUSIVE,
            _empty_project_evidence(project, store),
            None,
            "the project has no repository",
        )

    project_turns = [
        turn for turn in (turns or ()) if turn_project(turn) == name
    ]
    graded = [turn for turn in project_turns if graded_grade(turn) is not None]

    # Step 2: no graded answer about the project.
    if not graded:
        return _decision(
            INCONCLUSIVE,
            _inconclusive_evidence(project, project_turns, store),
            None,
            "no graded answer was recorded for the project",
        )

    # Step 3: an explicit whole-project denial with a verbatim answer quote.
    for turn in graded:
        grade = turn.grade or {}
        if grade.get("self_disclosure") != "not_author":
            continue
        evidence, anchor, answer = turn_evidence(store, turn)
        if anchor is not None and answer is not None:
            return _decision(
                NOT_AUTHOR,
                evidence,
                turn.turn,
                "the candidate stated that they did not write the whole project",
            )

    posterior = posterior_value(belief, name)
    high = float(constant_value("verdict_high", 0.85))
    low = float(constant_value("verdict_low", 0.15))
    gate = as_int(constant_value("author_level_gate", 2), 2)

    # Step 4: a strong posterior, a consistent code-level answer, repository
    # evidence and no open contradiction.
    if (
        posterior is not None
        and posterior >= high
        and not _has_open_contradiction(project, graded)
    ):
        for turn in graded:
            grade = turn.grade or {}
            level = effective_level(turn)
            if grade.get("consistency") != "consistent":
                continue
            if level is None or level < gate:
                continue
            evidence, anchor, answer = turn_evidence(store, turn)
            if anchor is not None and answer is not None:
                return _decision(
                    AUTHOR,
                    evidence,
                    turn.turn,
                    "the posterior is at or above the Author bound with a "
                    "consistent code-level answer",
                )

    # Step 5: a negative forensic channel plus a negative interview channel.
    if (
        posterior is not None
        and posterior <= low
        and forensic_negative(belief, name)
    ):
        for turn in graded:
            if not _is_negative_turn(turn.grade or {}):
                continue
            evidence, anchor, answer = turn_evidence(store, turn)
            if anchor is not None and answer is not None:
                return _decision(
                    NOT_AUTHOR,
                    evidence,
                    turn.turn,
                    "the posterior is at or below the Not Author bound with a "
                    "forensic negative and a contradicting answer",
                )

    # Step 6: anything else.
    return _decision(
        INCONCLUSIVE,
        _inconclusive_evidence(project, project_turns, store),
        None,
        "the evidence is thin or ambiguous for the project",
    )


def overall_verdict(decisions):
    """Combine project verdicts exactly as DESIGN 6.1 does."""
    verdicts = []
    for decision in decisions or ():
        if isinstance(decision, dict):
            verdicts.append(decision.get("verdict"))
    if NOT_AUTHOR in verdicts:
        return NOT_AUTHOR
    if AUTHOR in verdicts:
        return AUTHOR
    return INCONCLUSIVE


def deciding_evidence(decisions, verdict):
    """Return the first decision's evidence that carries ``verdict``."""
    for decision in decisions or ():
        if isinstance(decision, dict) and decision.get("verdict") == verdict:
            return list(decision.get("evidence") or ())
    return []


def deciding_project(decisions, verdict):
    """Return the first project name that carries ``verdict``, or ``None``."""
    for decision in decisions or ():
        if isinstance(decision, dict) and decision.get("verdict") == verdict:
            return decision.get("name")
    return None
