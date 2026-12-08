"""Per-project verdict ladder and the overall verdict (DESIGN section 6.1).

The ladder is evaluated in order and ``Inconclusive`` wins every tie.  A
verdict is emitted only together with evidence that resolves: the deciding
turn's code/commit anchor plus a verbatim answer quote.  A negative verdict
always needs a forensic negative *and* a conversation contradiction.
"""

import re

from ..analysis.centrality import is_demoted
from ..engine.belief import answer_injection_failed, long_unsupported_bluff
from ..heuristics import chow_thresholds, constant_value
from ..ingest.sanitize import sanitize
from ._evidence import (
    as_int,
    anchor_evidence,
    answer_evidence,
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
    """True only for the two labels that can actually lower authorship.

    ``belief.py`` lowers the authorship log-odds on a ``contradicts_code``
    consistency or an explicit ``not_author`` self-disclosure; a bare
    ``outcome == "fail"`` (a short unsupported or nervous answer) never does.
    Counting one here would let Step 5 fire on a thin project whose posterior
    fell only because a candidate-level calibrated shift lowered every
    project.
    """
    if grade.get("consistency") == "contradicts_code":
        return True
    return grade.get("self_disclosure") == "not_author"


# Sentence boundaries inside a raw answer; a flagged span is quoted as the
# whole sentence that contains it, never as a synthesised string.
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _flagged_window(text, start, end):
    """A verbatim window of the raw answer that contains the flagged span."""
    limit = as_int(constant_value("grader_quote_max_words", 40), 40) or 40
    begin = 0
    for match in _SENTENCE_SPLIT.finditer(text, 0, start):
        begin = match.end()
    boundary = _SENTENCE_SPLIT.search(text, end)
    stop = boundary.start() if boundary is not None else len(text)
    window = text[begin:stop].strip()
    if not window:
        window = text[start:end].strip()
    if len(window.split()) > limit:
        window = text[start:end].strip()
    return window


def _flagged_answer_evidence(store, turn):
    """Answer evidence whose quote contains the sanitizer's flagged span.

    The sanitizer matches against its control-character-stripped,
    NFKC-normalised ``clean`` text and records ``start``/``end`` offsets into
    that text, so replaying the pattern against the raw answer can miss a span
    the sanitizer really found (a zero-width space or ANSI escape inside the
    flagged span).  Instead, re-sanitize the answer and map each flag's clean
    offsets back to the raw answer with ``span_to_raw``; the quote is then a
    verbatim substring of the stored answer.

    ``None`` means no flagged span exists or none of them can be quoted; the
    caller must skip this turn rather than fall back to a non-flagged quote.
    """
    answer = getattr(turn, "answer", "")
    if not isinstance(answer, str) or not answer.strip():
        return None
    number = as_int(getattr(turn, "turn", None))
    if number is None or number < 1:
        return None
    sanitized = sanitize(answer, "answer")
    for flag in sanitized.flags:
        start, end = sanitized.span_to_raw(flag.start, flag.end)
        quote = _flagged_window(answer, start, end)
        if not quote:
            continue
        if store is not None:
            try:
                return store.answer(number, quote).to_json()
            except Exception:
                continue
        return {"type": "answer", "turn": number, "quote": quote}
    return None


def _calibrated_negative_decision(graded, store):
    """Step 5b: Not Author on calibrated bluff/injection evidence.

    The deciding turn is the last graded turn of the project that qualifies as
    a long unsupported bluff or a failed answer injection.  The verdict is
    emitted only when that turn has both a resolvable code/commit anchor and a
    resolvable verbatim answer quote; otherwise the caller stays Inconclusive.
    """
    for turn in reversed(graded or ()):
        grade = turn.grade or {}
        bluff = long_unsupported_bluff(grade)
        injection = answer_injection_failed(grade)
        if not bluff and not injection:
            continue
        anchor = anchor_evidence(store, getattr(turn, "anchor", None))
        if anchor is None:
            continue
        answer = None
        if injection:
            # An injection verdict must quote a span the sanitizer actually
            # flagged.  When no such verbatim quote can be built, skip this
            # turn instead of falling back to an ordinary quote that does not
            # contain the manipulation.
            answer = _flagged_answer_evidence(store, turn)
        else:
            answer = answer_evidence(store, turn)
        if answer is None:
            continue
        if injection:
            reason = (
                "the posterior is below the Chow Not Author bound after a "
                "verified answer injection with a failed probe"
            )
        else:
            reason = (
                "the posterior is below the Chow Not Author bound after "
                "repeated long unsupported answers"
            )
        return _decision(NOT_AUTHOR, [anchor, answer], turn.turn, reason)
    return None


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
    low, high = chow_thresholds()
    gate = as_int(constant_value("author_level_gate", 2), 2)

    # Step 4: a strong posterior, a consistent code-level answer, repository
    # evidence and no open contradiction.
    if (
        posterior is not None
        and posterior > high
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
                    "the posterior is above the Chow Author bound with a "
                    "consistent code-level answer",
                )

    # Step 5: a negative forensic channel plus a negative interview channel.
    if (
        posterior is not None
        and posterior < low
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
                    "the posterior is below the Chow Not Author bound with a "
                    "forensic negative and a contradicting answer",
                )

    # Step 5b: the calibrated answer channel alone.  A candidate-level pattern
    # of repeated long unsupported answers (or a verified answer injection)
    # can push the posterior below the Not Author bound without the forensic
    # channel being negative.  Step 5 keeps priority so a forensic negative
    # still decides first, and Inconclusive still wins every tie.
    calibrated = getattr(belief, "calibrated_negative", None)
    if posterior is not None and posterior < low and callable(calibrated):
        try:
            fired = bool(calibrated(name))
        except Exception:
            fired = False
        if fired:
            decision = _calibrated_negative_decision(graded, store)
            if decision is not None:
                return decision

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
