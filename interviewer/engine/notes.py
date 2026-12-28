"""Live notes built from the state (DESIGN section 5.5).

``notes()`` is a pure function of state.  Before the first answer, only claims
with repository evidence are decided; after it, every decided note pairs the
turn's repository anchor with the answer evidence.  Anything unpaired is
``unclear`` and never claims a verdict.
"""

from ..heuristics import constant_value
from ..ingest.sanitize import sanitize
from .grader import _signal_sentences, matched_key_points

_REPO_TYPES = ("code", "commit", "build")
_ANSWER_LIMIT = constant_value("notes_answer_cap", 20)
_CONTRADICTED_LIMIT = constant_value("notes_contradicted_cap", 20)
_UNCLEAR_LIMIT = constant_value("notes_unclear_cap", 40)
_MANIPULATION_LIMIT = constant_value("notes_manipulation_cap", 40)
_QUOTE_WORDS = constant_value("grader_quote_max_words", 40)
_CLAIM_LIMIT = constant_value("notes_claim_cap", 6)


def _one_line(value):
    import re

    return re.sub(r"[ \t\r\n]+", " ", value or "").strip(" ")


def _words(value):
    return [word for word in _one_line(value).split(" ") if word]


def _shortest_signal_quote(answer, answer_key):
    """Shortest verbatim signal sentence, or ``""`` when none exists."""
    normalized = _one_line(answer)
    best = None
    for sentence in _signal_sentences(answer, answer_key):
        sentence = _one_line(sentence)
        if not sentence or sentence not in normalized:
            continue
        words = _words(sentence)
        capped = " ".join(words[:_QUOTE_WORDS])
        if capped not in normalized:
            continue
        if best is None or len(words) < len(_words(best)):
            best = capped
    return best or ""


def _answer_quote(turn):
    answer = getattr(turn, "answer", "") or ""
    normalized = _one_line(answer)
    # Prefer the sentence that carries the grading signal (a disclosure or a
    # matched answer key) so a contradicted note quotes the actual denial.
    signal = _shortest_signal_quote(answer, getattr(turn, "answer_key", ()) or ())
    if signal:
        return signal
    quote = _one_line(getattr(turn, "quote", ""))
    if quote and quote in normalized:
        return quote
    grade = getattr(turn, "grade", None) or {}
    for candidate in grade.get("quotes") or ():
        if isinstance(candidate, str) and candidate and _one_line(candidate) in normalized:
            return _one_line(candidate)
    return " ".join(_words(answer)[:12])


def _answer_evidence(store, turn):
    if store is None:
        return None
    quote = _answer_quote(turn)
    if not quote:
        return None
    try:
        return store.answer(getattr(turn, "turn", 0), quote).to_json()
    except Exception:
        return None


def _anchor_evidence(store, turn):
    anchor = getattr(turn, "anchor", None)
    if not isinstance(anchor, dict) or store is None:
        return None
    if anchor.get("type") not in _REPO_TYPES:
        return None
    try:
        evidence = store.resolve(anchor)
    except Exception:
        return None
    value = evidence.to_json() if hasattr(evidence, "to_json") else evidence
    if isinstance(value, dict) and value.get("type") in _REPO_TYPES:
        return value
    return None


def _anchor_path(anchor):
    if not isinstance(anchor, dict):
        return ""
    if anchor.get("type") == "code":
        return str(anchor.get("path", ""))
    if anchor.get("type") == "commit":
        return str(anchor.get("sha", ""))[:7]
    return ""


def _matched_keys(turn):
    """Only keys the deterministic span gate credited with a verbatim quote."""
    points = matched_key_points(
        getattr(turn, "answer", "") or "",
        getattr(turn, "answer_key", ()) or (),
    )
    keys = []
    for point in points:
        key = str(point.get("key") or "")
        if key and key not in keys:
            keys.append(key)
    return keys


def _repo_claim_evidence(claim):
    evidence = []
    for item in getattr(claim, "evidence", ()) or ():
        value = item.to_json() if hasattr(item, "to_json") else item
        if isinstance(value, dict) and value.get("type") in _REPO_TYPES:
            evidence.append(value)
    return evidence


def _claim_notes(claims):
    verified = []
    contradicted = []
    unclear = []
    for claim in claims or ():
        try:
            evidence = _repo_claim_evidence(claim)
            item = {"text": _one_line(getattr(claim, "text", "")), "evidence": evidence}
            if not item["text"]:
                continue
            status = getattr(claim, "status", "")
            if status in ("verified", "contradicted") and evidence:
                (verified if status == "verified" else contradicted).append(item)
            else:
                unclear.append(item)
        except Exception:
            continue
    return verified, contradicted, unclear


def _turn_notes(turn, store):
    verified = None
    contradicted = None
    unclear = None
    try:
        answer = _answer_evidence(store, turn)
        if answer is None:
            return None, None, None
        anchor = _anchor_evidence(store, turn)
        grade = getattr(turn, "grade", None) or {}
        outcome = grade.get("outcome")
        level = int(grade.get("level_shown") or 0)
        path = _anchor_path(getattr(turn, "anchor", None))
        number = getattr(turn, "turn", 0)

        if grade.get("self_disclosure") == "not_author" and anchor is not None:
            text = "Turn %d: the answer says the candidate did not write this code." % number
            contradicted = {"text": text, "evidence": [answer, anchor]}
            return None, contradicted, None
        if grade.get("consistency") == "contradicts_code" and anchor is not None:
            text = "Turn %d: the answer contradicts the anchored code." % number
            contradicted = {"text": text, "evidence": [answer, anchor]}
            return None, contradicted, None
        if outcome == "pass" and level >= 2 and anchor is not None:
            keys = _matched_keys(turn)
            key_text = ", ".join("`%s`" % key for key in keys[:3])
            if key_text and path:
                text = "Turn %d: the answer matched code key points %s in `%s`." % (
                    number,
                    key_text,
                    path,
                )
            elif key_text:
                text = "Turn %d: the answer matched code key points %s." % (number, key_text)
            else:
                text = "Turn %d: the answer matched the anchored code." % number
            verified = {"text": text, "evidence": [answer, anchor]}
            return verified, None, None
        if outcome in ("partial", "fail", "unsupported", None):
            text = "Turn %d: the answer is %s and does not settle authorship." % (
                number,
                "only partly supported" if outcome == "partial" else "unsupported",
            )
            unclear = {"text": text, "evidence": [answer]}
            return None, None, unclear
    except Exception:
        return None, None, None
    return None, None, None


def _answer_flag_notes(turn, store):
    notes = []
    try:
        sanitized = sanitize(getattr(turn, "answer", "") or "", "answer")
    except Exception:
        return notes
    for flag in sanitized.flags:
        try:
            quote = _one_line(sanitized.raw_flag_text(flag))
            if not quote:
                continue
            text = (
                "Manipulation signal: the candidate answer at turn %d contains "
                "instruction-like text '%s' (pattern %s). It is excluded from grading."
                % (getattr(turn, "turn", 0), quote, flag.pattern)
            )
            evidence = []
            if store is not None:
                try:
                    evidence = [store.answer(getattr(turn, "turn", 0), quote).to_json()]
                except Exception:
                    evidence = []
            notes.append({"text": text, "evidence": evidence})
        except Exception:
            continue
    return notes


def source_flag_text(flag):
    """One-line manipulation note text for one source flag."""
    where = flag.get("where", "")
    pattern = flag.get("pattern", "")
    quote = _one_line(flag.get("quote") or flag.get("text") or "")
    if where == "resume":
        text = (
            "Manipulation signal: the resume contains instruction-like text "
            "'%s' (pattern %s). It is excluded from grading." % (quote, pattern)
        )
    elif where == "build":
        text = (
            "Manipulation signal: the build log of `%s` contains instruction-like "
            "text '%s' (pattern %s). It is excluded from grading."
            % (flag.get("repo", ""), quote, pattern)
        )
    else:
        text = (
            "Manipulation signal: `%s:%s` contains instruction-like text '%s' "
            "(pattern %s). It is excluded from grading."
            % (flag.get("repo", ""), flag.get("path", ""), quote, pattern)
        )
    return _one_line(text)


def _source_flag_notes(flags):
    notes = []
    for flag in flags or ():
        try:
            if not isinstance(flag, dict):
                continue
            evidence = flag.get("evidence") or []
            notes.append({"text": source_flag_text(flag), "evidence": list(evidence)})
        except Exception:
            continue
    return notes


def build_notes(state, belief, projects, claims, store):
    """Return ``{"verified": [...], "contradicted": [...], "unclear": [...]}``."""
    verified = []
    contradicted = []
    unclear = []
    manipulation = []
    answered = any(
        isinstance(getattr(turn, "answer", None), str) and getattr(turn, "answer").strip()
        for turn in getattr(state, "turns", ())
    )
    claim_verified, claim_contradicted, claim_unclear = _claim_notes(claims)
    # A live interviewer reads decision-bearing lines, not every claim: the
    # contradictions first, then undecided claims, then verified ones.
    claim_verified = claim_verified[:_CLAIM_LIMIT]
    claim_contradicted = claim_contradicted[:_CLAIM_LIMIT]
    claim_unclear = claim_unclear[:_CLAIM_LIMIT]
    if answered:
        unclear.extend(claim_contradicted)
        unclear.extend(claim_unclear)
        for item in claim_verified:
            # A code-verified claim is not unverified just because the
            # candidate has not explained it yet.  Label it so a human reader
            # does not mistake the unclear bucket for a missing verdict.
            unclear.append(
                {
                    "text": "Code-verified, awaiting candidate explanation: %s"
                    % item["text"],
                    "evidence": list(item.get("evidence") or ()),
                }
            )
    else:
        verified.extend(claim_verified)
        contradicted.extend(claim_contradicted)
        unclear.extend(claim_unclear)
        if not claims and not verified and not contradicted and not unclear:
            unclear.append({"text": "No resume claim has been checked yet.", "evidence": []})

    for turn in getattr(state, "turns", ()):
        answer = getattr(turn, "answer", "") or ""
        if not isinstance(answer, str) or not answer.strip():
            continue
        if not answered:
            continue
        turn_verified, turn_contradicted, turn_unclear = _turn_notes(turn, store)
        if turn_verified is not None:
            verified.append(turn_verified)
        if turn_contradicted is not None:
            contradicted.append(turn_contradicted)
        if turn_unclear is not None:
            unclear.append(turn_unclear)
        manipulation.extend(_answer_flag_notes(turn, store))

    manipulation.extend(_source_flag_notes(getattr(state, "flags", ()) or ()))

    if not verified and not contradicted and not unclear and not manipulation:
        unclear.append({"text": "No note is available yet.", "evidence": []})
    # Manipulation notes are capped on their own so the general unclear cap
    # can never slice them away.
    manipulation = manipulation[:_MANIPULATION_LIMIT]
    result = {
        "verified": verified[:_ANSWER_LIMIT],
        "contradicted": contradicted[:_CONTRADICTED_LIMIT],
        "unclear": manipulation + unclear[:_UNCLEAR_LIMIT],
    }
    return result
