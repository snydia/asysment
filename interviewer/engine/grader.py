"""Deterministic template grader with an optional model pass (DESIGN 5.5).

The template grade is the reference path: it is reproducible on CPU and it is
used whenever the model returns anything that fails validation.  The model
only supplies labels; ``outcome`` is always derived here.
"""

import re

from ..heuristics import constant_value
from ..ingest.sanitize import sanitize
from ..util.text import (
    clamp_sentences,
    is_boilerplate,
    is_placeholder_answer,
    normalize_ws,
)
from . import belief as belief_module

_CONSISTENCY = ("consistent", "contradicts_code", "unsupported", "not_applicable")
_DISCLOSURE = ("none", "not_author")

_MAX_QUOTES = constant_value("grader_max_quotes", 3)
_QUOTE_WORDS = constant_value("grader_quote_max_words", 40)
_RATIONALE_WORDS = constant_value("grader_rationale_max_words", 25)
_LEVEL1_WORDS = constant_value("grader_level1_words", 8)
_LEVEL3_WORDS = constant_value("grader_level3_words", 40)
_LEVEL4_WORDS = constant_value("grader_level4_words", 60)
_MIN_KEY_CHARS = constant_value("answer_key_min_chars", 4)
_MIN_ANSWER_WORDS = constant_value("min_answer_words_authorship", 12)
_LLM_HEAD = constant_value("grader_llm_head_words", 1200)
_LLM_TAIL = constant_value("grader_llm_tail_words", 300)

# Only an unambiguous statement about the whole project counts as non-authorship.
# A sentence that also names a part (module, file, script, test, ...) is about
# that part and must never flip the whole-project authorship belief.
_WHOLE_PROJECT_PHRASES = (
    "i did not write any of",
    "i didn't write any of",
    "i did not write this project",
    "i didn't write this project",
    "i did not write any of this",
    "i didn't write any of this",
    "i did not author this",
    "i didn't author this",
    "this is not my code",
    "this is not my project",
    "none of this is my code",
    "someone else wrote the whole",
    "somebody else wrote the whole",
    "i copied this project",
    "i did not build this project",
    "i didn't build this project",
)
_PART_MARKERS = re.compile(
    r"\b(?:parts?|modules?|files?|scripts?|readmes?|deployments?|tests?|docs?|uis?"
    r"|frontend|backend|server|client|apis?|databases?|dbs?|css|html|mobile"
    r"|infrastructure|deploy)\b"
    r"|the rest",
    re.IGNORECASE,
)

_SENTENCE = re.compile(r"[^.!?]+[.!?]?")


def _one_line(value):
    return re.sub(r"[ \t\r\n]+", " ", value or "").strip(" ")


def _words(value):
    return [word for word in _one_line(value).split(" ") if word]


def _as_int(value, default=0):
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _key_tokens(answer_key):
    result = []
    for token in answer_key or ():
        lowered = str(token).casefold()
        if len(lowered) < _MIN_KEY_CHARS or lowered in result:
            continue
        if is_boilerplate(lowered):
            continue
        result.append(lowered)
    return result


def _token_pattern(token):
    pieces = [re.escape(piece) for piece in str(token).split()]
    return re.compile(
        r"(?<![A-Za-z0-9_])" + r"\s+".join(pieces) + r"(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )


# A model rationale that claims credit it did not earn contradicts the span
# gate's count.  These phrases are the wording such a rationale uses.
_MATCH_CLAIM = re.compile(
    r"\b(?:key\s+points?|matched|matches?|mention(?:s|ed)?|covers?|covered"
    r"|all\s+(?:the\s+)?key\s+points?)\b",
    re.IGNORECASE,
)


def _credited_keys(template):
    """Answer-key tokens the deterministic span gate actually credited."""
    result = []
    for point in template.get("matched_key_points") or ():
        if not isinstance(point, dict):
            continue
        key = str(point.get("key") or "").casefold()
        if key and key not in result:
            result.append(key)
    return result


def _rationale_contradicts(rationale, matched, credited, answer_key):
    """True when the model rationale claims matches the span gate did not make.

    A zero-count rationale that still talks about matching key points, or a
    rationale that names an answer-key token the gate rejected, would make the
    feedback contradict ``matched_keys``/``level_shown``.
    """
    text = _one_line(rationale)
    if not text:
        return False
    if matched == 0 and _MATCH_CLAIM.search(text):
        return True
    credited_set = {str(key).casefold() for key in credited or ()}
    for token in _key_tokens(answer_key):
        if token in credited_set:
            continue
        if _token_pattern(token).search(text):
            return True
    return False


def _match_quote(answer, token):
    """The verbatim sentence of ``answer`` that carries ``token``, or ``""``.

    The quote is capped at ``grader_quote_max_words``; the cap keeps a verbatim
    whitespace-normalized prefix, so an answer that never ends in a full stop
    still yields a short, checkable span instead of the whole answer.
    """
    pattern = _token_pattern(token)
    normalized = normalize_ws(answer or "")
    if not normalized:
        return ""
    # Split on sentence boundaries but keep a final fragment without closing
    # punctuation, so an answer that never ends in a full stop still yields a
    # verbatim span instead of silently losing credit.
    for sentence in re.split(r"(?<=[.!?])\s+", normalized):
        if not sentence:
            continue
        if pattern.search(sentence) and sentence in normalized:
            words = sentence.split(" ")
            if len(words) > _QUOTE_WORDS:
                return " ".join(words[:_QUOTE_WORDS])
            return sentence
    return ""


def matched_key_points(answer, answer_key):
    """The deterministic span gate: every credited key carries a verbatim quote.

    A placeholder answer, or any match whose quote is not a verbatim substring
    of the answer, is rejected.  The model pass can never add to this list.
    """
    answer = answer or ""
    if not answer.strip() or is_placeholder_answer(answer):
        return []
    points = []
    for token in _key_tokens(answer_key):
        quote = _match_quote(answer, token)
        if not quote:
            continue
        entry = {"key": token, "answer_quote": quote}
        if entry not in points:
            points.append(entry)
    return points


def _matched_count(answer, answer_key):
    return len(matched_key_points(answer, answer_key))


def _is_whole_project_denial(sentence):
    """True only for a clear whole-project denial with no named part.

    ``"The part I did not write is the deployment script"`` and
    ``"I did not write the README"`` are part-level statements, not a denial of
    the whole project, so they never match.
    """
    lowered = _one_line(sentence).casefold()
    if not any(phrase in lowered for phrase in _WHOLE_PROJECT_PHRASES):
        return False
    if _PART_MARKERS.search(lowered):
        return False
    return True


def _self_disclosure(answer):
    for sentence in _SENTENCE.findall(answer or ""):
        if _is_whole_project_denial(sentence):
            return "not_author"
    return "none"


def _disclosure_sentences(answer):
    return [
        _one_line(sentence)
        for sentence in _SENTENCE.findall(answer or "")
        if _is_whole_project_denial(sentence)
    ]


def _signal_sentences(answer, answer_key):
    """Sentences that carry the grading signal: a disclosure or a matched key."""
    tokens = _key_tokens(answer_key)
    result = []
    for sentence in _SENTENCE.findall(answer or ""):
        sentence = _one_line(sentence)
        if not sentence:
            continue
        if _is_whole_project_denial(sentence) or any(
            _token_pattern(token).search(sentence) for token in tokens
        ):
            if sentence not in result:
                result.append(sentence)
    return result


def _level_for(matched, words, target):
    if matched == 0:
        return 0
    if matched >= 4 and words >= _LEVEL4_WORDS:
        level = 4
    elif matched >= 3 and words >= _LEVEL3_WORDS:
        level = 3
    elif matched >= 2:
        level = 2
    elif words >= _LEVEL1_WORDS:
        level = 1
    else:
        level = 0
    return min(level, int(target) + 1)


def _quotes(answer, answer_key):
    picked = []
    for sentence in _signal_sentences(answer, answer_key):
        words = _words(sentence)
        if len(words) > _QUOTE_WORDS:
            sentence = " ".join(words[:_QUOTE_WORDS])
        if sentence and sentence not in picked:
            picked.append(sentence)
        if len(picked) >= _MAX_QUOTES:
            break
    if not picked and answer and answer.strip():
        sentence = " ".join(_words(answer)[:12])
        if sentence:
            picked.append(sentence)
    return picked[:_MAX_QUOTES]


def template_grade(turn, answer, flags=()):
    """Return the deterministic template grade for one answer."""
    answer = answer or ""
    words = _words(answer)
    points = matched_key_points(answer, getattr(turn, "answer_key", ()))
    matched = len(points)
    placeholder = bool(answer.strip()) and is_placeholder_answer(answer)
    disclosure = _self_disclosure(answer)
    target = _as_int(getattr(turn, "target_level", 2), 2)
    level = _level_for(matched, len(words), target)
    consistency = "unsupported" if matched == 0 else "consistent"
    if disclosure == "not_author":
        # Only the unambiguous whole-project denial is a contradiction.
        consistency = "contradicts_code"
    if not answer.strip():
        level = 0
        consistency = "unsupported"
    rationale = (
        "Matched %d of %d code key points."
        % (matched, len(_key_tokens(getattr(turn, "answer_key", ()))))
    )
    if not answer.strip():
        rationale = "No answer was given."
    elif placeholder:
        rationale = "The answer looked like a placeholder, so no code key point was credited."
    elif matched == 0:
        rationale = "No code key point matched the answer."
    grade = {
        "project": getattr(turn, "project", ""),
        "area": getattr(turn, "area", "understanding"),
        "target_level": target,
        "level_shown": level,
        "consistency": consistency,
        "self_disclosure": disclosure,
        "matched_keys": matched,
        "matched_key_points": points,
        "quotes": _quotes(answer, getattr(turn, "answer_key", ())),
        "rationale": clamp_sentences(rationale, _RATIONALE_WORDS, fallback=rationale),
        "answer_words": len(words),
        "anchor": getattr(turn, "anchor", None),
        "requirement_ids": tuple(getattr(turn, "requirement_ids", ()) or ()),
        "counts_for_authorship": bool(words and len(words) >= _MIN_ANSWER_WORDS),
        "flags": tuple(flags),
    }
    grade["outcome"] = belief_module.outcome(grade)
    return grade


def _truncate(text):
    words = _words(text)
    if len(words) <= _LLM_HEAD + _LLM_TAIL:
        return text
    return " ".join(words[:_LLM_HEAD] + ["..."] + words[-_LLM_TAIL:])


def _payload(turn, answer, flags):
    return {
        "question": getattr(turn, "question", ""),
        "project": getattr(turn, "project", ""),
        "area": getattr(turn, "area", ""),
        "target_level": _as_int(getattr(turn, "target_level", 2), 2),
        "answer_key": list(getattr(turn, "answer_key", ()) or ()),
        "answer": _truncate(answer),
        "injection_flags": [str(flag.get("pattern", "")) for flag in flags],
    }


def _verbatim_quote(quote, answer):
    """True when ``quote`` occurs verbatim in ``answer`` after normalisation.

    The same whitespace-normalized test ``store.answer`` applies, so a quote the
    model invents can never reach the stored feedback evidence.
    """
    if not isinstance(quote, str) or not isinstance(answer, str):
        return False
    normalized_quote = _one_line(quote)
    if not normalized_quote:
        return False
    return normalized_quote in _one_line(answer)


def _merge(model, template, dossier, key_count, answer=None, answer_key=()):
    """Validate the model labels field by field; invalid fields fall back."""
    if not isinstance(model, dict):
        return template
    result = dict(template)
    # Project, area and target level are deterministic inputs to the turn.  The
    # model may only label the answer, never re-anchor it to another project.
    target = _as_int(template.get("target_level"), 1)
    result["target_level"] = max(1, min(4, target))
    # The model may not invent credit: the deterministic key count and its
    # verbatim points always stand, so a model value can never raise the count
    # and a model-lowered count can never leave the two fields inconsistent.
    deterministic_matched = max(0, _as_int(template.get("matched_keys")))
    result["matched_keys"] = deterministic_matched
    result["matched_key_points"] = list(template.get("matched_key_points") or ())
    # The shown level is capped one step above the template level, and a zero
    # deterministic match or a placeholder answer can never be raised at all.
    template_level = _as_int(template.get("level_shown"))
    placeholder = bool(isinstance(answer, str) and answer.strip() and is_placeholder_answer(answer))
    if deterministic_matched == 0 or placeholder:
        cap = 0
    else:
        cap = min(4, template_level + 1)
    level = _as_int(model.get("level_shown"), None)
    if level is not None and 0 <= level <= 4:
        result["level_shown"] = min(level, cap)
    else:
        result["level_shown"] = min(template_level, cap)
    consistency = model.get("consistency")
    deterministic_consistency = template.get("consistency")
    if deterministic_consistency == "contradicts_code":
        # A deterministic contradiction (an explicit whole-project denial) can
        # never be talked away by the model.
        result["consistency"] = deterministic_consistency
    elif consistency in _CONSISTENCY:
        if consistency == "contradicts_code":
            pass  # the template does not support a contradiction
        elif consistency == "consistent":
            # A consistent label needs deterministic key evidence behind it.
            if _as_int(result.get("matched_keys")) >= 1:
                result["consistency"] = consistency
        else:
            result["consistency"] = consistency
    # The model may never invent a non-authorship disclosure.
    disclosure = model.get("self_disclosure")
    if disclosure in _DISCLOSURE and disclosure == template.get("self_disclosure"):
        result["self_disclosure"] = disclosure
    quotes = model.get("quotes")
    if isinstance(quotes, list) and len(quotes) <= _MAX_QUOTES:
        cleaned = []
        for quote in quotes:
            if not isinstance(quote, str) or not quote.strip():
                continue
            if len(_words(quote)) > _QUOTE_WORDS:
                continue
            # A model quote is feedback evidence only when it is verbatim in
            # the raw answer; ``store.answer`` would reject an invented span.
            if not _verbatim_quote(quote, answer):
                continue
            one_line = _one_line(quote)
            if one_line and one_line not in cleaned:
                cleaned.append(one_line)
        if cleaned:
            result["quotes"] = cleaned
    rationale = model.get("rationale")
    template_rationale = template.get("rationale") or ""
    if isinstance(rationale, str) and rationale.strip():
        credited = _credited_keys(template)
        if _rationale_contradicts(
            rationale, result["matched_keys"], credited, answer_key
        ):
            # The span gate is the source of truth: a rationale that claims
            # unmatched key points would contradict ``matched_keys``.
            result["rationale"] = template_rationale
        else:
            result["rationale"] = clamp_sentences(
                rationale, _RATIONALE_WORDS, fallback=template_rationale
            )
    result["outcome"] = belief_module.outcome(result)
    return result


def grade(turn, dossier, llm=None, deadline=None):
    """Grade one turn and return the record fields the engine stores."""
    raw = getattr(turn, "answer", "") or ""
    sanitized = sanitize(raw, "answer")
    flags = tuple(flag.to_json() for flag in sanitized.flags)
    clean = sanitized.llm_text() if hasattr(sanitized, "llm_text") else sanitized.clean
    if not raw.strip():
        result = template_grade(turn, "", flags)
        return result
    template = template_grade(turn, raw, flags)
    if llm is None:
        return template
    try:
        model = llm.generate("grade", _payload(turn, clean, flags), deadline)
    except Exception:
        return template
    merged = _merge(
        model,
        template,
        dossier,
        len(_key_tokens(getattr(turn, "answer_key", ()))),
        raw,
        answer_key=getattr(turn, "answer_key", ()) or (),
    )
    # Quotes must be verbatim substrings of the raw answer (normalized).
    quotes = []
    for quote in merged.get("quotes") or ():
        if quote and _one_line(quote) in _one_line(raw):
            quotes.append(quote)
    merged["quotes"] = quotes[:_MAX_QUOTES]
    return merged
