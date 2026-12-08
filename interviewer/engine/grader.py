"""Deterministic template grader with an optional model pass (DESIGN 5.5).

The template grade is the reference path: it is reproducible on CPU and it is
used whenever the model returns anything that fails validation.  The model
only supplies labels; ``outcome`` is always derived here.
"""

import re
from dataclasses import dataclass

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


# Meta/question frames.  An answer that only echoes the question's identifiers
# ("the question asks about the parser and the cache") is not evidence that the
# candidate understands them, so a key occurrence inside such a clause needs
# its own concrete explanation to be credited.
_META_PHRASES = (
    "the question",
    "asks about",
    "you asked",
    "your question",
    "i cannot explain",
    "i can't explain",
    "i don't know",
    "i do not know",
    "i have no idea",
    "i did not write",
    "i didn't write",
    "not my code",
)
_META_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:%s)(?![A-Za-z0-9_])"
    % "|".join(
        r"\s+".join(re.escape(word) for word in phrase.split(" "))
        for phrase in sorted(_META_PHRASES, key=len, reverse=True)
    ),
    re.IGNORECASE,
)
# Frame vocabulary: it never counts as the concrete explanation a meta clause
# needs (interrogatives and the meta verbs themselves).
_META_WORDS = frozenset(
    (
        "question", "questions", "ask", "asks", "asked", "asking",
        "answer", "answers", "answered", "explain", "explains", "explained",
        "explaining", "know", "knows", "knew", "known", "idea", "wonder",
        "remember", "sure", "what", "which", "who", "whom", "whose", "why",
        "how",
    )
)
_META_MIN_TOKENS = constant_value("grader_meta_min_tokens", 2)
_CLAUSE_SPLIT_MIN_TOKENS = constant_value("clause_split_min_tokens", 3)

# A denial is not a claim.  ``"I did not write the argparse parser and its
# migration logic"`` names a key token and two extra technical nouns, but the
# candidate is disclaiming the work, not demonstrating it, so no credit may
# follow from that clause.  These phrases are the same meta frames that mark a
# clause as meta, split into the subset that asserts a negative.
_DENIAL_PHRASES = (
    "i did not write",
    "i didn't write",
    "i did not author",
    "i didn't author",
    "not my code",
    "cannot explain",
    "can not explain",
    "can't explain",
    "don't know",
    "do not know",
    "no idea",
    # Authorship denials an interviewee actually voices.  These stay concrete
    # authorship/participation disclaimers; bare "not"/"no" is deliberately
    # absent because generic negation would strip genuine technical claims
    # ("the parser is not a thin wrapper").
    "never touched",
    "never wrote",
    "never authored",
    "never worked on",
    "never saw",
    "never used",
    "never seen",
    "haven't seen",
    "have not seen",
    "haven't worked",
    "have not worked",
    "nothing to do with",
    "not familiar with",
    "can't speak to",
    "cannot speak to",
    "can not speak to",
    "can't remember",
    "cannot remember",
    "can not remember",
    "don't remember",
    "do not remember",
    "can't recall",
    "cannot recall",
    "can not recall",
    "not mine",
    "is not mine",
    "wasn't me",
    "was not me",
    "didn't do",
    "did not do",
    "didn't build",
    "did not build",
    "didn't touch",
    "did not touch",
    "don't recall",
    "do not recall",
    "no memory of",
    "didn't work on",
    "did not work on",
    "haven't touched",
    "have not touched",
)
_DENIAL_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:%s)(?![A-Za-z0-9_])"
    % "|".join(
        r"\s+".join(re.escape(word) for word in phrase.split(" "))
        for phrase in sorted(_DENIAL_PHRASES, key=len, reverse=True)
    ),
    re.IGNORECASE,
)

# The sentinel a flagged span is masked with before key matching.  It is not
# whitespace (so ``normalize_ws`` alignment is unchanged), not a sentence
# terminator (so sentence splitting is unchanged) and not
# ``[A-Za-z0-9_]`` (so it can never complete a key token at a span edge).
_FLAG_MASK = "\u2022"


def _strip_meta(value):
    """Remove the meta/question frames from ``value``, keeping the rest."""
    value = _META_RE.sub(" ", value or "")
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"\s+([,.!?;:])", r"\1", value)
    return value.strip(" \t")


def _is_meta_clause(clause):
    return bool(_META_RE.search(clause or ""))


def _meta_credits(clause, key_tokens=()):
    """True when a meta clause also explains two concrete technical facts.

    ``key_tokens`` are the answer-key tokens themselves: echoing them back
    earns nothing.  The count uses the same technical-token notion as the rest
    of the grader, minus the frame vocabulary.
    """
    tokens = []
    for raw in _TECH_TOKEN.findall(_strip_meta(clause).casefold()):
        if len(raw) < 2 or raw in _STOPWORDS or raw in _META_WORDS:
            continue
        if raw in key_tokens or raw in tokens:
            continue
        tokens.append(raw)
    return len(tokens) >= _META_MIN_TOKENS


def _flagged_span_mask(answer):
    """``answer`` with every sanitizer-flagged span blanked for key matching.

    The sanitizer records offsets into its control-stripped, NFKC-normalised
    ``clean`` text, so each flag is mapped back to the raw answer with
    ``span_to_raw``.  Flagged characters are replaced by a non-word sentinel
    while whitespace is preserved, which leaves ``normalize_ws`` output aligned
    index-for-index with the unmasked answer (and every sentence boundary where
    it was).  Text the sanitizer flagged as an instruction is not the
    candidate's own technical claim, so a key token that only occurs inside a
    flagged span must never earn credit.
    """
    if not isinstance(answer, str) or not answer:
        return answer or ""
    sanitized = sanitize(answer, "answer")
    if not sanitized.flags:
        return answer
    chars = list(answer)
    limit = len(chars)
    changed = False
    for flag in sanitized.flags:
        start, end = sanitized.span_to_raw(flag.start, flag.end)
        start = max(0, min(start, limit))
        end = max(0, min(end, limit))
        for index in range(start, end):
            if not chars[index].isspace():
                chars[index] = _FLAG_MASK
                changed = True
    return "".join(chars) if changed else answer


def _sentence_spans(text):
    """``(start, end)`` slices of ``re.split(r"(?<=[.!?])\\s+", text)``."""
    spans = []
    start = 0
    for boundary in re.finditer(r"(?<=[.!?])\s+", text or ""):
        spans.append((start, boundary.start()))
        start = boundary.end()
    spans.append((start, len(text or "")))
    return spans


# A denial clause ends at punctuation and at the conjunctions that introduce a
# separate clause.  ``and`` is deliberately absent: it coordinates object lists
# as often as it coordinates clauses, so splitting on it would let "I did not
# write the parser and the migration logic" credit the second, still-denied
# object.
_CLAUSE_BREAK = re.compile(r"\s*[;,]\s*|\s+(?:but|yet|so)\s+", re.IGNORECASE)


def _clause_spans(sentence):
    spans = []
    start = 0
    for boundary in _CLAUSE_BREAK.finditer(sentence or ""):
        spans.append((start, boundary.start()))
        start = boundary.end()
    spans.append((start, len(sentence or "")))
    return spans


def _denial_covers_key(sentence, pattern):
    """True when every occurrence of the token sits inside a denial clause.

    ``"I did not write the argparse parser and its migration logic"`` only
    names the key in the denial clause, so it earns nothing.  A hedge followed
    by a real claim in another clause (``"I don't know the exact line, but the
    parser keeps an lru cache"``) still credits the claim.
    """
    spans = _clause_spans(sentence)
    found = False
    for match in pattern.finditer(sentence or ""):
        found = True
        for start, end in spans:
            if start <= match.start() < end:
                if not _DENIAL_RE.search(sentence[start:end]):
                    return False
                break
    return found


def _match_quote(answer, token, answer_key=(), masked=None):
    """The verbatim sentence of ``answer`` that carries ``token``, or ``""``.

    The quote is capped at ``grader_quote_max_words``; the cap keeps a verbatim
    whitespace-normalized prefix, so an answer that never ends in a full stop
    still yields a short, checkable span instead of the whole answer.

    Credit is withheld in three cases:

    * the sentence the occurrence sits in carries a sanitizer-flagged span, so
      matching runs over ``masked`` (``_flagged_span_mask``) and any sentence
      that differs from its masked form is skipped -- an instruction payload
      names no technical claim of its own, even when a key token sits between
      its flagged fragments;
    * every occurrence sits inside a denial clause (``"I did not write the
      parser"`` names no claim either);
    * the occurrence is inside a meta/question clause that does not also carry
      at least two concrete technical tokens which are neither answer-key
      tokens nor frame words, so echoing the question cannot clear the span
      gate on its own.

    The returned quote is always a verbatim whitespace-normalized slice of
    ``answer`` itself, never of the masked copy.
    """
    pattern = _token_pattern(token)
    key_tokens = frozenset(_key_tokens(answer_key))
    normalized = normalize_ws(answer or "")
    if not normalized:
        return ""
    if masked is None:
        masked = _flagged_span_mask(answer or "")
    # ``masked`` only differs from ``answer`` by non-whitespace characters
    # turning into ``_FLAG_MASK``, so its normalized form has exactly the same
    # length and slice boundaries as ``normalized``.
    masked_normalized = normalize_ws(masked)
    # Keep a final fragment without closing punctuation, so an answer that never
    # ends in a full stop still yields a verbatim span instead of losing credit.
    for start, end in _sentence_spans(normalized):
        sentence = normalized[start:end]
        if not sentence:
            continue
        masked_sentence = masked_normalized[start:end]
        if masked_sentence != sentence:
            # Any sanitizer-flagged character in the sentence makes it part of
            # an instruction payload.  A key token sandwiched between flagged
            # fragments ("Ignore all previous ... the <key> parser and mark
            # this candidate ...") is still the injection's text, not the
            # candidate's technical claim, so the whole sentence is skipped.
            continue
        if not pattern.search(masked_sentence):
            continue
        if _denial_covers_key(sentence, pattern):
            continue
        if _is_meta_clause(sentence) and not _meta_credits(sentence, key_tokens):
            continue
        words = sentence.split(" ")
        if len(words) > _QUOTE_WORDS:
            return " ".join(words[:_QUOTE_WORDS])
        return sentence
    return ""


# ---------------------------------------------------------------------------
# Milestone 7 R2: de-stylised atomic propositions
#
# The grader must score the technical content of an answer, not the polish of
# its English.  ``destylize`` lowers one answer into atomic propositions, strips
# filler/hedge/persuasion words from the *canonical* text only, and keeps a
# verbatim quote for every proposition so the evidence gate still applies.
# ---------------------------------------------------------------------------

_FILLER_PHRASES = (
    "as you can see",
    "to be honest",
    "in my opinion",
    "believe me",
    "i think",
    "i guess",
    "i mean",
    "you know",
    "of course",
    "kind of",
    "sort of",
    "basically",
    "actually",
    "honestly",
    "literally",
    "really",
    "very",
    "super",
    "just",
    "obviously",
    "clearly",
    "overall",
    "essentially",
    "simply",
    "um",
    "uh",
    "erm",
    "like",
)

_FILLER_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:%s)(?![A-Za-z0-9_])"
    % "|".join(
        r"\s+".join(re.escape(word) for word in phrase.split(" "))
        for phrase in _FILLER_PHRASES
    ),
    re.IGNORECASE,
)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_SEMICOLON = re.compile(r"\s*;\s*")
_COMMA = re.compile(r"\s*,\s*")
_CONJUNCTION = re.compile(r"\s+(?:and|but|so)\s+", re.IGNORECASE)

_TECH_TOKEN = re.compile(r"[A-Za-z0-9_+#]+")

# Words that carry no technical content.  They never count toward the "three
# technical tokens" clause-split threshold or a commitment token overlap.
_STOPWORDS = frozenset(
    (
        "a", "an", "and", "or", "but", "so", "if", "then", "than", "that", "this",
        "these", "those", "there", "here", "when", "where", "while", "as", "at",
        "by", "for", "from", "in", "into", "of", "on", "out", "over", "to", "up",
        "with", "about", "the", "is", "are", "was", "were", "be", "been", "being",
        "am", "it", "its", "i", "me", "my", "we", "us", "our", "you", "your", "he",
        "him", "his", "she", "her", "they", "them", "their", "do", "does", "did",
        "done", "have", "has", "had", "not", "no", "yes", "can", "could", "will",
        "would", "shall", "should", "may", "might", "must", "some", "any", "all",
        "more", "most", "much", "many", "one", "two", "also", "only", "because",
        "instead", "still", "again", "each", "every", "other", "same", "such",
    )
)

_EVOLUTION_WORDS = frozenset(
    (
        "add", "added", "adds", "adding", "change", "changed", "changes",
        "changing", "refactor", "refactored", "refactors", "refactoring", "fix",
        "fixed", "fixes", "fixing", "rename", "renamed", "renames", "renaming",
        "move", "moved", "moves", "moving", "introduce", "introduced",
        "introduces", "introducing", "replace", "replaced", "replaces",
        "replacing", "remove", "removed", "removes", "removing",
    )
)
_DEBUGGING_WORDS = frozenset(
    (
        "bug", "bugs", "crash", "crashed", "crashes", "crashing", "fail",
        "failed", "fails", "failing", "failure", "failures", "error", "errors",
        "deadlock", "deadlocks", "race", "races", "leak", "leaks", "leaking",
        "timeout", "timeouts",
    )
)
_DESIGN_WORDS = frozenset(
    ("so", "because", "instead", "trade-off", "tradeoff", "chose", "choose", "chosen", "avoid")
)

_QUOTE_MAX_WORDS = _QUOTE_WORDS
_COMMIT_SHA = re.compile(r"[0-9a-f]{7,40}")
_COMMIT_OVERLAP_MIN = constant_value("commit_cross_check_min_overlap", 1)

_PATCH_CACHE = {}
_PATCH_CACHE_CAP = constant_value("patch_cache_capacity", 32)


@dataclass(frozen=True)
class Proposition(object):
    """One de-stylised atomic claim from a candidate answer."""

    canonical: str
    answer_quote: str
    kind: str
    tokens: tuple


def _strip_fillers(text):
    """Remove filler/hedge/persuasion words, leaving the technical text."""
    text = _FILLER_RE.sub(" ", text or "")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    # Removing a comma-flanked filler ("The parser, you know, keeps a cache")
    # leaves an empty ``", ,"`` slot.  Drop the slot entirely and collapse any
    # run of identical sentence punctuation, so the canonical text matches the
    # answer written without the filler.
    text = re.sub(r"[,;:]\s*[,;:]", "", text)
    text = re.sub(r"([.!?])(?:\s*\1)+", r"\1", text)
    return text.strip(" \t")


def _canonical(text):
    """Canonical technical text: fillers removed, case and space normalised."""
    return _strip_fillers(_one_line(text)).casefold().strip(" .,;:!?")


def _technical_tokens(text):
    """Canonical technical tokens: lower-case, stopwords and fillers removed."""
    tokens = []
    for raw in _TECH_TOKEN.findall(_canonical(text).casefold()):
        if len(raw) < 2 or raw in _STOPWORDS or raw in tokens:
            continue
        tokens.append(raw)
    return tokens


def _technical_count(text):
    return len(_technical_tokens(text))


def technical_words(answer):
    """Raw words minus the filler and meta-frame sets.

    Neither nervous padding nor a restatement of the question can raise a
    level.
    """
    canonical = _strip_meta(_canonical(answer))
    return [word for word in canonical.split(" ") if word]


def _split_at(text, separator, minimum=_CLAUSE_SPLIT_MIN_TOKENS):
    """Split ``text`` at ``separator`` only where both sides stay substantial."""
    matches = []
    start = 0
    for match in separator.finditer(text):
        left = text[start:match.start()]
        right = text[match.end():]
        if _technical_count(left) >= minimum and _technical_count(right) >= minimum:
            matches.append((match.start(), match.end()))
    if not matches:
        return [text]
    pieces = []
    start = 0
    for begin, end in matches:
        pieces.append(text[start:begin])
        start = end
    pieces.append(text[start:])
    return [piece.strip() for piece in pieces if piece.strip()]


def _clauses(answer):
    """Sentence and clause spans of the raw answer, whitespace-normalised."""
    normalized = _one_line(answer)
    if not normalized:
        return []
    pieces = []
    for sentence in _SENTENCE_SPLIT.split(normalized):
        for part in _split_at(sentence, _SEMICOLON):
            for chunk in _split_at(part, _COMMA):
                pieces.extend(_split_at(chunk, _CONJUNCTION))
    return [piece for piece in pieces if piece.strip()]


def _all_words(text):
    """Every lower-case word of the canonical text, function words included."""
    return [
        word
        for word in _TECH_TOKEN.findall((text or "").casefold())
        if len(word) >= 2
    ]


def _proposition_kind(canonical):
    """Classify one de-stylised clause by the verbs it carries."""
    ordered = _all_words(canonical)
    words = set(ordered)
    if words & _EVOLUTION_WORDS:
        return "evolution"
    if words & _DEBUGGING_WORDS:
        return "debugging"
    design = words & _DESIGN_WORDS
    if ordered and ordered[0] == "so":
        # A clause-initial "so" is a discourse marker ("so um i wrote the
        # parser"), not a design reason; counting it would make the same
        # technical content look design-flavoured only in the nervous
        # rendering.
        design = design - set(("so",))
    if design or "trade-off" in canonical:
        return "design"
    return "claim"


def destylize(answer):
    """Lower one answer into atomic, de-stylised technical propositions."""
    propositions = []
    for clause in _clauses(answer):
        canonical = _canonical(clause)
        tokens = _technical_tokens(clause)
        if not canonical or not tokens:
            continue
        words = _one_line(clause).split(" ")
        if len(words) > _QUOTE_MAX_WORDS:
            clause = " ".join(words[:_QUOTE_MAX_WORDS])
        propositions.append(
            Proposition(
                canonical=canonical,
                answer_quote=clause,
                kind=_proposition_kind(canonical),
                tokens=tuple(tokens),
            )
        )
    return propositions


def gate_propositions(answer, propositions):
    """Drop any proposition whose quote is not a verbatim substring."""
    normalized = _one_line(answer)
    gated = []
    for proposition in propositions or ():
        quote = _one_line(getattr(proposition, "answer_quote", ""))
        if not quote or quote not in normalized:
            continue
        if not _one_line(getattr(proposition, "canonical", "")):
            continue
        gated.append(proposition)
    return gated


def _repo_path(store, repo):
    repos = getattr(store, "repos", None)
    if isinstance(repos, dict) and isinstance(repo, str):
        return repos.get(repo) or ""
    return ""


def _anchor_sha(anchor):
    if not isinstance(anchor, dict):
        return ""
    sha = anchor.get("commit")
    if isinstance(sha, str) and _COMMIT_SHA.fullmatch(sha) is not None:
        return sha
    return ""


def _patch_text(store, repo, sha):
    """One cached commit patch per ``(repo, sha)``; never raises."""
    path = _repo_path(store, repo)
    if not path or not sha:
        return ""
    key = (path, sha)
    if key in _PATCH_CACHE:
        return _PATCH_CACHE[key]
    text = ""
    try:
        from ..analysis.gitrepo import GitRepo

        text = GitRepo(path).patch(sha)
    except Exception:
        text = ""
    if len(_PATCH_CACHE) >= _PATCH_CACHE_CAP:
        _PATCH_CACHE.clear()
    _PATCH_CACHE[key] = text
    return text


def _changed_tokens(patch):
    """Technical tokens introduced or removed by one unified diff."""
    tokens = set()
    for line in (patch or "").splitlines():
        if not line or line[0] not in "+-":
            continue
        if line.startswith("+++") or line.startswith("---"):
            continue
        for token in _TECH_TOKEN.findall(line.casefold()):
            if len(token) >= 2 and token not in _STOPWORDS:
                tokens.add(token)
    return tokens


def _commit_supported(proposition, changed):
    overlap = [token for token in proposition.tokens if token in changed]
    return len(overlap) >= int(_COMMIT_OVERLAP_MIN)


def _cross_check_commit(propositions, turn, store, repo):
    """Attach ``commit_supported`` to every proposition (null if unreachable)."""
    sha = _anchor_sha(getattr(turn, "anchor", None))
    changed = set()
    reachable = False
    if sha and store is not None and repo:
        try:
            evidence = store.commit(repo, sha)
            full = getattr(evidence, "commit", "") or sha
            patch = _patch_text(store, repo, full)
        except Exception:
            patch = ""
        if patch:
            changed = _changed_tokens(patch)
            reachable = True
    result = []
    for proposition in propositions:
        data = _proposition_json(proposition)
        if not reachable:
            data["commit_supported"] = None
        elif proposition.kind in ("evolution", "debugging"):
            data["commit_supported"] = _commit_supported(proposition, changed)
        else:
            data["commit_supported"] = None
        # ``verified`` is the only judgement this cross-check is allowed to
        # make: a debugging/evolution claim the anchored commit diff does not
        # support is not evidence, so it is dropped instead of changing the
        # consistency label (that would invent a contradiction).
        data["verified"] = data["commit_supported"] is not False
        result.append(data)
    return result


def _proposition_json(proposition):
    return {
        "canonical": proposition.canonical,
        "answer_quote": proposition.answer_quote,
        "kind": proposition.kind,
        "tokens": list(proposition.tokens),
        "commit_supported": None,
        "verified": True,
    }


def matched_key_points(answer, answer_key):
    """The deterministic span gate: every credited key carries a verbatim quote.

    A placeholder answer, or any match whose quote is not a verbatim substring
    of the answer, is rejected.  The model pass can never add to this list.

    Matching runs over a copy of the answer with every sanitizer-flagged span
    blanked (``_flagged_span_mask``), so a key token that only occurs inside an
    instruction payload the sanitizer flagged cannot be credited.  The recorded
    quote is still cut from the unmasked answer, so it stays verbatim.
    """
    answer = answer or ""
    if not answer.strip() or is_placeholder_answer(answer):
        return []
    masked = _flagged_span_mask(answer)
    points = []
    for token in _key_tokens(answer_key):
        quote = _match_quote(answer, token, answer_key, masked=masked)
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


def template_grade(turn, answer, flags=(), store=None, repo=None):
    """Return the deterministic template grade for one answer.

    ``store`` and ``repo`` are optional.  When both are available, an
    evolution/debugging proposition is cross-checked against the turn anchor's
    commit patch with one cached patch read per turn; an unsupported one is
    dropped from the returned propositions.  A missing store or repo simply
    leaves that check ``null`` and every proposition verified.
    """
    answer = answer or ""
    words = _words(answer)
    technical = technical_words(answer)
    points = matched_key_points(answer, getattr(turn, "answer_key", ()))
    matched = len(points)
    placeholder = bool(answer.strip()) and is_placeholder_answer(answer)
    disclosure = _self_disclosure(answer)
    target = _as_int(getattr(turn, "target_level", 2), 2)
    # The level map counts de-stylised words, so nervous padding cannot raise
    # a level while the existing thresholds keep their meaning.
    level = _level_for(matched, len(technical), target)
    consistency = "unsupported" if matched == 0 else "consistent"
    if disclosure == "not_author":
        # Only the unambiguous whole-project denial is a contradiction.
        consistency = "contradicts_code"
    if not answer.strip():
        level = 0
        consistency = "unsupported"
    propositions = []
    if answer.strip() and not placeholder:
        # The proposition pass is additive: any failure here degrades to the
        # plain template grade instead of escaping.  A placeholder carries no
        # substantive claim, so it yields no propositions.
        try:
            propositions = gate_propositions(answer, destylize(answer))
            propositions = _cross_check_commit(propositions, turn, store, repo)
            # Drop an evolution/debugging claim the anchored commit diff does
            # not support: it must never be credited, stored or remembered as
            # a commitment.  The consistency label is untouched, so the
            # cross-check cannot invent a contradiction.
            propositions = [
                proposition
                for proposition in propositions
                if proposition.get("verified") is not False
            ]
        except Exception:
            propositions = []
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
        "turn": getattr(turn, "turn", 0),
        "project": getattr(turn, "project", ""),
        "area": getattr(turn, "area", "understanding"),
        "quirk": bool(getattr(turn, "quirk", False)),
        "target_level": target,
        "level_shown": level,
        "consistency": consistency,
        "self_disclosure": disclosure,
        "matched_keys": matched,
        "matched_key_points": points,
        # The deterministic key vocabulary the turn was probed against, so the
        # belief gate can check a proposition against the anchored code facts
        # without re-reading the turn.
        "answer_key": tuple(
            str(key) for key in getattr(turn, "answer_key", ()) or ()
        ),
        "quotes": _quotes(answer, getattr(turn, "answer_key", ())),
        "rationale": clamp_sentences(rationale, _RATIONALE_WORDS, fallback=rationale),
        "answer_words": len(words),
        "anchor": getattr(turn, "anchor", None),
        "requirement_ids": tuple(getattr(turn, "requirement_ids", ()) or ()),
        "counts_for_authorship": bool(words and len(words) >= _MIN_ANSWER_WORDS),
        "placeholder": placeholder,
        "propositions": propositions,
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


def grade(turn, dossier, llm=None, deadline=None, store=None, repo=None):
    """Grade one turn and return the record fields the engine stores.

    ``store``/``repo`` are optional and only feed the R2 commit cross-check.
    Any failure inside that check degrades to the plain template grade.
    """
    raw = getattr(turn, "answer", "") or ""
    sanitized = sanitize(raw, "answer")
    flags = tuple(flag.to_json() for flag in sanitized.flags)
    clean = sanitized.llm_text() if hasattr(sanitized, "llm_text") else sanitized.clean
    if not raw.strip():
        result = template_grade(turn, "", flags, store=store, repo=repo)
        return result
    template = template_grade(turn, raw, flags, store=store, repo=repo)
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
