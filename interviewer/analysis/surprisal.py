"""Deterministic code-surprisal probing (Milestone 7 R1).

The module answers one question: which committed spans are written in a way
that is unusual for the rest of the repository?  Two scoring modes exist:

``structural``
    Pure lexical/AST rarity.  Identifier IDF, rare constructs (bare handlers,
    unbounded loops, bitwise operators, magic constants, ...) normalised by
    ``log1p(tokens)``.  No model, no network, no wall clock: two runs rank the
    same spans identically.

``llama``
    The structural ranking proposes the candidate spans; the already loaded
    local model scores them with :func:`llama_span_surprisal`.  The model is
    only ever used as a scoring function, never re-created, so no extra VRAM
    is allocated.  Any failure degrades to the structural score.

Nothing here decides a reply on its own: :func:`format_probe` returns a plain
dict the question bank turns into an anchored candidate.
"""

import math
import re
from dataclasses import dataclass

from ..heuristics import constant_value

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.])")

_IDENTIFIER_WEIGHT = float(constant_value("surprisal_identifier_weight", 1.0))
_NESTED_IF_WEIGHT = float(constant_value("surprisal_nested_if_weight", 0.5))
_BARE_EXCEPT_WEIGHT = float(constant_value("surprisal_bare_except_weight", 1.5))
_WHILE_TRUE_WEIGHT = float(constant_value("surprisal_while_true_weight", 1.0))
_RETRY_WEIGHT = float(constant_value("surprisal_retry_weight", 1.0))
_BITWISE_WEIGHT = float(constant_value("surprisal_bitwise_weight", 0.5))
_REGEX_WEIGHT = float(constant_value("surprisal_regex_weight", 1.0))
_MAGIC_NUMBER_WEIGHT = float(constant_value("surprisal_magic_number_weight", 0.4))
_EARLY_RETURN_WEIGHT = float(constant_value("surprisal_early_return_weight", 0.75))
_NESTED_BREAK_WEIGHT = float(constant_value("surprisal_nested_break_weight", 0.6))

_CORE_KINDS = ("function", "method", "class")
_SPAN_TOKEN_CAP = int(constant_value("surprisal_span_token_cap", 64))
_NAMED_SPAN_WEIGHT = float(constant_value("surprisal_named_span_weight", 0.25))
# Characters that make a neighbouring ``<``/``>``/``=`` part of a longer
# operator token (``<<``, ``>>``, ``->``, ``=>``, ``<=``, ``>=`` ...), so a
# mutation must never fire inside them.
_OPERATOR_CHARS = frozenset("<>=-!+*&|^")

_KEYWORDS = frozenset(
    (
        "abstract", "and", "as", "assert", "async", "await", "auto", "break",
        "case", "catch", "class", "const", "constexpr", "continue", "def",
        "default", "del", "delete", "do", "elif", "else", "enum", "except",
        "explicit", "export", "extends", "extern", "false", "final", "finally",
        "float", "for", "from", "function", "global", "goto", "if", "implements",
        "import", "in", "inline", "instanceof", "int", "interface", "is",
        "lambda", "let", "long", "namespace", "new", "none", "nonlocal", "not",
        "null", "operator", "or", "package", "pass", "private", "protected",
        "public", "raise", "return", "short", "signed", "static", "struct",
        "super", "switch", "synchronized", "template", "this", "throw", "throws",
        "true", "try", "typedef", "typeof", "union", "unsigned", "using",
        "var", "virtual", "void", "volatile", "while", "with", "yield",
    )
)

_BUILTINS = frozenset(
    (
        "abs", "all", "any", "append", "array", "bool", "byte", "bytes",
        "callable", "char", "chrome", "compile", "console", "dict", "dir",
        "document", "elif", "enumerate", "eval", "exec", "filter", "format",
        "frozenset", "getattr", "globals", "hasattr", "hash", "help", "hex",
        "id", "input", "int", "isinstance", "issubclass", "iter", "json",
        "keys", "len", "list", "locals", "log", "map", "max", "min", "next",
        "object", "oct", "open", "ord", "pow", "print", "range", "repr",
        "reversed", "round", "self", "set", "setattr", "slice", "sorted",
        "str", "sum", "super", "throw", "tuple", "type", "values", "window",
        "zip",
    )
)

_CONDITIONAL = re.compile(r"^(?:if|elif|else\s+if)\b")
_LOOP = re.compile(r"^(?:for|while|foreach)\b")
_BARE_HANDLER = re.compile(
    r"\bexcept\s*(?:Exception|BaseException|:|,)"
    r"|\bcatch\s*\(\s*(?:Exception|Throwable|Error|\w+)?\s*\)"
)
_WHILE_TRUE = re.compile(r"\bwhile\s*\(?\s*(?:True|true|1)\s*\)?\s*[:{]")
_RETRY = re.compile(r"\b(?:retry|backoff|sleep)\s*\(|\btime\.sleep\b")
_BITWISE = re.compile(r"(?<![&|])(?:&)(?![&=])|(?<![&|])(?:\|)(?![|=])|(?<![\^])(?:\^)(?!=)")
_REGEX = re.compile(r"\b(?:re|regex|regexp)\.(?:compile|match|search|findall|sub)\b|(?<![/\w])/[^/\n]{2,}/[gimsuy]*")
_MUTATIONS = (
    ("<=", "<"),
    (">=", ">"),
    ("==", "!="),
    ("!=", "=="),
    ("<", "<="),
    (">", ">="),
    (" and ", " or "),
    (" or ", " and "),
    ("True", "False"),
    ("not ", ""),
    ("+ 1", "+ 2"),
    ("- 1", "- 2"),
    ("0", "1"),
    ("1", "2"),
    ("return True", "return False"),
    ("continue", "pass"),
)


@dataclass(frozen=True)
class SurprisalSpan(object):
    """One scored committed span."""

    path: str
    name: str
    start_line: int
    end_line: int
    score: float
    mode: str
    tokens: tuple


def _strip_comments_and_strings(text):
    """Return ``text`` with string literals and comments blanked out.

    The score must depend only on the code structure, so a long prose string or
    a commented-out block can never make a function look unusual.  Newlines are
    preserved so line numbers computed on the stripped text stay aligned.
    """
    source = text or ""
    length = len(source)
    result = []
    index = 0
    while index < length:
        character = source[index]
        following = source[index + 1] if index + 1 < length else ""
        if character == "#":
            while index < length and source[index] != "\n":
                index += 1
            continue
        if character == "/" and following == "/":
            while index < length and source[index] != "\n":
                index += 1
            continue
        if character == "/" and following == "*":
            index += 2
            while index + 1 < length and not (
                source[index] == "*" and source[index + 1] == "/"
            ):
                index += 1
            index += 2 if index + 1 < length else 1
            result.append(" ")
            continue
        if character in ("'", '"', "`"):
            triple = source[index : index + 3]
            if triple in ('"""', "'''"):
                index += 3
                while index + 2 < length and source[index : index + 3] != triple:
                    index += 1
                index = min(length, index + 3)
            else:
                index += 1
                while index < length:
                    current = source[index]
                    if current == "\\":
                        index += 2
                        continue
                    if current == character:
                        index += 1
                        break
                    index += 1
            result.append(" ")
            continue
        result.append(character)
        index += 1
    return "".join(result)


def _informative(token):
    if len(token) < 2:
        return False
    lowered = token.lower()
    return lowered not in _KEYWORDS and lowered not in _BUILTINS


def _identifiers(code):
    return [token for token in _IDENTIFIER.findall(code or "") if _informative(token)]


def _identifier_rarity(tokens, corpus_idf=None):
    counts = {}
    total = 0
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
        total += 1
    if total == 0:
        return 0.0
    score = 0.0
    for token in sorted(counts):
        if corpus_idf is not None and token in corpus_idf:
            try:
                score += float(corpus_idf[token])
            except (TypeError, ValueError):
                score += 0.0
            continue
        frequency = counts[token] / float(total)
        score += -math.log(frequency, 2.0)
    return score


def _nested_conditional_depth(code):
    """Approximate indentation-based conditional nesting depth."""
    stack = []
    maximum = 0
    for raw in (code or "").split("\n"):
        stripped = raw.strip()
        if not stripped:
            continue
        indent = len(raw) - len(raw.lstrip())
        while stack and indent <= stack[-1]:
            stack.pop()
        if _CONDITIONAL.match(stripped):
            stack.append(indent)
            maximum = max(maximum, len(stack))
    return maximum


def _loop_edges(lines):
    """Count early returns in loops and continue/break in nested loops."""
    early_returns = 0
    nested_breaks = 0
    loop_indents = []
    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue
        indent = len(raw) - len(raw.lstrip())
        while loop_indents and indent <= loop_indents[-1]:
            loop_indents.pop()
        if _LOOP.match(stripped):
            loop_indents.append(indent)
            continue
        if loop_indents and stripped.startswith("return"):
            if indent > loop_indents[-1]:
                early_returns += 1
            continue
        if stripped.startswith(("continue", "break")) and len(loop_indents) >= 2:
            nested_breaks += 1
    return early_returns, nested_breaks


def _magic_numbers(code):
    total = 0
    for match in _NUMBER.finditer(code or ""):
        value = match.group(1)
        if value in ("0", "1"):
            continue
        total += 1
    return total


def _construct_weight(code):
    lines = (code or "").split("\n")
    score = 0.0
    score += _NESTED_IF_WEIGHT * _nested_conditional_depth(code)
    score += _BARE_EXCEPT_WEIGHT * len(_BARE_HANDLER.findall(code or ""))
    score += _WHILE_TRUE_WEIGHT * len(_WHILE_TRUE.findall(code or ""))
    score += _RETRY_WEIGHT * len(_RETRY.findall(code or ""))
    score += _BITWISE_WEIGHT * len(_BITWISE.findall(code or ""))
    score += _REGEX_WEIGHT * len(_REGEX.findall(code or ""))
    score += _MAGIC_NUMBER_WEIGHT * _magic_numbers(code)
    early_returns, nested_breaks = _loop_edges(lines)
    score += _EARLY_RETURN_WEIGHT * early_returns
    score += _NESTED_BREAK_WEIGHT * nested_breaks
    return score


def score_structural(text, *, corpus_idf=None, name=""):
    """Deterministic structural rarity of one span, rounded to 6 decimals."""
    code = _strip_comments_and_strings(text)
    tokens = _identifiers(code)
    rarity = _IDENTIFIER_WEIGHT * _identifier_rarity(tokens, corpus_idf)
    constructs = _construct_weight(code)
    if name:
        # A meaningful AST name is one more piece of structure to explain.
        constructs += _NAMED_SPAN_WEIGHT
    return round((rarity + constructs) / math.log1p(max(1, len(tokens))), 6)


def _span_text(text, start_line, end_line):
    lines = (text or "").splitlines()
    first = max(1, int(start_line))
    last = max(first, int(end_line))
    return "\n".join(lines[first - 1 : last])


def rank_spans(index, code_reader, *, limit=None, corpus_idf=None, repo=None):
    """Rank the core AST spans of one project by structural surprisal.

    Only ``function``/``method``/``class`` symbols are considered, demoted
    paths (demos, docs, tests, generated files) are skipped, and the sort key is
    total so two runs return the same list.  ``repo`` names the repository for
    ``code_reader(repo, path)``; the index field is used when it is empty.
    """
    if index is None or code_reader is None:
        return []
    from .centrality import is_demoted

    repo_name = repo if repo is not None else (getattr(index, "repo", "") or "")
    texts = {}
    spans = []
    for symbol in getattr(index, "symbols", ()) or ():
        kind = getattr(symbol, "kind", "")
        if kind not in _CORE_KINDS:
            continue
        path = getattr(symbol, "path", "")
        if not path or is_demoted(path):
            continue
        if path not in texts:
            try:
                value = code_reader(repo_name, path)
            except Exception:
                value = ""
            texts[path] = value if isinstance(value, str) else ""
        text = texts[path]
        if not text:
            continue
        start = int(getattr(symbol, "start_line", 0) or 0)
        end = int(getattr(symbol, "end_line", 0) or 0)
        if start < 1 or end < start:
            continue
        span_text = _span_text(text, start, end)
        if not span_text.strip():
            continue
        name = getattr(symbol, "name", "") or ""
        score = score_structural(span_text, corpus_idf=corpus_idf, name=name)
        tokens = tuple(sorted(set(_identifiers(_strip_comments_and_strings(span_text)))))
        spans.append(
            SurprisalSpan(
                path=path,
                name=name,
                start_line=start,
                end_line=end,
                score=score,
                mode="structural",
                tokens=tokens[:_SPAN_TOKEN_CAP],
            )
        )
    spans.sort(
        key=lambda span: (-span.score, span.path, span.start_line, span.name)
    )
    if limit is not None:
        spans = spans[: max(0, int(limit))]
    return spans


def _is_matrix(value):
    if value is None:
        return False
    try:
        if len(value) == 0:
            return False
        first = value[0]
    except (TypeError, KeyError):
        return False
    if isinstance(first, (str, bytes)):
        return False
    return hasattr(first, "__len__") and not isinstance(first, (int, float))


def _stable_surprisal(row, next_token):
    """``-log P(next | row)`` with a numerically stable softmax, capped."""
    try:
        total_tokens = len(row)
        target = int(next_token)
        if total_tokens == 0 or target < 0 or target >= total_tokens:
            return 0.0
        top = max(float(value) for value in row)
        denominator = 0.0
        for value in row:
            denominator += math.exp(float(value) - top)
        if denominator <= 0.0:
            return 30.0
        probability = math.exp(float(row[target]) - top) / denominator
        if probability <= 1e-30:
            return 30.0
        return max(0.0, min(30.0, -math.log(probability)))
    except Exception:
        return 0.0


def token_surprisal(token_ids, logits_fn, *, max_tokens=None):
    """Per-token surprisal for ``token_ids`` under ``logits_fn``.

    ``logits_fn(prefix_tokens)`` returns one per-vocabulary row for the next
    token, or a ``[position][vocabulary]`` matrix.  The function is the fake
    logits injection point for tests: it never imports ``llama_cpp``.
    """
    ids = [int(token) for token in token_ids or ()]
    if len(ids) < 2:
        return []
    cap = len(ids) - 1 if max_tokens is None else min(len(ids) - 1, int(max_tokens))
    values = []
    for position in range(cap):
        prefix = tuple(ids[: position + 1])
        row = logits_fn(prefix)
        if row is None:
            break
        if _is_matrix(row):
            index = min(position, len(row) - 1)
            row = row[index]
        values.append(round(_stable_surprisal(row, ids[position + 1]), 6))
    return values


def _usable_row(row):
    """True when ``row`` is a finite, non-uniform logits row.

    An all-zero row is a uniform distribution: scoring it would invent a
    surprisal value for every token, so the caller keeps the structural score.
    """
    if row is None:
        return False
    try:
        values = [float(value) for value in row]
    except (TypeError, ValueError):
        return False
    if not values:
        return False
    for value in values:
        if not math.isfinite(value):
            return False
    return any(value != 0.0 for value in values)


def _last_token_row(model, rows):
    """The logits row for the last evaluated token of one model.

    ``n_tokens - 1`` is the row llama.cpp fills for the next-token prediction.
    A model that does not expose ``n_tokens`` falls back to the last row with
    values, and finally to row 0 so the selection is always defined.
    """
    if not _is_matrix(rows):
        return rows
    try:
        total = int(getattr(model, "n_tokens", 0) or 0)
    except (TypeError, ValueError):
        total = 0
    if 1 <= total <= len(rows):
        return rows[total - 1]
    for index in range(len(rows) - 1, -1, -1):
        row = rows[index]
        try:
            if len(row):
                return row
        except TypeError:
            continue
    return rows[0]


def _model_rows(model):
    for attribute in ("scores", "_scores", "logits", "_logits"):
        rows = getattr(model, attribute, None)
        if rows is not None:
            return _last_token_row(model, rows)
    context = getattr(model, "_ctx", None)
    getter = getattr(context, "get_logits", None)
    if callable(getter):
        try:
            rows = getter()
        except Exception:
            return None
        return _last_token_row(model, rows)
    return None


def llama_span_surprisal(model, text, *, deadline=None, max_tokens=None):
    """Score one span with the already loaded local model.

    No model is created and no context is allocated: the caller's model object
    is used in place.  Every attribute access is guarded and any failure returns
    an empty list so the caller falls back to the structural score.
    """
    if model is None or not (text or "").strip():
        return []
    if deadline is not None and deadline.expired():
        return []
    try:
        tokenize = getattr(model, "tokenize", None)
        if not callable(tokenize):
            return []
        try:
            ids = tokenize(text.encode("utf-8"), add_bos=False)
        except TypeError:
            try:
                ids = tokenize(text.encode("utf-8"))
            except TypeError:
                ids = tokenize(text)
        ids = [int(token) for token in ids or ()]
    except Exception:
        return []
    if len(ids) < 2:
        return []

    def logits_fn(prefix):
        if deadline is not None and deadline.expired():
            return None
        reset = getattr(model, "reset", None)
        if callable(reset):
            try:
                reset()
            except Exception:
                pass
        evaluate = getattr(model, "eval", None)
        if not callable(evaluate):
            return None
        try:
            evaluate(list(prefix))
        except Exception:
            return None
        row = _model_rows(model)
        if not _usable_row(row):
            # An all-zero or non-finite row is a uniform distribution: the
            # caller must keep the structural score instead of this one.
            raise ValueError("unusable logits row")
        return row

    try:
        return token_surprisal(ids, logits_fn, max_tokens=max_tokens)
    except Exception:
        return []


def _occurrence(text, token):
    """First whole-word occurrence of ``token``, or ``-1``.

    Numeric and identifier tokens must stand alone so the ``0`` -> ``1``
    counterfactual never fires inside ``10`` or ``range0``.
    """
    if not token:
        return -1
    operator = all(character in _OPERATOR_CHARS for character in token)
    start = text.find(token)
    while start != -1:
        before = text[start - 1] if start > 0 else ""
        after = text[start + len(token)] if start + len(token) < len(text) else ""
        if token[0].isalnum() or token[0] == "_":
            before_ok = not (before.isalnum() or before == "_")
        else:
            before_ok = True
        if token[-1].isalnum() or token[-1] == "_":
            after_ok = not (after.isalnum() or after == "_")
        else:
            after_ok = True
        if operator and (before in _OPERATOR_CHARS or after in _OPERATOR_CHARS):
            # ``<`` inside ``<<``/``<=``/``->`` is not a standalone operator, so
            # no counterfactual may be built for it.
            before_ok = after_ok = False
        if before_ok and after_ok:
            return start
        start = text.find(token, start + 1)
    return -1


def _mutation_for(span_text, start_line):
    for before, after in _MUTATIONS:
        index = _occurrence(span_text, before)
        if index < 0:
            continue
        line = int(start_line) + span_text.count("\n", 0, index)
        return {"before": before, "after": after, "line": line}
    return None


def format_probe(span, span_text):
    """Deterministic question payload for one scored span."""
    path = getattr(span, "path", "") or ""
    name = getattr(span, "name", "") or ""
    start_line = int(getattr(span, "start_line", 1) or 1)
    end_line = int(getattr(span, "end_line", start_line) or start_line)
    mutation = _mutation_for(span_text or "", start_line)
    concept = "structure and edge behaviour of %s" % (
        name or path.replace("\\", "/").rsplit("/", 1)[-1] or "this span"
    )
    return {
        "path": path,
        "name": name,
        "start_line": start_line,
        "end_line": end_line,
        "mutation": mutation,
        "concept": concept,
    }
