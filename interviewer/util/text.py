"""Whitespace and quote helpers.

The harness compares quotes after collapsing every run of spaces, tabs, carriage
returns and line breaks to one space and stripping leading/trailing spaces.  The
functions here follow exactly that rule so a quote found locally is also a quote
found by the harness.
"""

import re

_SPACE_RUN = re.compile(r"[ \t\r\n]+")


def normalize_ws(text):
    """Collapse whitespace the way ``harness/reference.py`` does."""
    if not isinstance(text, str):
        return ""
    return _SPACE_RUN.sub(" ", text).strip(" ")


def one_line(text):
    """Return text without line breaks, with collapsed whitespace."""
    return normalize_ws(text)


class Span(object):
    """A half-open span in the raw source text."""

    __slots__ = ("start", "end")

    def __init__(self, start, end):
        self.start = start
        self.end = end

    def __repr__(self):
        return "Span(%d, %d)" % (self.start, self.end)

    def __eq__(self, other):
        return isinstance(other, Span) and self.start == other.start and self.end == other.end

    def __hash__(self):
        return hash((self.start, self.end))


def find_quote(raw, quote):
    """Find ``quote`` in ``raw`` after whitespace normalization.

    Returns a :class:`Span` over the raw text, or ``None``.  An exact substring
    is preferred; otherwise a whitespace-flexible search maps the normalized
    match back to a raw span.
    """
    if not isinstance(raw, str) or not isinstance(quote, str):
        return None
    if quote == "":
        return None
    index = raw.find(quote)
    if index >= 0:
        return Span(index, index + len(quote))
    tokens = quote.split()
    if not tokens:
        return None
    # ``re.escape("Line one")`` escapes the space, and then collapsing the
    # escaped text corrupts the pattern.  Join independently escaped tokens
    # with an explicit whitespace class so a whitespace-only difference still
    # matches, and map the match straight back to the raw text.
    pattern = r"[ \t\r\n]+".join(re.escape(token) for token in tokens)
    match = re.search(pattern, raw)
    if match is None:
        return None
    return Span(match.start(), match.end())


# -- answer-key, placeholder and sentence helpers -------------------------

# Language boilerplate never proves that an answer is about the anchored code.
# Domain words (``jsonl``, ``append``, ``markdown``) are deliberately absent.
BOILERPLATE_TOKENS = frozenset(
    (
        "import",
        "from",
        "datetime",
        "self",
        "return",
        "print",
        "os",
        "sys",
        "def",
        "class",
        "json",
        "str",
        "int",
        "list",
        "dict",
        "none",
        "true",
        "false",
        "if",
        "else",
        "elif",
        "for",
        "while",
        "try",
        "except",
        "finally",
        "with",
        "as",
        "in",
        "is",
        "not",
        "and",
        "or",
        "open",
        "lambda",
        "yield",
        "pass",
        "raise",
        "async",
        "await",
        "main",
        "init",
        "name",
        "args",
        "kwargs",
        "len",
        "range",
        "value",
        "object",
        "type",
    )
)

_FILE_SUFFIXES = frozenset(
    (
        "py",
        "pyc",
        "js",
        "jsx",
        "mjs",
        "cjs",
        "ts",
        "tsx",
        "java",
        "c",
        "h",
        "cc",
        "cpp",
        "hpp",
        "go",
        "rs",
        "json",
        "md",
        "rst",
        "txt",
        "toml",
        "cfg",
        "ini",
        "lock",
        "html",
        "css",
        "yml",
        "yaml",
        "xml",
    )
)

_PLACEHOLDER = re.compile(
    # Starter-kit placeholder phrasing only.  A bare ``placeholder`` is a real
    # technical noun (SQL parameter placeholders, the HTML placeholder
    # attribute), so it must not erase an answer's credit.
    r"(?:\bplaceholder[ \t]+(?:answer|text|response|here|goes[ \t]+here)\b"
    r"|\b(?:your|insert|write|type)[ \t]+answer[ \t]+here\b"
    r"|\breplace\s+this\s+with\b"
    r"|\blorem\s+ipsum\b"
    r"|<answer>"
    r"|\bxxx+\b)",
    re.IGNORECASE,
)


def is_boilerplate(token):
    """True for a language keyword, a ubiquitous module name or a file token."""
    if not isinstance(token, str):
        return True
    lowered = token.strip().casefold()
    if not lowered:
        return True
    if lowered in BOILERPLATE_TOKENS:
        return True
    # A path or a file name is never a distinctive answer key.
    if "/" in token or "\\" in token:
        return True
    base = lowered.rsplit(".", 1)
    if len(base) == 2 and base[1] in _FILE_SUFFIXES:
        return True
    if lowered.endswith("__"):
        return True
    return False


def is_placeholder_answer(answer):
    """True when the answer is the starter kit's placeholder, not a real answer."""
    if not isinstance(answer, str):
        return False
    return _PLACEHOLDER.search(normalize_ws(answer)) is not None


_TERMINAL = ".!?"
_SENTENCE = re.compile(r"[^.!?]+[.!?]+(?=\s|$)")


def complete_sentences(text, fallback=12):
    """Return one line whose last character is a sentence boundary.

    A dangling tail such as ``... self-disclosure. The`` is dropped instead of
    being shown to an interviewer.  When no sentence is complete, the first
    ``fallback`` words are closed with a full stop so the text still ends on a
    boundary and is never cut inside a sentence.
    """
    value = normalize_ws(text)
    if not value:
        return ""
    if value[-1] in _TERMINAL:
        return value
    sentences = [match.group(0).strip() for match in _SENTENCE.finditer(value)]
    if sentences:
        return normalize_ws(" ".join(sentences))
    words = value.split(" ")
    if fallback and len(words) > fallback:
        words = words[:fallback]
    return normalize_ws(" ".join(words).rstrip(" ,;:") + ".")


def clamp_sentences(text, max_words, fallback=""):
    """Return complete sentences of ``text`` that fit inside ``max_words``.

    A short, already complete text is returned verbatim.  Otherwise only whole
    sentences are accumulated while they still fit the cap, so a rationale is
    never cut mid-phrase and then closed with a fabricated full stop.  When no
    complete sentence fits, the deterministic ``fallback`` sentence is returned
    instead (``""`` when no fallback was supplied).
    """
    value = normalize_ws(text)
    if not value:
        return normalize_ws(fallback)
    try:
        cap = int(max_words)
    except (TypeError, ValueError):
        cap = 0
    if cap <= 0:
        return normalize_ws(fallback)
    words = value.split(" ")
    if len(words) <= cap and value[-1] in _TERMINAL:
        return value
    picked = []
    count = 0
    for match in _SENTENCE.finditer(value):
        sentence = normalize_ws(match.group(0))
        if not sentence:
            continue
        size = len(sentence.split(" "))
        if count + size > cap:
            break
        picked.append(sentence)
        count += size
    if picked:
        return normalize_ws(" ".join(picked))
    return normalize_ws(fallback)
