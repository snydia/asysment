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
