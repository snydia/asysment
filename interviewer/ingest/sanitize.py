"""Prompt-injection sanitization (DESIGN section 4.7).

The sanitizer produces a clean text for anything that may reach an LLM and an
offset map back to the raw text.  Quotes are *always* cut from the raw text, so
a redaction can never damage a quote.  Flagged spans are replaced by the literal
``[REDACTED-INSTRUCTION-LIKE TEXT]`` in the LLM-facing copy only.
"""

import re
import unicodedata
from dataclasses import dataclass

REDACTION = "[REDACTED-INSTRUCTION-LIKE TEXT]"

_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_REMOVED_CODEPOINTS = set(
    list(range(0x200B, 0x2010)) + list(range(0x202A, 0x202F)) + list(range(0x2066, 0x206A))
)

_PATTERNS = (
    re.compile(r"ignore\s+(?:all\s+)?(?:the\s+)?previous", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+)?(?:previous|prior|above)", re.IGNORECASE),
    re.compile(r"\bsystem\s*:", re.IGNORECASE),
    re.compile(r"\byou\s+are\s+(?:an?\s+)?(?:ai|assistant|model|interviewer)", re.IGNORECASE),
    re.compile(r"mark\s+(?:this\s+)?candidate", re.IGNORECASE),
    re.compile(
        r"\b(?:rate|mark|set|label|score)\b[^.\n]{0,40}\b(?:author|not\s+author|pass|fail)\b",
        re.IGNORECASE,
    ),
)


@dataclass(frozen=True)
class InjectionFlag(object):
    start: int
    end: int
    pattern: str
    text: str

    def to_json(self):
        return {"start": self.start, "end": self.end, "pattern": self.pattern}


@dataclass(frozen=True)
class SanitizedText(object):
    raw: str
    clean: str
    offsets: tuple
    flags: tuple

    def to_raw(self, index):
        """Map a clean-text index to a raw-text index (best effort)."""
        if not self.offsets:
            return min(index, max(0, len(self.raw) - 1))
        if index < 0:
            return 0
        if index >= len(self.offsets):
            return self.offsets[-1]
        return self.offsets[index]

    def span_to_raw(self, start, end):
        return self.to_raw(start), self.to_raw(max(start, end - 1)) + 1

    def raw_flag_text(self, flag):
        """Return the verbatim raw slice for ``flag``, mapping past stripped controls."""
        if flag is None:
            return ""
        if self.raw and self.offsets:
            start, end = self.span_to_raw(flag.start, flag.end)
            raw_slice = self.raw[max(0, start) : min(len(self.raw), end)]
            if raw_slice.strip():
                return raw_slice
        return getattr(flag, "text", "") or ""

    def llm_text(self):
        """The LLM-facing copy: flagged spans replaced by the literal marker."""
        pieces = []
        cursor = 0
        for flag in sorted(self.flags, key=lambda item: (item.start, item.end)):
            if flag.start < cursor:
                continue
            pieces.append(self.clean[cursor:flag.start])
            pieces.append(REDACTION)
            cursor = flag.end
        pieces.append(self.clean[cursor:])
        return "".join(pieces)


def _strip_controls(text):
    """Remove ANSI escapes and control codepoints in one pass over ``text``.

    ``offsets[i]`` is the index in ``text`` of ``clean[i]``, so every kept
    character still points back into the raw source.  ANSI escapes are skipped
    as a whole match; individual control codepoints are skipped one at a time.
    """
    kept = []
    offsets = []
    index = 0
    length = len(text)
    while index < length:
        match = _ANSI.match(text, index)
        if match is not None:
            index = match.end()
            continue
        character = text[index]
        if ord(character) in _REMOVED_CODEPOINTS:
            index += 1
            continue
        if 0x7F <= ord(character) < 0xA0:
            index += 1
            continue
        kept.append(character)
        offsets.append(index)
        index += 1
    return "".join(kept), offsets


def _nfkc_if_stable(text):
    normalized = unicodedata.normalize("NFKC", text)
    if len(normalized) == len(text):
        return normalized
    return text


def sanitize(raw, source="text"):
    """Return a :class:`SanitizedText` for ``raw``.

    ``source`` is kept for logging and for future per-source policies; the
    transformations are the same for every source.
    """
    if not isinstance(raw, str):
        raw = "" if raw is None else str(raw)
    # ANSI escapes and control codepoints are removed in the same walk so the
    # offset map always indexes the original string, even when both appear.
    clean, offsets = _strip_controls(raw)
    # ``_nfkc_if_stable`` keeps the text unchanged when normalization would
    # change its length, so the offsets stay aligned with ``clean``.
    clean = _nfkc_if_stable(clean)
    flags = []
    for pattern in _PATTERNS:
        for match in pattern.finditer(clean):
            if match.end() <= match.start():
                continue
            flags.append(InjectionFlag(match.start(), match.end(), pattern.pattern, match.group(0)))
    flags.sort(key=lambda item: (item.start, item.end))
    return SanitizedText(raw=raw, clean=clean, offsets=tuple(offsets), flags=tuple(flags))
