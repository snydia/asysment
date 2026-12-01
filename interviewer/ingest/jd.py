"""Job-description ingestion and the deterministic requirements parser.

Requirements are the bullets under ``## Requirements``.  A ``Must have:`` label
sets must-have priority for the bullets that follow and ``Nice to have:`` sets
nice-to-have; a blank line does not reset the priority, and bullets before any
label default to must.
"""

import re
from dataclasses import dataclass

from ..util.text import normalize_ws
from .sanitize import sanitize

_HEADING = re.compile(r"^(#+)[ \t]+(\S.*)$")
_BULLET = re.compile(r"[ \t]*[-*\u2022][ \t]+(\S.*)")
_MUST_LABEL = re.compile(r"^must\s+have\s*:?", re.IGNORECASE)
_NICE_LABEL = re.compile(r"^nice\s+to\s+have\s*:?", re.IGNORECASE)

REQUIREMENT_TYPES = (
    "programming",
    "testing",
    "design",
    "version_control",
    "data_storage",
    "http_api",
    "collaboration",
    "language",
    "other",
)

_TYPE_WORDS = (
    ("testing", ("test", "tests", "unit test", "coverage")),
    ("http_api", ("rest", "http", "endpoint", "endpoints", "api", "apis", "status code")),
    ("data_storage", ("sql", "database", "postgres", "postgresql", "sqlite", "redis", "storage")),
    ("version_control", ("git", "branch", "code review", "commit", "commits")),
    ("collaboration", ("team", "mentor", "communicat", "review")),
    ("design", ("design", "object-oriented", "classes", "architecture", "trade-off")),
    ("language", ("java", "python", "javascript", "c++", "c ", "sql", "node.js")),
    ("programming", ("write", "code", "build", "implement", "debug", "program")),
)


@dataclass(frozen=True)
class Requirement(object):
    id: str
    text: str
    jd_quote: str
    priority: str
    type: str

    def to_json(self):
        return {
            "id": self.id,
            "text": self.text,
            "priority": self.priority,
            "type": self.type,
        }


@dataclass(frozen=True)
class JobDescription(object):
    raw: str
    path: str
    lines: tuple

    def llm_text(self):
        return sanitize(self.raw, "job_description").llm_text()


def classify_requirement(text):
    lowered = normalize_ws(text).lower()
    for name, words in _TYPE_WORDS:
        for word in words:
            if word in lowered:
                return name
    return "other"


def _read_text(path):
    with open(path, "rb") as handle:
        return handle.read().decode("utf-8", "replace")


def load_jd(path):
    raw = _read_text(path)
    return JobDescription(raw=raw, path=path, lines=tuple(raw.split("\n")))


def _requirements_lines(lines):
    section = []
    level = None
    found = False
    for line in lines:
        match = _HEADING.match(line.strip())
        if match is not None:
            if level is not None and len(match.group(1)) <= level:
                level = None
            if level is None and match.group(2).lower().startswith("requirements"):
                level = len(match.group(1))
                found = True
                continue
        if level is not None:
            section.append(line)
    return section if found else list(lines)


def requirements(jd):
    """Return the requirements in JD order, with must/nice priority."""
    lines = _requirements_lines(list(jd.lines))
    result = []
    priority = "must"
    counter = 0
    current = None
    for line in lines:
        stripped = line.strip()
        label = normalize_ws(stripped).lstrip("-* \t")
        if _MUST_LABEL.match(label):
            priority = "must"
            current = None
            continue
        if _NICE_LABEL.match(label):
            priority = "nice"
            current = None
            continue
        match = _BULLET.match(line)
        if match is not None:
            current = {"quote": stripped, "text": match.group(1).strip()}
            counter += 1
            result.append(
                Requirement(
                    id="r%d" % counter,
                    text=normalize_ws(current["text"]),
                    jd_quote=current["quote"],
                    priority=priority,
                    type=classify_requirement(current["text"]),
                )
            )
            continue
        if current is not None and line[:1] in (" ", "\t") and stripped:
            # A wrapped continuation line belongs to the bullet above it.  The
            # joined quote still matches the raw text after whitespace
            # normalization.
            current["quote"] = current["quote"] + " " + stripped
            current["text"] = current["text"] + " " + stripped
            result[-1] = Requirement(
                id=result[-1].id,
                text=normalize_ws(current["text"]),
                jd_quote=current["quote"],
                priority=result[-1].priority,
                type=classify_requirement(current["text"]),
            )
            continue
        if not stripped:
            # A blank line does not reset the priority.
            continue
        current = None
    return result
