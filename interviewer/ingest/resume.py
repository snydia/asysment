"""Resume ingestion and the PROJECTS section parser.

The resume text file is the only resume source (DESIGN section 13.1).  Every
project is captured exactly once, in resume order, with its exact bullet lines
kept for quotes.
"""

import re
from dataclasses import dataclass

from ..util.text import normalize_ws
from .sanitize import sanitize

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_URL = re.compile(r"(?:https?://|www\.)[^\s<>()]+")
_BARE_LINK = re.compile(r"\b[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?:/[^\s<>()]*)?")
_BULLET = re.compile(r"[ \t]*[-*\u2022][ \t]+(\S.*)")
_SECTION = re.compile(r"^[A-Z][A-Z0-9 /&()-]{2,}$")
_TITLE_END = re.compile(r"\s+[-|\u2013\u2014]+(?:\s+|$)")
_TRAILING_DATES = re.compile(r"\s*\([^)]*(?:19|20)\d{2}[^)]*\)\s*$")


@dataclass(frozen=True)
class ResumeProject(object):
    name: str
    heading: str
    url: str
    bullets: tuple
    resume_order: int
    section_text: str


@dataclass(frozen=True)
class ResumeDoc(object):
    raw: str
    text_path: str
    name: str
    emails: tuple
    links: tuple
    handles: tuple
    projects: tuple

    def llm_text(self):
        return sanitize(self.raw, "resume").llm_text()


def _read_text(path):
    with open(path, "rb") as handle:
        return handle.read().decode("utf-8", "replace")


def _handle_from_link(link):
    text = link.strip().rstrip(".,;)")
    text = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", "", text)
    if text.startswith("www."):
        text = text[4:]
    parts = [part for part in text.split("/") if part]
    if len(parts) >= 2:
        return parts[1]
    return parts[0] if parts else ""


def _project_name(heading):
    cleaned = heading.strip()
    # Drop a trailing "(Jan 2026 - Mar 2026)" group before splitting, so a date
    # range inside the parentheses is not mistaken for the title separator.
    without_dates = _TRAILING_DATES.sub("", cleaned)
    piece = _TITLE_END.split(without_dates)[0]
    return piece.strip(" \t:(") or cleaned


def _is_bullet(line):
    return _BULLET.match(line) is not None


def _is_link_line(line):
    stripped = line.strip()
    if not stripped:
        return False
    if _URL.search(stripped) or _BARE_LINK.search(stripped):
        return "/" in stripped and " " not in stripped
    return False


def _projects_section(lines):
    start = None
    end = len(lines)
    for index, line in enumerate(lines):
        stripped = line.strip().rstrip(":")
        if start is None:
            if stripped.lower() == "projects":
                start = index + 1
            continue
        if not stripped:
            continue
        if _SECTION.match(stripped) and not _is_bullet(line):
            end = index
            break
    if start is None:
        return None
    return lines[start:end]


def split_projects(doc):
    """Parse and return the projects of ``doc`` in resume order."""
    lines = doc.raw.split("\n")
    section = _projects_section(lines)
    if section is None:
        return []
    projects = []
    order = 0
    index = 0
    current = None
    while index < len(section):
        line = section[index]
        stripped = line.strip()
        if not stripped:
            index += 1
            continue
        if _is_bullet(line):
            if current is not None:
                current["bullets"].append(stripped)
            index += 1
            continue
        # A non-bullet line starts a project heading, unless it is the URL line
        # that belongs to the heading just read.
        if current is not None and not current["url"] and _is_link_line(line):
            current["url"] = stripped
            index += 1
            continue
        current = {"heading": stripped, "url": "", "bullets": [], "lines": [stripped]}
        projects.append(current)
        index += 1
        # A following URL line belongs to this heading.
        while index < len(section) and not section[index].strip():
            index += 1
        if index < len(section) and _is_link_line(section[index]):
            current["url"] = section[index].strip()
            current["lines"].append(current["url"])
            index += 1
    result = []
    for item in projects:
        heading = item["heading"]
        section_text = "\n".join(item["lines"] + item["bullets"])
        result.append(
            ResumeProject(
                name=_project_name(heading),
                heading=heading,
                url=item["url"],
                bullets=tuple(item["bullets"]),
                resume_order=order,
                section_text=section_text,
            )
        )
        order += 1
    return result


def load_resume(text_path):
    raw = _read_text(text_path)
    lines = raw.split("\n")
    name = ""
    for line in lines:
        if normalize_ws(line):
            name = normalize_ws(line)
            break
    emails = sorted(set(match.group(0).lower() for match in _EMAIL.finditer(raw)))
    links = []
    for match in _URL.finditer(raw):
        links.append(match.group(0).rstrip(".,;)"))
    for match in _BARE_LINK.finditer(raw):
        link = match.group(0).rstrip(".,;)")
        # A bare link is only a link when it has a path, such as
        # ``gitforge.example/dvaghela-dev``.  This keeps version numbers and
        # degree abbreviations out of the handle set.
        if "/" not in link or "@" in link:
            continue
        if link not in links:
            links.append(link)
    handles = sorted(set(handle for handle in (_handle_from_link(link) for link in links) if handle))
    doc = ResumeDoc(
        raw=raw,
        text_path=text_path,
        name=name,
        emails=tuple(emails),
        links=tuple(sorted(set(links))),
        handles=tuple(handles),
        projects=(),
    )
    projects = split_projects(doc)
    return ResumeDoc(
        raw=doc.raw,
        text_path=doc.text_path,
        name=doc.name,
        emails=doc.emails,
        links=doc.links,
        handles=doc.handles,
        projects=tuple(projects),
    )
