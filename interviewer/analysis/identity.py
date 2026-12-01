"""Candidate identity matching against the git author identities."""

import re
from dataclasses import dataclass

_TOKEN = re.compile(r"[A-Za-z0-9]+")


def _tokens(text):
    return [token.lower() for token in _TOKEN.findall(text or "") if len(token) > 1]


@dataclass(frozen=True)
class IdentityMatch(object):
    level: str
    emails: tuple = ()
    handles: tuple = ()
    names: tuple = ()

    def to_json(self):
        return {
            "level": self.level,
            "emails": list(self.emails),
            "handles": list(self.handles),
            "names": list(self.names),
        }


def match_identity(resume_doc, authors):
    """Match the resume against the distinct git authors.

    ``high``: an email or a resume link handle matches an author email or name.
    ``medium``: the full-name tokens match.
    ``unknown``: neither.
    ``mismatch``: only when every author has a distinct full name.
    """
    seen = set()
    distinct = []
    for name, email in authors:
        key = ((name or "").strip().lower(), (email or "").strip().lower())
        if key in seen:
            continue
        seen.add(key)
        distinct.append((name or "", email or ""))
    resume_emails = set(value.lower() for value in resume_doc.emails)
    handles = set(value.lower() for value in resume_doc.handles)
    resume_tokens = set(_tokens(resume_doc.name))
    email_hits = []
    handle_hits = []
    name_hits = []
    for name, email in distinct:
        lowered_email = email.lower()
        local = lowered_email.split("@", 1)[0]
        if lowered_email in resume_emails:
            email_hits.append(lowered_email)
            if name:
                name_hits.append(name)
        if local and local in handles:
            handle_hits.append(local)
            if name:
                name_hits.append(name)
        if resume_doc.name and name.strip().lower() == resume_doc.name.strip().lower():
            name_hits.append(name)
        elif resume_tokens:
            author_tokens = set(_tokens(name))
            if author_tokens and resume_tokens.issubset(author_tokens):
                name_hits.append(name)
    if email_hits or handle_hits:
        return IdentityMatch(
            "high",
            emails=tuple(sorted(set(email_hits))),
            handles=tuple(sorted(set(handle_hits))),
            names=tuple(sorted(set(name_hits))),
        )
    if name_hits:
        return IdentityMatch("medium", emails=(), handles=(), names=tuple(sorted(set(name_hits))))
    if not distinct:
        return IdentityMatch("unknown")
    if len(resume_tokens) >= 2 and all(
        not (set(_tokens(name)) & resume_tokens) for name, _email in distinct
    ):
        return IdentityMatch("mismatch")
    return IdentityMatch("unknown")
