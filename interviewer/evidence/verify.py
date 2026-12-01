"""The reply verifier (DESIGN section 6.5).

It resolves every evidence object, drops those that fail with one stderr line,
and downgrades a decision whose evidence is gone.  It never upgrades anything.
"""

import copy
import sys

from ..evidence.store import EvidenceError

_REPOSITORY = ("code", "commit", "build")


def _log(message):
    sys.stderr.write("interviewer: verifier: %s\n" % message)
    sys.stderr.flush()


def _types(items):
    return [item.get("type") for item in items if isinstance(item, dict)]


def _has_repository(items):
    return any(kind in _REPOSITORY for kind in _types(items))


def _has_answer(items):
    return "answer" in _types(items)


def _supported(items, answered):
    """A decided verdict or level needs repository evidence, plus an answer
    once any answer has been recorded (parity with ``harness/validate.py``)."""
    if not items or not _has_repository(items):
        return False
    if answered and not _has_answer(items):
        return False
    return True


def _resolve(items, store, where, downgrades):
    if not isinstance(items, list):
        return []
    kept = []
    for item in items:
        try:
            store.resolve(item)
        except EvidenceError as exc:
            downgrades.append(
                {"where": where, "message": "dropped evidence: %s" % (exc,)}
            )
            _log("%s: dropped evidence: %s" % (where, exc))
            continue
        kept.append(item)
    return kept


def _one_line(value):
    if isinstance(value, str) and ("\n" in value or "\r" in value):
        import re

        return re.sub(r"[ \t\r\n]+", " ", value).strip(" ")
    return value


def verify_reply(kind, reply, store, turns=None):
    """Return ``(verified_reply, downgrades)``."""
    turns = turns or {}
    answered = bool(turns)
    downgrades = []
    if not isinstance(reply, dict):
        return reply, downgrades
    data = copy.deepcopy(reply)

    if kind == "brief":
        for project_index, project in enumerate(data.get("projects") or []):
            if not isinstance(project, dict):
                continue
            where = "projects[%d]" % project_index
            for claim_index, claim in enumerate(project.get("claims") or []):
                if not isinstance(claim, dict):
                    continue
                claim_where = "%s.claims[%d]" % (where, claim_index)
                claim["evidence"] = _resolve(
                    claim.get("evidence") or [], store, claim_where, downgrades
                )
                if claim.get("status") in ("verified", "contradicted"):
                    if not _has_repository(claim["evidence"]):
                        claim["status"] = "unverifiable"
                        downgrades.append(
                            {
                                "where": claim_where,
                                "message": "downgraded status to unverifiable: no repository evidence",
                            }
                        )
            statements = []
            for statement_index, statement in enumerate(project.get("statements") or []):
                if not isinstance(statement, dict):
                    continue
                statement_where = "%s.statements[%d]" % (where, statement_index)
                statement["evidence"] = _resolve(
                    statement.get("evidence") or [], store, statement_where, downgrades
                )
                if not statement["evidence"]:
                    downgrades.append(
                        {
                            "where": statement_where,
                            "message": "removed statement: no evidence left",
                        }
                    )
                    continue
                statements.append(statement)
            project["statements"] = statements
    elif kind == "suggestion":
        data["evidence"] = _resolve(data.get("evidence") or [], store, "suggestion", downgrades)
        data["question"] = _one_line(data.get("question"))
        data["reason"] = _one_line(data.get("reason"))
    elif kind == "feedback":
        data["evidence"] = _resolve(data.get("evidence") or [], store, "feedback", downgrades)
    elif kind == "notes":
        moved = []
        for group in ("verified", "contradicted"):
            kept = []
            for note_index, note in enumerate(data.get(group) or []):
                if not isinstance(note, dict):
                    continue
                where = "notes.%s[%d]" % (group, note_index)
                note["evidence"] = _resolve(note.get("evidence") or [], store, where, downgrades)
                reason = None
                if not _has_repository(note["evidence"]):
                    reason = "no repository evidence"
                elif answered and not _has_answer(note["evidence"]):
                    reason = "no answer evidence after answers were recorded"
                if reason is not None:
                    downgrades.append(
                        {"where": where, "message": "moved to unclear: %s" % reason}
                    )
                    moved.append({"text": note.get("text"), "evidence": note["evidence"]})
                    continue
                kept.append(note)
            data[group] = kept
        data.setdefault("unclear", [])
        for note in data.get("unclear") or []:
            if isinstance(note, dict):
                note["evidence"] = _resolve(
                    note.get("evidence") or [], store, "notes.unclear", downgrades
                )
        data["unclear"] = list(data.get("unclear") or []) + moved
    elif kind == "report":
        data["evidence"] = _resolve(data.get("evidence") or [], store, "report", downgrades)
        if data.get("verdict") != "Inconclusive":
            if not _supported(data["evidence"], answered):
                data["verdict"] = "Inconclusive"
                downgrades.append(
                    {"where": "report", "message": "downgraded verdict to Inconclusive"}
                )
        for project_index, project in enumerate(data.get("projects") or []):
            if not isinstance(project, dict):
                continue
            where = "report.projects[%d]" % project_index
            project["evidence"] = _resolve(
                project.get("evidence") or [], store, where, downgrades
            )
            if project.get("verdict") != "Inconclusive":
                if not _supported(project["evidence"], answered):
                    project["verdict"] = "Inconclusive"
                    downgrades.append(
                        {"where": where, "message": "downgraded project verdict to Inconclusive"}
                    )
        skills = data.get("skills")
        if isinstance(skills, dict):
            for area in sorted(skills):
                skill = skills[area]
                if not isinstance(skill, dict):
                    continue
                where = "report.skills.%s" % area
                skill["evidence"] = _resolve(
                    skill.get("evidence") or [], store, where, downgrades
                )
                if skill.get("level") is not None:
                    if not _supported(skill["evidence"], answered):
                        skill["level"] = None
                        downgrades.append({"where": where, "message": "downgraded level to null"})
        for entry_index, entry in enumerate(data.get("job_fit") or []):
            if not isinstance(entry, dict):
                continue
            where = "report.job_fit[%d]" % entry_index
            entry["evidence"] = _resolve(
                entry.get("evidence") or [], store, where, downgrades
            )
            if entry.get("level") is not None:
                if not _supported(entry["evidence"], answered):
                    entry["level"] = None
                    downgrades.append({"where": where, "message": "downgraded level to null"})
    elif kind == "ranking":
        for index, entry in enumerate(data.get("ranking") or []):
            if isinstance(entry, dict):
                entry["reason"] = _one_line(entry.get("reason"))
    return data, downgrades
