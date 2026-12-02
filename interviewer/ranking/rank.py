"""Deterministic ranking of finished interviews (DESIGN section 7).

``rank()`` is a pure function of one job description and the final reports.  It
reads only the JD file named by the request, matches each report's job-fit
entries to the JD requirements, and sorts the candidates on a lexicographic
key.  There is no model, no ``Session`` and no shared state.
"""

import re

from ..heuristics import constant_value
from ..ingest.jd import load_jd
from ..ingest.jd import requirements as jd_requirements
from ..util.text import normalize_ws

AUTHOR = "Author"
NOT_AUTHOR = "Not Author"
INCONCLUSIVE = "Inconclusive"
_TIER = {
    AUTHOR: int(constant_value("rank_ownership_author", 2)),
    INCONCLUSIVE: int(constant_value("rank_ownership_inconclusive", 1)),
    NOT_AUTHOR: int(constant_value("rank_ownership_not_author", 0)),
}
_SKILL_AREAS = ("ownership", "understanding", "design_reasoning")
_PRIORITIES = ("must", "nice")
_TOKEN = re.compile(r"[a-z0-9+#]+")
_MALFORMED_KEY = (0, 0.0, 0.0, 0.0, 0.0)
_MALFORMED_REASON = (
    "ownership Inconclusive (malformed or unscorable report); "
    "must-have fit 0.00/4; skills 0.00/4; author share 0.00"
)


def _tokens(text):
    """Return the lowercase token set used for the Jaccard match."""
    if not isinstance(text, str):
        return set()
    return set(_TOKEN.findall(normalize_ws(text).casefold()))


def _jaccard(left, right):
    if not left or not right:
        return 0.0
    union = left | right
    if not union:
        return 0.0
    return float(len(left & right)) / float(len(union))


def _threshold():
    value = constant_value("rank_jaccard", 0.5)
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.5


def _prepare_requirements(reqs):
    """Return ``(id, priority, normalized text, tokens)`` in JD order."""
    prepared = []
    for requirement in reqs or ():
        text = getattr(requirement, "text", None)
        if not isinstance(text, str):
            continue
        normalized = normalize_ws(text)
        prepared.append(
            (
                getattr(requirement, "id", ""),
                getattr(requirement, "priority", "must"),
                normalized,
                _tokens(normalized),
            )
        )
    return prepared


def _match_requirement(text, prepared, threshold):
    """Match one job-fit entry to a requirement; ``None`` when unmatched.

    Normalized text equality wins; otherwise the highest token Jaccard at or
    above ``threshold`` wins, with the earlier requirement breaking a tie.
    """
    normalized = normalize_ws(text)
    if not normalized:
        return None
    for requirement in prepared:
        if requirement[2] == normalized:
            return requirement
    tokens = _tokens(normalized)
    best = None
    best_score = -1.0
    for requirement in prepared:
        score = _jaccard(tokens, requirement[3])
        if score > best_score:
            best = requirement
            best_score = score
    if best is not None and best_score >= threshold:
        return best
    return None


def _has_evidence(value):
    return isinstance(value, list) and any(isinstance(item, dict) for item in value)


def _level(entry):
    """A level counts only when evidence backs it; otherwise it is null."""
    if not isinstance(entry, dict):
        return None
    level = entry.get("level")
    if isinstance(level, bool) or not isinstance(level, int):
        return None
    if level < 1 or level > 4:
        return None
    if not _has_evidence(entry.get("evidence")):
        return None
    return level


def _job_fit_levels(report, prepared, threshold):
    """Return one best level per matched requirement, keyed by requirement id."""
    entries = report.get("job_fit")
    if not isinstance(entries, list):
        return {}
    matched = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        text = entry.get("requirement")
        if not isinstance(text, str):
            continue
        requirement = _match_requirement(text, prepared, threshold)
        if requirement is None:
            continue
        requirement_id = requirement[0]
        # The first matched entry fixes the level; later duplicates of the same
        # requirement are ignored so a repeated entry cannot raise the mean.
        if requirement_id not in matched:
            matched[requirement_id] = _level(entry)
    return matched


def _priority_means(report, prepared, threshold):
    """Mean job-fit level per priority; null counts zero, no matches mean 0.

    The denominator is every requirement in the parsed JD, not only the entries
    the report chose to include: an omitted requirement counts as null, so a
    report cannot raise its mean by dropping entries.  Each requirement id
    contributes one value, and a duplicated id keeps its first position.
    """
    matched = _job_fit_levels(report, prepared, threshold)
    priority_of = {item[0]: item[1] for item in prepared}
    totals = {priority: [] for priority in _PRIORITIES}
    seen = set()
    for requirement in prepared:
        requirement_id = requirement[0]
        if requirement_id in seen:
            continue
        seen.add(requirement_id)
        priority = priority_of.get(requirement_id, "must")
        if priority not in totals:
            continue
        totals[priority].append(matched.get(requirement_id))
    means = {}
    for priority in _PRIORITIES:
        values = totals[priority]
        total = sum(0 if value is None else value for value in values)
        means[priority] = (
            round(float(total) / float(len(values)), 4) if values else 0.0
        )
    return means


def _skills_mean(report):
    skills = report.get("skills")
    if not isinstance(skills, dict):
        return 0.0
    levels = [_level(skills.get(area)) for area in _SKILL_AREAS]
    total = sum(0 if level is None else level for level in levels)
    return round(float(total) / float(len(_SKILL_AREAS)), 4)


def _project_verdict(project):
    verdict = project.get("verdict")
    if not isinstance(verdict, str) or verdict not in _TIER:
        return INCONCLUSIVE
    if verdict != INCONCLUSIVE and not _has_evidence(project.get("evidence")):
        return INCONCLUSIVE
    return verdict


def _projects(report):
    projects = report.get("projects")
    if not isinstance(projects, list):
        return []
    rows = []
    for project in projects:
        if not isinstance(project, dict):
            continue
        name = project.get("name")
        repo = project.get("repo")
        rows.append(
            {
                "name": normalize_ws(name) if isinstance(name, str) else "",
                "repo": repo if isinstance(repo, str) and repo.strip() else None,
                "verdict": _project_verdict(project),
            }
        )
    return rows


def _ownership(report):
    """Return ``(tier, verdict word)`` for the report's overall verdict."""
    verdict = report.get("verdict")
    if not isinstance(verdict, str) or verdict not in _TIER:
        return 0, INCONCLUSIVE
    if verdict != INCONCLUSIVE and not _has_evidence(report.get("evidence")):
        verdict = INCONCLUSIVE
    return _TIER[verdict], verdict


def _author_share(projects):
    repo_projects = [project for project in projects if project["repo"]]
    if not repo_projects:
        return 0.0
    authors = sum(1 for project in repo_projects if project["verdict"] == AUTHOR)
    return round(float(authors) / float(len(repo_projects)), 4)


def _is_malformed(report):
    """A report missing the core fields cannot be scored and gets the lowest key."""
    if not isinstance(report, dict):
        return True
    verdict = report.get("verdict")
    if not isinstance(verdict, str) or verdict not in _TIER:
        return True
    if not isinstance(report.get("projects"), list):
        return True
    if not isinstance(report.get("skills"), dict):
        return True
    if not isinstance(report.get("job_fit"), list):
        return True
    return False


def score_key(report, reqs):
    """Return the score tuple ``(tier, must, skills, nice, share)``.

    Higher is better, so a sort uses the negated tuple and then the candidate
    id.  A malformed report gets ``(0, 0.0, 0.0, 0.0, 0.0)``; it still appears
    in the ranking.
    """
    if _is_malformed(report):
        return _MALFORMED_KEY
    prepared = _prepare_requirements(reqs)
    means = _priority_means(report, prepared, _threshold())
    tier, _verdict = _ownership(report)
    projects = _projects(report)
    return (
        tier,
        means["must"],
        _skills_mean(report),
        means["nice"],
        _author_share(projects),
    )


def _reason(report, key):
    if _is_malformed(report):
        return _MALFORMED_REASON
    _tier, verdict = _ownership(report)
    projects = _projects(report)
    inconclusive = sorted(
        {
            project["name"]
            for project in projects
            if project["verdict"] == INCONCLUSIVE and project["name"]
        }
    )
    carrying = sorted(
        {
            project["name"]
            for project in projects
            if project["verdict"] == verdict and project["name"]
        }
    )
    ownership = "ownership %s" % verdict
    if verdict == INCONCLUSIVE:
        if inconclusive:
            ownership = "%s for %s" % (ownership, ", ".join(inconclusive))
    else:
        if carrying:
            ownership = "%s for %s" % (ownership, ", ".join(carrying))
        if inconclusive:
            ownership = "%s (Inconclusive for %s)" % (
                ownership,
                ", ".join(inconclusive),
            )
    parts = [ownership, "must-have fit %.2f/4" % key[1], "skills %.2f/4" % key[2]]
    if key[3]:
        parts.append("nice-to-have fit %.2f/4" % key[3])
    parts.append("author share %.2f" % key[4])
    return "; ".join(parts)


def _requirements_for(job_description):
    """Read the JD named by the request; a bad path leaves no requirements."""
    path = job_description.get("path") if isinstance(job_description, dict) else None
    if not isinstance(path, str) or not path.strip():
        return ()
    try:
        return tuple(jd_requirements(load_jd(path)))
    except Exception:
        return ()


def _candidate_id(entry):
    raw = entry.get("candidate") if isinstance(entry, dict) else entry
    if raw is None:
        return ""
    return raw if isinstance(raw, str) else str(raw)


def rank(job_description, reports):
    """Return ``{"ranking": [{"candidate", "reason"}, ...]}`` best first."""
    reqs = _requirements_for(job_description)
    rows = []
    for entry in reports if isinstance(reports, (list, tuple)) else ():
        report = entry.get("report") if isinstance(entry, dict) else None
        rows.append((score_key(report, reqs), _candidate_id(entry), report))
    rows.sort(
        key=lambda item: (
            -item[0][0],
            -item[0][1],
            -item[0][2],
            -item[0][3],
            -item[0][4],
            item[1],
        )
    )
    ranking = [
        {"candidate": candidate, "reason": _reason(report, key)}
        for key, candidate, report in rows
    ]
    return {"ranking": ranking}
