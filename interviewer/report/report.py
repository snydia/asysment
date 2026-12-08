"""The calibrated report (DESIGN section 6).

``build_report`` is deterministic and uses no model.  It reads the recorded
turns, the belief state and the requirement list, then assembles the verdict,
skills, job fit, heuristic table and the diagnostic manipulation items.  The
caller passes the result through ``verify_reply`` before returning it.
"""

from ..evidence.verify import verify_reply
from ..heuristics import (
    CHOW_BAND,
    CHOW_SOURCE,
    Features,
    chow_thresholds,
    constant_value,
    report_rows,
)
from ..util.text import normalize_ws
from .jobfit import job_fit
from .skills import SKILL_AREAS, skill_levels
from .verdict import (
    AUTHOR,
    INCONCLUSIVE,
    NOT_AUTHOR,
    deciding_evidence,
    overall_verdict,
    project_verdict,
)
from ._evidence import posterior_value

_COVERAGE_LABELS = ("not_discussed", "discussed", "covered")


def _one_line(value):
    return normalize_ws(value or "")


def _projects(state):
    return list(getattr(state, "projects", ()) or ())


def _turns(state):
    return list(getattr(state, "turns", ()) or ())


def _requirements(state):
    return list(getattr(state, "requirements", ()) or ())


def _graded_answers(turns):
    graded = []
    for turn in turns:
        answer = getattr(turn, "answer", "")
        if isinstance(answer, str) and answer.strip() and isinstance(
            getattr(turn, "grade", None), dict
        ):
            graded.append(turn)
    return graded


_HYPOTHESIS_ROWS = (
    ("p_h_author", "author"),
    ("p_h_reader", "reader"),
    ("p_h_ai_assist", "ai assist"),
)


def _triangle(belief, name):
    """The 3-way posterior for a project, or ``None`` when it is unavailable."""
    tri = getattr(belief, "tri_posterior", None)
    if callable(tri):
        try:
            values = tuple(float(value) for value in tri(name))
        except Exception:
            values = ()
        if len(values) == 3:
            return values
    posterior = posterior_value(belief, name)
    if posterior is None:
        return None
    rest = max(0.0, 1.0 - posterior)
    return (posterior, rest * 0.5, rest * 0.5)


def _heuristics(state):
    """The registry table plus authorship rows per project."""
    try:
        features = state._features()
    except Exception:
        features = Features()
    rows = report_rows(features)
    belief = getattr(state, "belief", None)
    low, high = chow_thresholds()
    band = CHOW_BAND
    for project in _projects(state):
        name = getattr(project, "name", "")
        posterior = posterior_value(belief, name)
        if posterior is None:
            raw_value = "n/a"
            verdict = "no posterior value"
        else:
            raw_value = round(posterior, 6)
            if posterior > high:
                verdict = "above Author bound"
            elif posterior < low:
                verdict = "below Not Author bound"
            else:
                verdict = "inside Inconclusive band"
        rows.append(
            {
                "name": "Posterior authorship %s" % name,
                "key": "posterior_author_%s" % name,
                "raw_value": raw_value,
                "threshold": band,
                "verdict": verdict,
                "source": CHOW_SOURCE,
            }
        )
        # Milestone 7 R3: the same posterior split into three hypotheses.
        triangle = _triangle(belief, name)
        if triangle is None:
            leader = None
        else:
            leader = 0
            for index in range(1, 3):
                if triangle[index] > triangle[leader]:
                    leader = index
        for index, (key, label) in enumerate(_HYPOTHESIS_ROWS):
            if triangle is None:
                three_value = "n/a"
                three_verdict = "no posterior value"
            else:
                three_value = round(triangle[index], 6)
                three_verdict = (
                    "%s hypothesis leads" % _HYPOTHESIS_ROWS[leader][1]
                    if index == leader
                    else "behind the leading hypothesis"
                )
            rows.append(
                {
                    "name": "Three-way posterior %s %s" % (label, name),
                    "key": "%s_%s" % (key, name),
                    "raw_value": three_value,
                    "threshold": "3-way posterior",
                    "verdict": three_verdict,
                    "source": "Milestone 7 R3: three-hypothesis posterior",
                }
            )
    return rows


def _manipulation(state):
    """Resolved M3 manipulation items, capped, for the report diagnostic."""
    helper = getattr(state, "_manipulation_items", None)
    items = []
    if callable(helper):
        try:
            items = list(helper())
        except Exception:
            items = []
    cap = int(constant_value("source_scan_flag_cap", 40) or 40)
    return items[:cap]


def _engine(state):
    """Keep the Milestone 3 engine section for auditability."""
    belief = getattr(state, "belief", None)
    interview_state = getattr(state, "interview_state", None)
    engine_projects = []
    for project in _projects(state):
        name = getattr(project, "name", "")
        posterior = posterior_value(belief, name)
        best_levels = {}
        for area in SKILL_AREAS:
            try:
                best_levels[area] = belief.best_level(area) if belief is not None else None
            except Exception:
                best_levels[area] = None
        engine_projects.append(
            {
                "name": name,
                "posterior": round(posterior, 4) if posterior is not None else None,
                "best_level": best_levels,
            }
        )
    coverage = []
    for requirement in _requirements(state):
        requirement_id = getattr(requirement, "id", "")
        distribution = None
        entropy_value = 0.0
        if belief is not None:
            try:
                distribution = belief.coverage.get(requirement_id)
                entropy_value = round(belief.coverage_entropy(requirement_id), 4)
            except Exception:
                distribution = None
        if not distribution:
            distribution = [0.0, 0.0, 1.0]
        best = 0
        for index in range(1, len(distribution)):
            if distribution[index] > distribution[best]:
                best = index
        coverage.append(
            {
                "requirement_id": requirement_id,
                "state": _COVERAGE_LABELS[best],
                "entropy": entropy_value,
            }
        )
    best_eig = getattr(interview_state, "last_best_eig", None) if interview_state else None
    asked_count = getattr(interview_state, "asked_count", 0) if interview_state else 0
    early_stop = bool(getattr(interview_state, "early_stop", False))
    return {
        "projects": engine_projects,
        "coverage": coverage,
        "best_eig": round(best_eig, 4) if best_eig is not None else None,
        "questions_asked": asked_count or 0,
        "early_stop": early_stop,
        "manipulation": _manipulation(state),
    }


def _area_notes(turns, skills):
    notes = []
    for area in SKILL_AREAS:
        if (skills.get(area) or {}).get("level") is not None:
            continue
        asked = any(getattr(turn, "area", "") == area for turn in turns)
        phrase = "asked, below level 1" if asked else "not covered"
        notes.append("%s %s" % (area, phrase))
    return notes


def _not_author_sentence(decision):
    """State the actual Not Author cause, never a fact that did not happen.

    Milestone 8b's calibrated step 5b can decide Not Author from repeated long
    unsupported answers or a verified answer injection, so the old blanket
    "denied or contradicted" claim is only true for steps 3 and 5.
    """
    name = decision.get("name") or "a project"
    reason = decision.get("reason") or ""
    if "did not write the whole project" in reason:
        return "Not Author: %s was denied by the candidate." % name
    if "forensic negative and a contradicting answer" in reason:
        return "Not Author: %s was contradicted by the candidate." % name
    if "repeated long unsupported answers" in reason:
        return (
            "Not Author: the candidate gave repeated long unsupported "
            "answers about %s." % name
        )
    if "verified answer injection with a failed probe" in reason:
        return (
            "Not Author: the candidate answered %s with a verified "
            "manipulation attempt instead of a technical answer." % name
        )
    return "Not Author: %s was not supported by the candidate's answers." % name


def _summary(overall, decisions, project_names, turns, skills):
    graded = _graded_answers(turns)
    parts = []
    if overall == AUTHOR:
        name = None
        for decision in decisions:
            if decision.get("verdict") == AUTHOR:
                name = decision.get("name")
                break
        parts.append(
            "Author: %s is supported by a consistent code-level answer."
            % (name or "a project")
        )
    elif overall == NOT_AUTHOR:
        decision = None
        for candidate in decisions:
            if candidate.get("verdict") == NOT_AUTHOR:
                decision = candidate
                break
        parts.append(_not_author_sentence(decision or {}))
    elif not graded:
        parts.append(
            "Inconclusive: no graded answers were recorded, so authorship cannot be decided."
        )
    else:
        names = [
            decision.get("name")
            for decision in decisions
            if decision.get("verdict") == INCONCLUSIVE and decision.get("name")
        ]
        if names:
            parts.append(
                "Inconclusive: the evidence is thin or ambiguous for %s."
                % ", ".join(names)
            )
        else:
            parts.append(
                "Inconclusive: the evidence is thin or ambiguous, so no authorship is claimed."
            )
    notes = _area_notes(turns, skills)
    if notes:
        parts.append("Skills: %s." % "; ".join(notes))
    if not project_names:
        parts.append("The resume listed no project that could be assessed.")
    return _one_line(" ".join(parts))


def build_report(state):
    """Return the report dict for a finished interview.

    When the state has an evidence store the report is verified last, matching
    the DESIGN 8 interface; a direct caller without a store gets the raw dict.
    """
    projects = _projects(state)
    turns = _turns(state)
    belief = getattr(state, "belief", None)
    store = getattr(state, "store", None)

    decisions = []
    for project in projects:
        decision = project_verdict(project, belief, turns, store)
        decision["name"] = getattr(project, "name", "")
        decision["repo"] = getattr(project, "repo", None)
        decisions.append(decision)

    overall = overall_verdict(decisions)
    if overall in (AUTHOR, NOT_AUTHOR):
        evidence = deciding_evidence(decisions, overall)
    else:
        # An Inconclusive report still explains itself with the first
        # Inconclusive project's resolvable evidence.
        evidence = deciding_evidence(decisions, INCONCLUSIVE)

    project_objects = [
        {
            "name": decision["name"],
            "repo": decision["repo"],
            "verdict": decision["verdict"],
            "evidence": decision["evidence"],
            "deciding_turn": decision.get("deciding_turn"),
            "reason": decision.get("reason"),
        }
        for decision in decisions
    ]
    skills = skill_levels(state)
    job_fit_entries = job_fit(_requirements(state), state)
    heuristics = _heuristics(state)
    manipulation = _manipulation(state)
    engine = _engine(state)
    engine["manipulation"] = manipulation

    report = {
        "verdict": overall,
        "evidence": evidence,
        "summary": _summary(overall, decisions, [project.name for project in projects], turns, skills),
        "projects": project_objects,
        "skills": skills,
        "job_fit": job_fit_entries,
        "heuristics": heuristics,
        "manipulation": manipulation,
        "engine": engine,
    }
    if store is not None:
        report, _downgrades = verify_reply("report", report, store, turns)
    return report
