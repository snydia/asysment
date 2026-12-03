"""Requirement verification against public repository evidence.

For every requirement the verifier looks for a concrete, auditable locator
(repository, API field, path) in the candidate's public repos.  It never claims
that something is absent: no evidence means ``unverified``.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any, Iterable, Mapping

from .lexicon import (
    ALL_ALIASES,
    canonical_language,
    contains_alias,
    dependency_term,
    manifest_term,
)
from .models import (
    MUST,
    NICE,
    UNVERIFIED,
    VERIFIED,
    Candidate,
    Evidence,
    JDAnalysis,
    Repo,
    Requirement,
    RequirementResult,
    Verification,
)

DEFAULT_AS_OF = "2026-12-03"
ACTIVE_WINDOW_DAYS = 365
PORTFOLIO_MIN_REPOS = 2


def _as_date(value: str | date | None) -> date:
    if isinstance(value, date):
        return value
    raw = value or DEFAULT_AS_OF
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        parsed = datetime.strptime(raw[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.date()


def _terms_mentioned(term: str, text: str) -> bool:
    if not text:
        return False
    for alias in ALL_ALIASES.get(term, (term,)):
        if contains_alias(text, alias):
            return True
    return False


def _repo_evidence(term: str, repo: Repo) -> list[Evidence]:
    evidence: list[Evidence] = []

    language = canonical_language(repo.language)
    if language and language == term:
        evidence.append(
            Evidence(
                repo=repo.name,
                field="language",
                path="",
                detail=f"repo language is {repo.language}",
            )
        )

    for topic in repo.topics:
        if _terms_mentioned(term, topic) or canonical_language(topic) == term:
            evidence.append(
                Evidence(
                    repo=repo.name,
                    field="topics",
                    path=topic,
                    detail=f"repo topic {topic!r} matches {term}",
                )
            )
            break

    for dependency in repo.dependencies:
        if dependency_term(dependency) == term or _terms_mentioned(term, dependency):
            evidence.append(
                Evidence(
                    repo=repo.name,
                    field="dependencies",
                    path=dependency,
                    detail=f"declared dependency {dependency!r} matches {term}",
                )
            )
            break

    for path in repo.files:
        implied = manifest_term(path)
        if implied == term or (term == "docker" and contains_alias(path, "docker")):
            evidence.append(
                Evidence(
                    repo=repo.name,
                    field="manifest",
                    path=path,
                    detail=f"build/dependency manifest {path!r} matches {term}",
                )
            )
            break

    if term == "testing":
        paths = repo.test_paths
        if paths:
            evidence.append(
                Evidence(
                    repo=repo.name,
                    field="tests",
                    path=paths[0],
                    detail=f"test file or directory {paths[0]!r} exists",
                )
            )

    if term == "ci":
        paths = repo.ci_paths
        if paths:
            evidence.append(
                Evidence(
                    repo=repo.name,
                    field="ci",
                    path=paths[0],
                    detail=f"CI configuration {paths[0]!r} exists",
                )
            )

    for field_name, text in (("readme", repo.readme), ("description", repo.description)):
        if _terms_mentioned(term, text):
            evidence.append(
                Evidence(
                    repo=repo.name,
                    field=field_name,
                    path="",
                    detail=f"repo {field_name} mentions {term}",
                )
            )

    return evidence


def _term_evidence(
    term: str,
    candidate: Candidate,
    repos: Iterable[Repo],
    as_of: date,
) -> list[Evidence]:
    if term == "portfolio":
        if candidate.public_repos >= PORTFOLIO_MIN_REPOS:
            return [
                Evidence(
                    repo="<profile>",
                    field="public_repos",
                    path="",
                    detail=(
                        f"profile lists {candidate.public_repos} public repositories "
                        f"(threshold {PORTFOLIO_MIN_REPOS})"
                    ),
                )
            ]
        return []

    if term == "activity":
        evidence: list[Evidence] = []
        for repo in repos:
            if not repo.pushed_at:
                continue
            try:
                pushed = _as_date(repo.pushed_at)
            except ValueError:
                continue
            if (as_of - pushed).days <= ACTIVE_WINDOW_DAYS:
                evidence.append(
                    Evidence(
                        repo=repo.name,
                        field="pushed_at",
                        path="",
                        detail=f"last push {pushed.isoformat()} is within {ACTIVE_WINDOW_DAYS} days",
                    )
                )
        return evidence

    evidence = []
    for repo in repos:
        evidence.extend(_repo_evidence(term, repo))
    return evidence


def _dedupe_evidence(items: Iterable[Evidence]) -> tuple[Evidence, ...]:
    seen: set[tuple[str, str, str]] = set()
    out: list[Evidence] = []
    for item in items:
        key = (item.repo, item.field, item.path)
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    out.sort(key=lambda item: (item.repo, item.field, item.path))
    return tuple(out)


def _recent_repo_count(repos: Iterable[Repo], as_of: date) -> int:
    count = 0
    for repo in repos:
        if not repo.pushed_at:
            continue
        try:
            pushed = _as_date(repo.pushed_at)
        except ValueError:
            continue
        if (as_of - pushed).days <= ACTIVE_WINDOW_DAYS:
            count += 1
    return count


def _evaluate_requirement(
    requirement: Requirement,
    candidate: Candidate,
    repos: tuple[Repo, ...],
    as_of: date,
) -> RequirementResult:
    if not requirement.verifiable:
        return RequirementResult(
            requirement_id=requirement.id,
            kind=requirement.kind,
            status=UNVERIFIED,
        )

    per_term: list[Evidence] = []
    matched_terms: list[str] = []
    for term in requirement.terms:
        found = _term_evidence(term, candidate, repos, as_of)
        if found:
            matched_terms.append(term)
            per_term.extend(found)

    evidence = _dedupe_evidence(per_term)
    return RequirementResult(
        requirement_id=requirement.id,
        kind=requirement.kind,
        status=VERIFIED if evidence else UNVERIFIED,
        terms_matched=tuple(sorted(matched_terms)),
        evidence=evidence,
    )


def _coverage(verified: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return round(verified / total, 4)


def verify_candidate(
    candidate: Candidate,
    analysis: JDAnalysis,
    *,
    as_of: str | date = DEFAULT_AS_OF,
) -> Verification:
    """Verify one candidate against an already-analysed job description."""
    reference = _as_date(as_of)
    repos = tuple(candidate.repos)
    verifiable_ids = {
        requirement.id for requirement in analysis.requirements if requirement.verifiable
    }
    results = tuple(
        _evaluate_requirement(requirement, candidate, repos, reference)
        for requirement in analysis.requirements
    )

    must_results = [
        result
        for result in results
        if result.kind == MUST and result.requirement_id in verifiable_ids
    ]
    nice_results = [
        result
        for result in results
        if result.kind == NICE and result.requirement_id in verifiable_ids
    ]
    must_total = len(must_results)
    nice_total = len(nice_results)
    must_verified = sum(1 for result in must_results if result.status == VERIFIED)
    nice_verified = sum(1 for result in nice_results if result.status == VERIFIED)
    unverifiable = tuple(
        requirement.id for requirement in analysis.requirements if not requirement.verifiable
    )

    recent = _recent_repo_count(repos, reference)
    rank_key = (
        float(must_verified),
        float(nice_verified),
        _coverage(must_verified, must_total),
        _coverage(nice_verified, nice_total),
        float(recent),
        float(candidate.public_repos),
    )

    explanation = [
        f"must-have coverage {must_verified}/{must_total}; "
        f"good-to-have coverage {nice_verified}/{nice_total}",
        f"repos scanned: {len(repos)}; active in last {ACTIVE_WINDOW_DAYS} days: {recent}",
        f"rank_key {list(rank_key)} (ordering only, not a hiring score)",
    ]
    for requirement, result in zip(analysis.requirements, results):
        if result.status == VERIFIED:
            first = result.evidence[0]
            locator = f"{first.repo}:{first.field}"
            if first.path:
                locator += f"/{first.path}"
            explanation.append(
                f"{requirement.id} [{requirement.kind}] verified via {locator}"
            )
        elif requirement.verifiable:
            explanation.append(
                f"{requirement.id} [{requirement.kind}] unverified: no public evidence "
                "found (not a negative claim)"
            )
        else:
            explanation.append(
                f"{requirement.id} [{requirement.kind}] unverifiable from public repo "
                "metadata"
            )

    return Verification(
        login=candidate.login,
        profile_url=candidate.profile_url,
        public_repos=candidate.public_repos,
        must_total=must_total,
        must_verified=must_verified,
        must_coverage=_coverage(must_verified, must_total),
        nice_total=nice_total,
        nice_verified=nice_verified,
        nice_coverage=_coverage(nice_verified, nice_total),
        unverifiable=unverifiable,
        requirements=results,
        rank_key=rank_key,
        explanation=tuple(explanation),
        repos_scanned=len(repos),
    )


def repo_from_mapping(item: Mapping[str, Any]) -> Repo:
    return Repo(
        name=str(item.get("name", "")),
        language=str(item.get("language") or ""),
        topics=tuple(sorted(str(t) for t in item.get("topics", []) or [])),
        dependencies=tuple(sorted(str(d) for d in item.get("dependencies", []) or [])),
        files=tuple(sorted(str(f) for f in item.get("files", []) or [])),
        readme=str(item.get("readme") or ""),
        description=str(item.get("description") or ""),
        pushed_at=str(item.get("pushed_at") or ""),
    )


def candidate_from_mapping(profile: Mapping[str, Any]) -> Candidate:
    repos = tuple(repo_from_mapping(item) for item in profile.get("repos", []) or [])
    login = str(profile.get("login", ""))
    return Candidate(
        login=login,
        name=str(profile.get("name") or ""),
        profile_url=str(profile.get("html_url") or profile.get("profile_url") or f"https://github.com/{login}"),
        followers=int(profile.get("followers") or 0),
        public_repos=int(profile.get("public_repos") or len(repos)),
        bio=str(profile.get("bio") or ""),
        repos=repos,
    )


def rank_sort_key(verification: Verification) -> tuple[Any, ...]:
    """Descending rank key, then login ascending, for stable ordering."""
    return tuple(-value for value in verification.rank_key) + (verification.login,)
