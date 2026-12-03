"""Search -> verify -> rank orchestration for the bonus sourcing pipeline."""

from __future__ import annotations

from typing import Any, Iterable

from .github_client import (
    GitHubError,
    GitHubNotFound,
    RateLimitError,
    RepoSummary,
    UserSummary,
)
from .models import (
    MUST,
    STATUS_OK,
    STATUS_RATE_LIMITED,
    STATUS_REFUSED,
    Candidate,
    JDAnalysis,
    Repo,
    SourceOutcome,
    to_dict,
)
from .verify import DEFAULT_AS_OF, rank_sort_key, verify_candidate

DEFAULT_MAX_CANDIDATES = 25
MAX_QUERIES = 4
PER_PAGE_SEARCH = 25
PER_PAGE_REPOS = 50


def build_queries(analysis: JDAnalysis) -> tuple[str, ...]:
    """Build constant, deduplicated search queries from must-have terms."""
    ranked: list[str] = []
    for requirement in analysis.requirements_of(MUST):
        for term in requirement.terms:
            if term in ("portfolio", "activity"):
                continue
            if term not in ranked:
                ranked.append(term)
    if not ranked:
        scope = analysis.role_scope.strip().lower()
        ranked = [scope] if scope else ["developer"]
    return tuple(ranked[:MAX_QUERIES])


def _candidate_from_summary(user: UserSummary, repos: Iterable[RepoSummary]) -> Candidate:
    repo_list = list(repos)
    return Candidate(
        login=user.login,
        name=user.name,
        profile_url=user.html_url or f"https://github.com/{user.login}",
        followers=user.followers,
        public_repos=user.public_repos or len(repo_list),
        bio=user.bio,
        repos=tuple(
            Repo(
                name=repo.name,
                language=repo.language,
                topics=repo.topics,
                dependencies=repo.dependencies,
                files=repo.files,
                readme=repo.readme,
                description=repo.description,
                pushed_at=repo.pushed_at,
            )
            for repo in repo_list
        ),
    )


def source(
    analysis: JDAnalysis,
    client: Any,
    *,
    limit: int = 5,
    as_of: str = DEFAULT_AS_OF,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
) -> SourceOutcome:
    """Search public profiles, verify each against the JD, then rank.

    The caller supplies the client, so this function is identical for online
    GitHub runs and fully offline fixture runs.
    """
    if analysis.status != STATUS_OK:
        return SourceOutcome(
            status=STATUS_REFUSED,
            analysis=analysis,
            notes=(analysis.reason or "job description refused",),
        )

    queries = build_queries(analysis)
    notes: list[str] = []
    skipped: list[dict[str, Any]] = []
    seen: dict[str, UserSummary] = {}

    for query in queries:
        try:
            users = client.search_users(query, per_page=PER_PAGE_SEARCH)
        except RateLimitError as error:
            notes.append(f"stopped early: {error}")
            return SourceOutcome(
                status=STATUS_RATE_LIMITED,
                analysis=analysis,
                queries=queries,
                skipped=tuple(skipped),
                notes=tuple(notes),
                requests_made=getattr(client, "requests_made", 0),
            )
        except GitHubError as error:
            skipped.append({"stage": "search", "query": query, "reason": str(error)})
            continue
        for user in users:
            seen.setdefault(user.login, user)

    if not seen:
        notes.append("no public profiles matched the derived queries")

    verifications = []
    stop_reason = ""
    for login in sorted(seen)[:max_candidates]:
        try:
            repos = client.list_repos(login, per_page=PER_PAGE_REPOS)
        except RateLimitError as error:
            stop_reason = f"rate limit stopped repo enumeration at {login}: {error}"
            notes.append(stop_reason)
            break
        except GitHubNotFound as error:
            skipped.append({"stage": "repos", "login": login, "reason": str(error)})
            continue
        except GitHubError as error:
            skipped.append({"stage": "repos", "login": login, "reason": str(error)})
            continue

        candidate = _candidate_from_summary(seen[login], repos)
        verifications.append(verify_candidate(candidate, analysis, as_of=as_of))

    verifications.sort(key=rank_sort_key)
    selected = tuple(verifications[: max(0, limit)])
    status = STATUS_RATE_LIMITED if stop_reason else STATUS_OK
    if stop_reason:
        notes.append("partial result returned; no further requests were made")
    return SourceOutcome(
        status=status,
        analysis=analysis,
        queries=queries,
        candidates=selected,
        skipped=tuple(skipped),
        notes=tuple(notes),
        requests_made=getattr(client, "requests_made", 0),
    )


def outcome_payload(outcome: SourceOutcome) -> dict[str, Any]:
    """JSON-ready result shared by the CLI and the tests."""
    return {
        "status": outcome.status,
        "job_description": to_dict(outcome.analysis),
        "queries": list(outcome.queries),
        "candidates": [to_dict(candidate) for candidate in outcome.candidates],
        "skipped": list(outcome.skipped),
        "notes": list(outcome.notes),
        "requests_made": outcome.requests_made,
    }


__all__ = [
    "build_queries",
    "outcome_payload",
    "source",
]
