"""GitHub public-data clients for the bonus sourcing pipeline.

Two interchangeable clients:

* :class:`GitHubClient` talks to the public GitHub REST API over HTTPS.  It only
  calls JSON API endpoints, never scrapes HTML, sends an explicit User-Agent,
  caps the number of requests/pages, and stops cleanly when the API reports that
  the rate limit is exhausted.
* :class:`OfflineGitHubClient` serves a deterministic local fixture so tests and
  demos need no network at all.

Both return the same small shapes: user summaries and repo summaries.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Mapping

from .lexicon import detect_terms

DEFAULT_BASE_URL = "https://api.github.com"
DEFAULT_USER_AGENT = "ai-interviewer-bonus-sourcing/1.0 (public-data screening)"
MAX_PER_PAGE = 100


class GitHubError(RuntimeError):
    """Any non-rate-limit failure talking to the GitHub API."""


class GitHubNotFound(GitHubError):
    """The requested user or repository does not exist (HTTP 404)."""


class RequestBudgetExceeded(GitHubError):
    """The client hit its own bounded-request ceiling and stopped."""


class RateLimitError(GitHubError):
    """The GitHub rate limit is exhausted; the caller must stop cleanly."""

    def __init__(self, reset_epoch: int | None, message: str = "") -> None:
        self.reset_epoch = reset_epoch
        self.reset_at = (
            datetime.fromtimestamp(reset_epoch, tz=timezone.utc).isoformat()
            if reset_epoch
            else ""
        )
        super().__init__(message or f"GitHub rate limit exhausted; reset at {self.reset_at}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": "rate_limited",
            "reset_epoch": self.reset_epoch,
            "reset_at": self.reset_at,
            "message": str(self),
        }


@dataclass(frozen=True)
class HttpResponse:
    status: int
    headers: Mapping[str, str]
    body: str

    def json(self) -> Any:
        return json.loads(self.body) if self.body else None

    def header(self, name: str) -> str:
        lowered = name.lower()
        for key, value in self.headers.items():
            if key.lower() == lowered:
                return value
        return ""


Transport = Callable[[str, Mapping[str, str]], HttpResponse]


@dataclass
class UrllibTransport:
    """Minimal stdlib transport.  Injectable so tests can fake responses."""

    timeout: float = 10.0

    def __call__(self, url: str, headers: Mapping[str, str]) -> HttpResponse:
        request = urllib.request.Request(url, headers=dict(headers), method="GET")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8", "replace")
                return HttpResponse(response.status, dict(response.headers), body)
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", "replace")
            return HttpResponse(error.code, dict(error.headers or {}), body)


@dataclass(frozen=True)
class RepoSummary:
    name: str
    language: str
    topics: tuple[str, ...]
    description: str
    pushed_at: str
    stars: int
    dependencies: tuple[str, ...] = ()
    files: tuple[str, ...] = ()
    readme: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "language": self.language,
            "topics": list(self.topics),
            "description": self.description,
            "pushed_at": self.pushed_at,
            "stars": self.stars,
            "dependencies": list(self.dependencies),
            "files": list(self.files),
            "readme": self.readme,
        }


@dataclass(frozen=True)
class UserSummary:
    login: str
    html_url: str = ""
    followers: int = 0
    public_repos: int = 0
    name: str = ""
    bio: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "login": self.login,
            "html_url": self.html_url,
            "followers": self.followers,
            "public_repos": self.public_repos,
            "name": self.name,
            "bio": self.bio,
        }


def _repo_from_api(item: Mapping[str, Any]) -> RepoSummary:
    topics = item.get("topics") or []
    return RepoSummary(
        name=str(item.get("name", "")),
        language=str(item.get("language") or ""),
        topics=tuple(sorted(str(t) for t in topics)),
        description=str(item.get("description") or ""),
        pushed_at=str(item.get("pushed_at") or ""),
        stars=int(item.get("stargazers_count") or 0),
    )


class GitHubClient:
    """Bounded client for the public GitHub JSON API."""

    def __init__(
        self,
        token: str | None = None,
        *,
        transport: Transport | None = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 10.0,
        user_agent: str = DEFAULT_USER_AGENT,
        max_requests: int = 30,
        per_page: int = 20,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._token = token
        self._transport = transport or UrllibTransport(timeout=timeout)
        self._user_agent = user_agent
        self._max_requests = max_requests
        self._per_page = min(max(1, per_page), MAX_PER_PAGE)
        self._clock = clock
        self.requests_made = 0
        self._exhausted_until: int | None = None

    # -- internals ---------------------------------------------------------
    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": self._user_agent,
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _request(self, path: str, params: Mapping[str, Any]) -> Any:
        if self._exhausted_until and self._clock() < self._exhausted_until:
            raise RateLimitError(self._exhausted_until, "rate limit already exhausted")
        if self.requests_made >= self._max_requests:
            raise RequestBudgetExceeded(
                f"request budget of {self._max_requests} exhausted"
            )

        query = urllib.parse.urlencode(
            {key: value for key, value in params.items() if value is not None}
        )
        url = f"{self._base_url}{path}" + (f"?{query}" if query else "")
        self.requests_made += 1
        response = self._transport(url, self._headers())

        remaining = response.header("X-RateLimit-Remaining")
        reset_header = response.header("X-RateLimit-Reset")
        retry_after = response.header("Retry-After")

        reset_epoch: int | None = None
        if reset_header:
            try:
                reset_epoch = int(reset_header)
            except ValueError:
                reset_epoch = None

        if remaining == "0":
            self._exhausted_until = reset_epoch or int(self._clock()) + 60

        if response.status == 404:
            raise GitHubNotFound(f"GitHub resource not found: GET {path}")
        if response.status in (403, 429):
            body = response.body.lower()
            is_rate_limit = (
                remaining == "0"
                or response.status == 429
                or "rate limit" in body
                or "secondary rate limit" in body
            )
            if is_rate_limit:
                if reset_epoch is None and retry_after:
                    try:
                        reset_epoch = int(self._clock()) + int(retry_after)
                    except ValueError:
                        reset_epoch = None
                if reset_epoch:
                    self._exhausted_until = reset_epoch
                raise RateLimitError(reset_epoch)
            raise GitHubError(f"GitHub API error {response.status}: GET {path}")
        if response.status >= 400:
            raise GitHubError(f"GitHub API error {response.status}: GET {path}")

        try:
            return response.json()
        except ValueError as error:
            raise GitHubError(f"GitHub API returned invalid JSON for GET {path}") from error

    # -- public API --------------------------------------------------------
    def search_users(self, query: str, per_page: int | None = None) -> list[UserSummary]:
        page_size = min(per_page or self._per_page, MAX_PER_PAGE)
        payload = self._request(
            "/search/users", {"q": query, "per_page": page_size, "page": 1}
        )
        items = payload.get("items", []) if isinstance(payload, dict) else []
        users: list[UserSummary] = []
        for item in items:
            login = item.get("login")
            if not login:
                continue
            users.append(
                UserSummary(
                    login=str(login),
                    html_url=str(item.get("html_url") or ""),
                )
            )
        return users

    def list_repos(self, login: str, per_page: int | None = None) -> list[RepoSummary]:
        page_size = min(per_page or self._per_page, MAX_PER_PAGE)
        encoded = urllib.parse.quote(login, safe="")
        payload = self._request(
            f"/users/{encoded}/repos",
            {
                "per_page": page_size,
                "page": 1,
                "sort": "pushed",
                "direction": "desc",
                "type": "owner",
            },
        )
        items = payload if isinstance(payload, list) else []
        return [_repo_from_api(item) for item in items]


class OfflineGitHubClient:
    """Deterministic fixture-backed client used by tests and offline demos."""

    def __init__(self, pool: str | Mapping[str, Any]) -> None:
        if isinstance(pool, str):
            with open(pool, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        else:
            payload = pool
        self._users: dict[str, dict[str, Any]] = {}
        for user in payload.get("users", []):
            login = str(user.get("login", "")).strip()
            if login:
                self._users[login] = user
        self.requests_made = 0

    def _user_repos(self, login: str) -> list[RepoSummary]:
        user = self._users.get(login, {})
        repos = []
        for item in user.get("repos", []):
            repos.append(
                RepoSummary(
                    name=str(item.get("name", "")),
                    language=str(item.get("language") or ""),
                    topics=tuple(sorted(str(t) for t in item.get("topics", []))),
                    description=str(item.get("description") or ""),
                    pushed_at=str(item.get("pushed_at") or ""),
                    stars=int(item.get("stars") or 0),
                    dependencies=tuple(
                        sorted(str(d) for d in item.get("dependencies", []))
                    ),
                    files=tuple(sorted(str(f) for f in item.get("files", []))),
                    readme=str(item.get("readme") or ""),
                )
            )
        return repos

    def _score(self, query: str, user: Mapping[str, Any]) -> int:
        terms = set(detect_terms(query))
        lowered = query.lower().strip()
        haystack = " ".join(
            [
                str(user.get("bio", "")),
                " ".join(str(s) for s in user.get("skills", [])),
                " ".join(
                    " ".join(
                        [
                            str(repo.get("language", "")),
                            " ".join(str(t) for t in repo.get("topics", [])),
                            " ".join(str(d) for d in repo.get("dependencies", [])),
                            str(repo.get("description", "")),
                        ]
                    )
                    for repo in user.get("repos", [])
                ),
            ]
        ).lower()
        score = sum(1 for term in terms if term in set(detect_terms(haystack)))
        if lowered and lowered in haystack:
            score += 1
        return score

    def search_users(self, query: str, per_page: int | None = None) -> list[UserSummary]:
        self.requests_made += 1
        scored = [
            (self._score(query, user), str(user["login"]), user)
            for user in self._users.values()
        ]
        matches = [item for item in scored if item[0] > 0]
        matches.sort(key=lambda item: (-item[0], item[1]))
        limit = per_page or len(matches)
        results: list[UserSummary] = []
        for _, login, user in matches[:limit]:
            results.append(
                UserSummary(
                    login=login,
                    html_url=str(user.get("html_url") or f"https://github.com/{login}"),
                    followers=int(user.get("followers") or 0),
                    public_repos=int(
                        user.get("public_repos") or len(user.get("repos", []))
                    ),
                    name=str(user.get("name") or ""),
                    bio=str(user.get("bio") or ""),
                )
            )
        return results

    def list_repos(self, login: str, per_page: int | None = None) -> list[RepoSummary]:
        self.requests_made += 1
        if login not in self._users:
            raise GitHubNotFound(f"offline fixture has no user {login!r}")
        repos = self._user_repos(login)
        repos.sort(key=lambda repo: repo.name)
        return repos[: per_page or len(repos)]


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_USER_AGENT",
    "GitHubClient",
    "GitHubError",
    "GitHubNotFound",
    "HttpResponse",
    "OfflineGitHubClient",
    "RateLimitError",
    "RepoSummary",
    "RequestBudgetExceeded",
    "UrllibTransport",
    "UserSummary",
]
