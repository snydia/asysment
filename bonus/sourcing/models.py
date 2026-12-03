"""Frozen data types for the isolated bonus sourcing pipeline.

The pipeline is deliberately independent of ``interviewer``, ``harness`` and
``copilot.py``.  These dataclasses are the whole contract between the stage
modules (JD analysis, GitHub client, verification, pipeline, CLI).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DISCLAIMER = (
    "Sourcing and screening aid only, not a hiring decision. "
    "Coverage reflects public evidence found by an automated check and is not "
    "a judgement about a person. Missing evidence is reported as unverified, "
    "never as a negative claim."
)

STATUS_OK = "ok"
STATUS_REFUSED = "refused"
STATUS_RATE_LIMITED = "rate_limited"

VERIFIED = "verified"
UNVERIFIED = "unverified"

MUST = "must"
NICE = "nice"


@dataclass(frozen=True)
class Requirement:
    id: str
    text: str
    kind: str
    terms: tuple[str, ...]
    verifiable: bool
    section: str
    modality: str
    evidence_quote: str


@dataclass(frozen=True)
class JDAnalysis:
    status: str
    source: str
    reason: str = ""
    signals: tuple[str, ...] = ()
    role_scope: str = ""
    requirements: tuple[Requirement, ...] = ()

    @property
    def refused(self) -> bool:
        return self.status == STATUS_REFUSED

    def requirements_of(self, kind: str) -> tuple[Requirement, ...]:
        return tuple(r for r in self.requirements if r.kind == kind)


@dataclass(frozen=True)
class Repo:
    name: str
    language: str = ""
    topics: tuple[str, ...] = ()
    dependencies: tuple[str, ...] = ()
    files: tuple[str, ...] = ()
    readme: str = ""
    description: str = ""
    pushed_at: str = ""

    @property
    def test_paths(self) -> tuple[str, ...]:
        from .lexicon import is_test_path

        return tuple(sorted(p for p in self.files if is_test_path(p)))

    @property
    def ci_paths(self) -> tuple[str, ...]:
        from .lexicon import is_ci_path

        return tuple(sorted(p for p in self.files if is_ci_path(p)))


@dataclass(frozen=True)
class Candidate:
    login: str
    name: str = ""
    profile_url: str = ""
    followers: int = 0
    public_repos: int = 0
    bio: str = ""
    repos: tuple[Repo, ...] = ()

    def with_repos(self, repos: tuple[Repo, ...]) -> "Candidate":
        return Candidate(
            login=self.login,
            name=self.name,
            profile_url=self.profile_url,
            followers=self.followers,
            public_repos=self.public_repos,
            bio=self.bio,
            repos=repos,
        )


@dataclass(frozen=True)
class Evidence:
    repo: str
    field: str
    path: str
    detail: str


@dataclass(frozen=True)
class RequirementResult:
    requirement_id: str
    kind: str
    status: str
    terms_matched: tuple[str, ...] = ()
    evidence: tuple[Evidence, ...] = ()


@dataclass(frozen=True)
class Verification:
    login: str
    profile_url: str
    public_repos: int
    must_total: int
    must_verified: int
    must_coverage: float
    nice_total: int
    nice_verified: int
    nice_coverage: float
    unverifiable: tuple[str, ...] = ()
    requirements: tuple[RequirementResult, ...] = ()
    rank_key: tuple[float, ...] = ()
    explanation: tuple[str, ...] = ()
    repos_scanned: int = 0

    @property
    def must_requirement_results(self) -> tuple[RequirementResult, ...]:
        return tuple(r for r in self.requirements if r.kind == MUST)


@dataclass(frozen=True)
class SourceOutcome:
    status: str
    analysis: JDAnalysis
    queries: tuple[str, ...] = ()
    candidates: tuple[Verification, ...] = ()
    skipped: tuple[dict[str, Any], ...] = ()
    notes: tuple[str, ...] = ()
    requests_made: int = 0

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK


def _jsonable(value: Any) -> Any:
    """Recursively turn dataclasses/tuples into JSON-friendly values."""
    if hasattr(value, "__dataclass_fields__"):
        return {k: _jsonable(getattr(value, k)) for k in value.__dataclass_fields__}
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    return value


def to_dict(value: Any) -> Any:
    return _jsonable(value)
