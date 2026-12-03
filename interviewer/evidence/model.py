"""Frozen records used across the interviewer modules (DESIGN section 3).

All records are sorted by a declared key before they are stored, and lists are
never emitted in set or dict iteration order.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Evidence(object):
    """One evidence object.  ``kind`` is emitted as the key ``type``."""

    kind: str
    repo: Optional[str] = None
    path: Optional[str] = None
    start_line: Optional[int] = None
    end_line: Optional[int] = None
    commit: Optional[str] = None
    turn: Optional[int] = None
    quote: Optional[str] = None

    def to_json(self):
        item = {"type": self.kind}
        for name in ("repo", "path", "start_line", "end_line", "commit", "turn", "quote"):
            value = getattr(self, name)
            if value is not None:
                item[name] = value
        return item


@dataclass(frozen=True)
class Claim(object):
    project: str
    text: str
    status: str
    claim_type: str = "other"
    resume_quote: Optional[str] = None
    evidence: Tuple[Evidence, ...] = ()
    check: str = ""

    def to_json(self):
        item = {
            "claim": self.text,
            "status": self.status,
            "evidence": [evidence.to_json() for evidence in self.evidence],
        }
        if self.claim_type:
            item["type"] = self.claim_type
        return item


@dataclass(frozen=True)
class Statement(object):
    text: str
    evidence: Tuple[Evidence, ...] = ()

    def to_json(self):
        return {
            "text": self.text,
            "evidence": [evidence.to_json() for evidence in self.evidence],
        }


@dataclass(frozen=True)
class Project(object):
    name: str
    repo: Optional[str]
    resume_order: int
    overview: str
    relevance: str
    build: Optional["BuildSignal"] = None
    history: Optional["HistoryFeatures"] = None
    index: Optional["CodeIndex"] = None
    claims: Tuple[Claim, ...] = ()
    statements: Tuple[Statement, ...] = ()
    required: bool = False
    identity: Optional[object] = None
    section_text: str = ""
    facts: Tuple[object, ...] = ()
    extra: bool = False
    facts_map: Dict[str, object] = field(default_factory=dict)
    relevance_score: Optional[object] = None

    @property
    def build_status(self):
        if self.repo is None or self.build is None:
            return "unknown"
        return self.build.status


@dataclass(frozen=True)
class ArtifactFact(object):
    kind: str
    path: str
    line: int = 1
    detail: str = ""

    def to_json(self):
        return {"kind": self.kind, "path": self.path, "line": self.line, "detail": self.detail}


@dataclass(frozen=True)
class BuildSignal(object):
    repo: str
    status: str
    build_exit_code: Optional[int]
    run_exit_code: Optional[int]
    build_command: str = ""
    environment: str = ""
    log_path: Optional[str] = None
    run_output_path: Optional[str] = None
    log_text: str = ""
    run_output_text: str = ""

    def to_json(self):
        return {
            "repo": self.repo,
            "status": self.status,
            "build_exit_code": self.build_exit_code,
            "run_exit_code": self.run_exit_code,
        }


@dataclass(frozen=True)
class HistoryFeatures(object):
    repo: str
    ok: bool = False
    commit_count: int = 0
    candidate_commits: int = 0
    commit_share: Optional[float] = None
    line_share: Optional[float] = None
    first_date: Optional[str] = None
    last_date: Optional[str] = None
    span_days: Optional[int] = None
    bulk_ratio: Optional[float] = None
    test_coevolution: Optional[float] = None
    merge_count: int = 0
    latest_commit: Optional[str] = None
    file_count: int = 0
    languages: Tuple[Tuple[str, int], ...] = ()

    def to_json(self):
        return {
            "repo": self.repo,
            "ok": self.ok,
            "commit_count": self.commit_count,
            "commit_share": self.commit_share,
            "line_share": self.line_share,
            "span_days": self.span_days,
            "bulk_ratio": self.bulk_ratio,
            "test_coevolution": self.test_coevolution,
            "merge_count": self.merge_count,
        }


@dataclass(frozen=True)
class Symbol(object):
    name: str
    kind: str
    start_line: int
    end_line: int
    path: str

    def to_json(self):
        return {
            "name": self.name,
            "kind": self.kind,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "path": self.path,
        }


@dataclass(frozen=True)
class ImportFact(object):
    module: str
    path: str
    line: int


@dataclass(frozen=True)
class TestCase(object):
    # Not a pytest test class: pytest must not try to collect this data record.
    __test__ = False

    name: str
    path: str
    line: int

    def to_json(self):
        return {"name": self.name, "path": self.path, "line": self.line}


@dataclass(frozen=True)
class CodeIndex(object):
    repo: str
    files: Tuple[str, ...] = ()
    languages: Tuple[Tuple[str, int], ...] = ()
    symbols: Tuple[Symbol, ...] = ()
    imports: Tuple[ImportFact, ...] = ()
    tests: Tuple[TestCase, ...] = ()
    branch_count: int = 0
    comment_spans: Tuple[Tuple[str, int, int], ...] = ()
    errors: bool = False
    error_ratio: float = 0.0

    def test_count(self):
        return len(self.tests)

    def language_counts(self):
        return dict(self.languages)


@dataclass(frozen=True)
class Decision(object):
    value: object
    evidence: Tuple[Evidence, ...] = ()

    def to_json(self):
        return {"value": self.value, "evidence": [item.to_json() for item in self.evidence]}


@dataclass(frozen=True)
class HeuristicResult(object):
    name: str
    key: str
    raw_value: object
    threshold: object
    verdict: str
    source: str

    def to_json(self):
        return {
            "name": self.name,
            "raw_value": "n/a" if self.raw_value is None else self.raw_value,
            "threshold": "n/a" if self.threshold is None else self.threshold,
            "verdict": self.verdict,
            "source": self.source,
        }


@dataclass(frozen=True)
class Downgrade(object):
    where: str
    message: str


@dataclass(frozen=True)
class Dossier(object):
    resume: object
    requirements: Tuple[object, ...] = ()
    projects: Tuple[Project, ...] = ()
    builds: Dict[str, BuildSignal] = field(default_factory=dict)
    flags: Tuple[object, ...] = ()
    extra_repos: Tuple[str, ...] = ()
