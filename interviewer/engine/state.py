"""Frozen interview records and the mutable interview state (DESIGN section 3).

``QuestionCandidate`` and ``TurnRecord`` are frozen because every field is set
once when the record is created.  ``InterviewState`` is mutable: it is the one
explicit state object the policy and the reply builders read and update.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

AREAS = ("ownership", "understanding", "design_reasoning", "job_fit")
SKILL_AREAS = ("ownership", "understanding", "design_reasoning")
AREA_ORDER = {
    "ownership": 0,
    "understanding": 1,
    "design_reasoning": 2,
    "job_fit": 3,
}


@dataclass(frozen=True)
class QuestionCandidate(object):
    """One anchored question in the deterministic bank."""

    id: str
    project: str
    area: str
    target_level: int
    template_id: str
    question: str
    reason: str
    anchor: Optional[dict] = None
    answer_key: Tuple[str, ...] = ()
    requirement_ids: Tuple[str, ...] = ()
    relevance_rank: int = 0
    follow_up: Optional[str] = None
    quirk: bool = False

    def sort_key(self):
        return (
            self.relevance_rank,
            AREA_ORDER.get(self.area, 99),
            self.target_level,
            self.template_id,
        )


@dataclass(frozen=True)
class TurnRecord(object):
    """One asked question and, once recorded, its answer and grade."""

    turn: int
    question: str
    area: str
    project: str
    target_level: int
    source: str = "suggested"
    answer: str = ""
    grade: Optional[dict] = None
    quote: str = ""
    flags: Tuple[dict, ...] = ()
    manipulation: bool = False
    anchor: Optional[dict] = None
    answer_key: Tuple[str, ...] = ()
    requirement_ids: Tuple[str, ...] = ()
    follow_up: Optional[str] = None
    # True when the question is a repository-specific quirk probe
    # (surprisal/mutation/commit/commitment); the belief update gives it the
    # reader-vs-AI-assist likelihood columns.
    quirk: bool = False


@dataclass
class InterviewState(object):
    """The mutable state machine shared by ``suggest``, ``asked`` and ``record``."""

    mode: str = "copilot"
    asked_count: int = 0
    turns: List[TurnRecord] = field(default_factory=list)
    pending: Optional[TurnRecord] = None
    asked_ids: List[str] = field(default_factory=list)
    asked_texts: List[str] = field(default_factory=list)
    closed_levels: Dict[Tuple[str, str], int] = field(default_factory=dict)
    flags: Tuple[dict, ...] = ()
    last_best_eig: Optional[float] = None
    early_stop: bool = False
    # Set only by the ai_only value-of-information stop (Milestone 7 R3), so
    # ``suggest()`` can say why the interview ended.
    voi_stop: bool = False
    store: Optional[object] = None

    @property
    def answered_turns(self):
        return tuple(
            turn for turn in self.turns if isinstance(turn.answer, str) and turn.answer.strip()
        )

    @property
    def answered(self):
        return bool(self.answered_turns)

    def close_level(self, project, area, target_level):
        """A fail closes higher levels for that project and area."""
        key = (project, area)
        current = self.closed_levels.get(key)
        if current is None or int(target_level) > current:
            self.closed_levels[key] = int(target_level)

    def level_closed(self, project, area, target_level):
        closed = self.closed_levels.get((project, area))
        return closed is not None and int(target_level) > int(closed)
