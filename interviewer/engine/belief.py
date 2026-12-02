"""Belief state: authorship log-odds, level distributions and coverage.

The arithmetic is the declared DESIGN section 5.3 model.  Every constant is
read from :mod:`interviewer.heuristics`; nothing that changes a decision is
hard-coded here.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from ..heuristics import constant_value
from .state import AREAS, SKILL_AREAS

PASS = "pass"
PARTIAL = "partial"
FAIL = "fail"
OUTCOMES = (PASS, PARTIAL, FAIL)

COVERAGE_STATES = ("not_discussed", "discussed", "covered")

_LLR_IDENTITY_HIGH = constant_value("llr_identity_high", 0.6)
_LLR_IDENTITY_MISMATCH = constant_value("llr_identity_mismatch", -0.6)
_LLR_BULK = constant_value("llr_bulk_commit", -0.4)
_LLR_SPAN = constant_value("llr_commit_span", 0.3)
_LLR_TESTS = constant_value("llr_test_coevolution", 0.2)
_LLR_CONTRADICTED = constant_value("llr_contradicted_claim", -0.4)
_LLR_NOT_AUTHOR = constant_value("llr_not_author", -3.0)
_LLR_PASS_HIGH = constant_value("llr_pass_level_high", 1.30)
_LLR_PASS_ONE = constant_value("llr_pass_level_one", 0.27)
_LLR_PARTIAL = constant_value("llr_partial", -0.69)
_LLR_FAIL = constant_value("llr_fail", -1.97)

_CLIP_LOW = constant_value("prior_clip_low", -1.0)
_CLIP_HIGH = constant_value("prior_clip_high", 1.0)
_IDENTITY_SHARE = constant_value("commit_share", 0.5)
_IDENTITY_MISMATCH_SHARE = constant_value("identity_mismatch_share", 0.1)
_MIN_COMMITS = constant_value("min_commits", 5)
_MIN_SPAN_DAYS = constant_value("min_span_days", 2)
_TEST_COEVOLUTION = constant_value("test_coevolution", 0.3)
_BULK_RATIO = constant_value("bulk_commit_ratio", 0.8)

_MIN_ANSWER_WORDS = constant_value("min_answer_words_authorship", 12)
_AUTHOR_LEVEL_GATE = constant_value("author_level_gate", 2)
_STOP_LEVEL_PROBABILITY = constant_value("stop_level_probability", 0.8)
_VERDICT_LOW = constant_value("verdict_low", 0.15)
_VERDICT_HIGH = constant_value("verdict_high", 0.85)

_COVERAGE_PRIOR = (
    constant_value("coverage_prior_not_discussed", 1.0 / 3.0),
    constant_value("coverage_prior_discussed", 1.0 / 3.0),
    constant_value("coverage_prior_covered", 1.0 / 3.0),
)

_BANDS = {
    "A": (
        constant_value("level_band_a_pass", 0.60),
        constant_value("level_band_a_partial", 0.30),
        constant_value("level_band_a_fail", 0.10),
    ),
    "B": (
        constant_value("level_band_b_pass", 0.25),
        constant_value("level_band_b_partial", 0.45),
        constant_value("level_band_b_fail", 0.30),
    ),
    "C": (
        constant_value("level_band_c_pass", 0.05),
        constant_value("level_band_c_partial", 0.25),
        constant_value("level_band_c_fail", 0.70),
    ),
}

_AUTHORSHIP = {
    "author": (
        constant_value("authorship_pass_author", 0.80),
        constant_value("authorship_partial_author", 0.15),
        constant_value("authorship_fail_author", 0.05),
    ),
    "not_author": (
        constant_value("authorship_pass_not_author", 0.34),
        constant_value("authorship_partial_not_author", 0.30),
        constant_value("authorship_fail_not_author", 0.36),
    ),
}


def sigmoid(value):
    value = float(value)
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    factor = math.exp(value)
    return factor / (1.0 + factor)


def entropy(distribution):
    """Shannon entropy in bits of a probability distribution."""
    total = 0.0
    for probability in distribution:
        probability = float(probability)
        if probability > 0.0:
            total -= probability * math.log(probability, 2.0)
    return total


def level_band(target_level, level_shown):
    """Band A is at/above target, B is one below, C is two or more below."""
    if level_shown >= target_level:
        return "A"
    if level_shown == target_level - 1:
        return "B"
    return "C"


def level_row(target_level, level_shown):
    return _BANDS[level_band(target_level, level_shown)]


def coverage_row(state_index):
    """Likelihood of an outcome for a coverage state (A/B/C bands reuse 5.3)."""
    return _BANDS[("C", "B", "A")[state_index]]


def outcome(grade):
    """Derive ``pass``/``partial``/``fail`` from the closed-enum labels.

    The map is DESIGN section 5.3 and ``fail`` wins.
    """
    grade = grade or {}
    consistency = grade.get("consistency")
    matched = _as_int(grade.get("matched_keys"))
    level = _as_int(grade.get("level_shown"))
    target = _as_int(grade.get("target_level"), 2)
    if (
        consistency == "contradicts_code"
        or consistency == "not_applicable"
        or (consistency == "unsupported" and matched == 0)
        or level == 0
    ):
        return FAIL
    if consistency == "consistent" and level >= target - 1 and matched >= 1:
        return PASS
    if consistency == "consistent" or (consistency == "unsupported" and matched >= 1):
        return PARTIAL
    return FAIL


def _as_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _claim_contradicted(project):
    for claim in getattr(project, "claims", ()) or ():
        if getattr(claim, "status", "") == "contradicted":
            return True
    return False


def _forensic_logodds(project):
    identity = getattr(project, "identity", None)
    level = getattr(identity, "level", "unknown") if identity is not None else "unknown"
    history = getattr(project, "history", None)
    share = getattr(history, "commit_share", None) if history is not None else None
    value = 0.0
    if level == "high" and (share is None or share >= _IDENTITY_SHARE):
        value += _LLR_IDENTITY_HIGH
    if level == "mismatch" and (share is None or share < _IDENTITY_MISMATCH_SHARE):
        value += _LLR_IDENTITY_MISMATCH
    if history is not None:
        bulk = getattr(history, "bulk_ratio", None)
        if bulk is not None and bulk >= _BULK_RATIO:
            value += _LLR_BULK
        count = getattr(history, "commit_count", 0) or 0
        span = getattr(history, "span_days", 0) or 0
        if count >= _MIN_COMMITS and span >= _MIN_SPAN_DAYS:
            value += _LLR_SPAN
        coevolution = getattr(history, "test_coevolution", None)
        if coevolution is not None and coevolution >= _TEST_COEVOLUTION:
            value += _LLR_TESTS
    if _claim_contradicted(project):
        value += _LLR_CONTRADICTED
    return value


def _clip(value):
    return max(float(_CLIP_LOW), min(float(_CLIP_HIGH), float(value)))


def _normalise(distribution):
    total = sum(distribution)
    if total <= 0.0:
        size = len(distribution)
        return [1.0 / size] * size
    return [value / total for value in distribution]


def _posterior_level(prior, likelihood):
    posterior = [p * q for p, q in zip(prior, likelihood)]
    return _normalise(posterior)


def _likelihood_columns(row):
    """Turn one ``(pass, partial, fail)`` row into three per-level rows."""
    return tuple((row[0], row[1], row[2]) for _ in range(5))


@dataclass
class Belief(object):
    project_names: Tuple[str, ...] = ()
    authorship_logodds: Dict[str, float] = field(default_factory=dict)
    forensic_negative: Dict[str, bool] = field(default_factory=dict)
    self_disclosure: Dict[str, bool] = field(default_factory=dict)
    level_dist: Dict[str, List[float]] = field(default_factory=dict)
    coverage: Dict[str, List[float]] = field(default_factory=dict)
    requirement_ids: Tuple[str, ...] = ()
    last_best_eig: Optional[float] = None

    @classmethod
    def from_projects(cls, projects, requirements=()):
        projects = list(projects or ())
        names = tuple(getattr(project, "name", "") for project in projects)
        logodds = {}
        negative = {}
        for project in projects:
            name = getattr(project, "name", "")
            raw = _forensic_logodds(project)
            logodds[name] = _clip(raw)
            negative[name] = raw < 0.0
        level_dist = dict(
            (area, [0.2, 0.2, 0.2, 0.2, 0.2]) for area in AREAS
        )
        requirement_ids = tuple(
            getattr(requirement, "id", "") for requirement in requirements or ()
        )
        coverage = dict((rid, list(_COVERAGE_PRIOR)) for rid in requirement_ids if rid)
        return cls(
            project_names=names,
            authorship_logodds=logodds,
            forensic_negative=negative,
            self_disclosure=dict((name, False) for name in names),
            level_dist=level_dist,
            coverage=coverage,
            requirement_ids=requirement_ids,
        )

    # -- reads ---------------------------------------------------------
    def posterior(self, project):
        return sigmoid(self.authorship_logodds.get(project, 0.0))

    def coverage_entropy(self, requirement_id):
        distribution = self.coverage.get(requirement_id)
        if distribution is None:
            return entropy(_COVERAGE_PRIOR)
        return entropy(distribution)

    def level_probability(self, area):
        distribution = self.level_dist.get(area) or [0.2] * 5
        return max(distribution)

    def area_decided(self, area):
        return self.level_probability(area) >= _STOP_LEVEL_PROBABILITY

    def best_level(self, area):
        if not self.area_decided(area):
            return None
        distribution = self.level_dist.get(area) or [0.2] * 5
        best = 0
        for index in range(1, len(distribution)):
            if distribution[index] > distribution[best]:
                best = index
        return best

    def ensure_requirement(self, requirement_id):
        if requirement_id and requirement_id not in self.coverage:
            self.coverage[requirement_id] = list(_COVERAGE_PRIOR)
        return self.coverage.get(requirement_id)

    def outcome(self, grade):
        return outcome(grade)

    def authorship_outcome_marginal(self, project):
        """``P(y)`` for the linked project under the declared likelihoods."""
        probability = self.posterior(project)
        author = _AUTHORSHIP["author"]
        not_author = _AUTHORSHIP["not_author"]
        return tuple(
            probability * author[index] + (1.0 - probability) * not_author[index]
            for index in range(3)
        )

    # -- updates -------------------------------------------------------
    def update(self, grade):
        grade = dict(grade or {})
        project = grade.get("project")
        area = grade.get("area")
        target = _as_int(grade.get("target_level"), 2)
        shown = _as_int(grade.get("level_shown"))
        answer_words = grade.get("answer_words")
        if answer_words is None:
            answer_words = 1 if grade.get("counts_for_authorship") else 0
        answer_words = _as_int(answer_words)
        result = outcome(grade)
        grade["outcome"] = result
        disclosure = grade.get("self_disclosure") == "not_author"
        contradicts = grade.get("consistency") == "contradicts_code"
        matched = _as_int(grade.get("matched_keys"))

        # An empty answer is not evidence about level, coverage or authorship;
        # it only reaches the fail-close hook.
        if answer_words <= 0:
            self._close_on_fail(project, area, target, grade, result)
            return result

        # Level: Bayes update only when the turn carries affirmative level
        # evidence.  A bare unsupported fail (no key matched) is not evidence
        # about the candidate's level, so it must not push the distribution
        # down.
        affirmative = matched >= 1 or contradicts or disclosure
        if answer_words > 0 and area in self.level_dist and affirmative:
            prior = self.level_dist[area]
            column = OUTCOMES.index(result)
            likelihood = [
                _BANDS[level_band(target, level)][column] for level in range(len(prior))
            ]
            self.level_dist[area] = _posterior_level(prior, likelihood)

        # Coverage: deterministic transition for every linked requirement.
        for requirement_id in grade.get("requirement_ids") or ():
            distribution = self.ensure_requirement(requirement_id)
            if not distribution:
                continue
            not_discussed, discussed, covered = distribution
            if result == PASS:
                self.coverage[requirement_id] = [0.0, discussed, not_discussed + covered]
            else:
                self.coverage[requirement_id] = [0.0, not_discussed + discussed, covered]

        # Authorship: gated by fairness; an empty answer never changes it.
        if disclosure:
            self.self_disclosure[project] = True
            self._add_logodds(project, _LLR_NOT_AUTHOR)
        if result == PASS:
            if shown >= _AUTHOR_LEVEL_GATE:
                self._add_logodds(project, _LLR_PASS_HIGH)
            elif shown >= 1:
                self._add_logodds(project, _LLR_PASS_ONE)
        elif result in (PARTIAL, FAIL):
            substantive = answer_words >= _MIN_ANSWER_WORDS
            anchored = _has_anchor(grade)
            if result == PARTIAL and substantive and anchored:
                self._add_logodds(project, _LLR_PARTIAL)
            elif result == FAIL and substantive and anchored:
                # A bare unsupported fail never lowers authorship; only a
                # contradiction or an explicit disclosure does.
                if grade.get("consistency") == "contradicts_code" or disclosure:
                    self._add_logodds(project, _LLR_FAIL)
        self._close_on_fail(project, area, target, grade, result)
        return result

    def _close_on_fail(self, project, area, target, grade, result):
        # A fail closes higher levels; this is a State concern, but the caller
        # applies it from the returned outcome.  Kept as a no-op hook so a
        # direct Belief.update() never invents UI state.
        return None

    def _add_logodds(self, project, value):
        if project is None:
            return
        current = self.authorship_logodds.get(project, 0.0)
        # The [-1, 1] clip applies to the forensic prior only (DESIGN 5.3):
        # answer LLRs must be able to push P outside [0.27, 0.73].
        self.authorship_logodds[project] = current + value


def _has_anchor(grade):
    if grade.get("has_anchor") is True:
        return True
    anchor = grade.get("anchor")
    return isinstance(anchor, dict) and anchor.get("type") in ("code", "commit")


def most_uncertain_project(belief):
    """Return the project whose authorship is closest to 0.5, deterministically."""
    best = None
    best_distance = None
    for name in belief.project_names:
        distance = abs(belief.posterior(name) - 0.5)
        if best is None or distance < best_distance:
            best = name
            best_distance = distance
    return best
