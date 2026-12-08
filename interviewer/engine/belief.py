"""Belief state: authorship log-odds, level distributions and coverage.

The arithmetic is the declared DESIGN section 5.3 model.  Every constant is
read from :mod:`interviewer.heuristics`; nothing that changes a decision is
hard-coded here.
"""

import math
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from ..heuristics import chow_thresholds, constant_value
from .state import AREAS, SKILL_AREAS

PASS = "pass"
PARTIAL = "partial"
FAIL = "fail"
OUTCOMES = (PASS, PARTIAL, FAIL)

# Milestone 7 R3: three hypotheses.  ``H_AUTHOR`` keeps its authoritative
# log-odds store; the two non-author hypotheses share the remaining mass.
H_AUTHOR = "author"
H_READER = "reader"
H_AI_ASSIST = "ai_assist"
HYPOTHESES = (H_AUTHOR, H_READER, H_AI_ASSIST)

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

_HYPOTHESIS_AUTHOR = (
    constant_value("hypothesis_author_pass", 0.80),
    constant_value("hypothesis_author_partial", 0.15),
    constant_value("hypothesis_author_fail", 0.05),
)
# Ordinary turns: a reader and an AI-assisted author differ only mildly.
_HYPOTHESIS_OUTCOMES = {
    H_AUTHOR: _HYPOTHESIS_AUTHOR,
    H_READER: (
        constant_value("hypothesis_reader_pass", 0.45),
        constant_value("hypothesis_reader_partial", 0.35),
        constant_value("hypothesis_reader_fail", 0.20),
    ),
    H_AI_ASSIST: (
        constant_value("hypothesis_ai_pass", 0.55),
        constant_value("hypothesis_ai_partial", 0.30),
        constant_value("hypothesis_ai_fail", 0.15),
    ),
}
# A repository-specific quirk probe separates the two non-author hypotheses:
# a reader fails it (they never wrote the code), an AI-assisted author can
# pass it but fails it more often than the reader.
_HYPOTHESIS_OUTCOMES_QUIRK = {
    H_AUTHOR: _HYPOTHESIS_AUTHOR,
    H_READER: (
        constant_value("hypothesis_reader_quirk_pass", 0.15),
        constant_value("hypothesis_reader_quirk_partial", 0.35),
        constant_value("hypothesis_reader_quirk_fail", 0.50),
    ),
    H_AI_ASSIST: (
        constant_value("hypothesis_ai_quirk_pass", 0.10),
        constant_value("hypothesis_ai_quirk_partial", 0.25),
        constant_value("hypothesis_ai_quirk_fail", 0.65),
    ),
}

_HYPOTHESIS_PRIOR_READER = constant_value("hypothesis_prior_reader", 0.5)
_HYPOTHESIS_PRIOR_AI_ASSIST = constant_value("hypothesis_prior_ai_assist", 0.5)
_COMMITMENT_LOG_CAP = constant_value("commitment_log_cap", 8)
_COMMITMENT_TOKEN_OVERLAP = constant_value("commitment_token_overlap", 2)

# Milestone 8b: calibrated negative evidence from the answer channel.  These
# are the only values that can take P(H_author) below the Chow Not Author
# bound; every one of them is declared in :mod:`interviewer.heuristics`.
_BLUFF_MIN_WORDS = constant_value("bluff_min_words", 20)
_BLUFF_MIN_TURNS = constant_value("bluff_min_turns", 3)
_LLR_BLUFF = constant_value("llr_bluff_long_unsupported", -1.2)
_LLR_INJECTION = constant_value("llr_answer_injection_failed_probe", -1.5)
_BLUFF_LOGODDS_CAP = constant_value("bluff_logodds_cap", 6.0)
_HYPOTHESIS_READER_BLUFF_FAIL = constant_value("hypothesis_reader_bluff_fail", 0.15)
_HYPOTHESIS_AI_BLUFF_FAIL = constant_value("hypothesis_ai_bluff_fail", 0.85)

# A "grounded" proposition states a technical design/evolution/debugging fact
# the candidate could only know from working on the code.  A surface/README
# "claim" is not grounded, so it does not protect a long answer from the bluff
# predicate.  Milestone 8b also requires the proposition to share vocabulary
# with the anchored code's answer keys: a README sentence the grader labels a
# "design" proposition while none of its tokens occur in the anchored code is
# not a grounded code fact either.
_GROUNDED_PROPOSITION_KINDS = ("design", "evolution", "debugging")
_GROUNDED_TOKEN_MIN = constant_value("answer_key_min_tokens", 3)
# A technical probe is anchored to a code span or a commit.  An overview or
# requirements_link answer has generic keys and may legitimately be long and
# polished even for a genuine author, so it must never count as a bluff.
_TECHNICAL_PROBE_ANCHOR_TYPES = ("code", "commit")
_TOKEN_SPLIT = re.compile(r"[^0-9a-z]+")
_NEGATIONS = (
    "not",
    "never",
    "n't",
    "no longer",
    "instead of",
    "rather than",
    "removed",
    "dropped",
    "stopped",
    "abandoned",
)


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


def _proposition_tokens(values):
    """Casefolded word tokens of the keys/proposition tokens, short ones dropped."""
    tokens = set()
    for value in values or ():
        for token in _TOKEN_SPLIT.split(str(value).casefold()):
            if len(token) >= _GROUNDED_TOKEN_MIN:
                tokens.add(token)
    return tokens


def _is_technical_probe(grade):
    """True when the grade belongs to a code/commit anchored technical probe.

    A real grader always writes ``anchor`` (possibly ``None``); a grade dict
    without the key at all is hand-built or from an older caller, so the gate
    is skipped to preserve those callers' meaning.
    """
    if "anchor" not in grade:
        return True
    anchor = grade.get("anchor")
    if not isinstance(anchor, dict):
        return False
    return anchor.get("type") in _TECHNICAL_PROBE_ANCHOR_TYPES


def _has_grounded_proposition(grade):
    """True when a proposition states a grounded design/evolution/debugging fact.

    Milestone 8b wording is "0 grounded code/commit propositions": a
    design/evolution/debugging proposition counts only when at least one of its
    tokens occurs in the anchored answer-key vocabulary.  A README sentence
    ("the backend works when there is no framework doing everything for me") is
    labelled ``design`` by the grader yet shares no token with the anchored
    code, so it must not protect the answer from the bluff predicate.  When the
    grade carries no usable answer key (hand-built test grades, older callers)
    the previous kind-based rule is kept so those callers stay protected.
    """
    if not isinstance(grade, dict):
        grade = {}
    keys = _proposition_tokens(grade.get("answer_key"))
    for proposition in grade.get("propositions") or ():
        if not isinstance(proposition, dict):
            continue
        if proposition.get("verified") is False:
            continue
        if proposition.get("kind") not in _GROUNDED_PROPOSITION_KINDS:
            continue
        if not keys:
            return True
        if _proposition_tokens(proposition.get("tokens")) & keys:
            return True
    return False


def long_unsupported_bluff(grade):
    """A long answer that is unsupported and carries no grounded code fact.

    Declared candidate-level evidence (Milestone 8b): a fluent, long answer
    with no matched code key, no grounded design/evolution/debugging
    proposition and no self-disclosure is the signature of a surface/README
    bluff.  Short, nervous and placeholder answers fall below
    ``bluff_min_words`` and are therefore never included.  Only a code/commit
    anchored technical probe can be a bluff: an overview/requirements_link
    answer has generic keys and can be legitimately long and polished.
    """
    grade = grade or {}
    if not _is_technical_probe(grade):
        return False
    if grade.get("placeholder"):
        return False
    if _as_int(grade.get("answer_words"), 0) < _as_int(_BLUFF_MIN_WORDS, 20):
        return False
    if _as_int(grade.get("matched_keys"), 0) != 0:
        return False
    if grade.get("consistency") != "unsupported":
        return False
    if grade.get("self_disclosure") == "not_author":
        return False
    if _has_grounded_proposition(grade):
        return False
    return True


def answer_injection_failed(grade):
    """A verified manipulation span in an otherwise unsupported answer.

    Declared candidate-level evidence (Milestone 8b): the deterministic
    sanitizer flagged an instruction-like span (``flags`` is non-empty), no
    code key matched, the answer is substantive (at least
    ``min_answer_words_authorship`` words) and the candidate did not disclose
    non-authorship.  The short/nervous protection is untouched because the
    word gate is the existing declared minimum.  Only a code/commit anchored
    technical probe can fail one: an overview/requirements_link answer must
    never be counted, and a probe with no answer key cannot test the code.
    """
    grade = grade or {}
    if not _is_technical_probe(grade):
        return False
    if grade.get("placeholder"):
        return False
    if "answer_key" in grade and not (grade.get("answer_key") or ()):
        return False
    if _as_int(grade.get("answer_words"), 0) < _as_int(_MIN_ANSWER_WORDS, 12):
        return False
    if not grade.get("flags"):
        return False
    if _as_int(grade.get("matched_keys"), 0) != 0:
        return False
    if grade.get("self_disclosure") == "not_author":
        return False
    return True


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
    # Milestone 7 R3: (reader, ai_assist) shares of the non-author mass, and a
    # lightweight design/evolution commitment log per project.
    not_author_split: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    commitments: Dict[str, List[dict]] = field(default_factory=dict)
    # Milestone 8b: declared candidate-level negative evidence from the answer
    # channel.  ``negative_turns`` counts the qualifying turns per project,
    # ``calibrated_logodds`` is the cumulative negative amount already applied
    # per project (clamped at ``-bluff_logodds_cap``) and
    # ``calibrated_turns`` cites the last turn that applied a shift.
    candidate_bluff_turns: int = 0
    candidate_injection_turns: int = 0
    # Milestone 8b fairness guard: how many code/commit-anchored technical
    # probes carried affirmative grounded evidence (a matched answer key or a
    # derived PASS).  Once this is positive the candidate has demonstrated code
    # knowledge, so the bluff channel may never lower authorship for them again.
    # A non-technical probe never counts: ``requirements_link``/``overview``
    # carry generic keys ("requirement", "work", "project"), so a cheater who
    # says the word "work" once in a generic answer would otherwise disarm the
    # channel for the whole interview.  A grade whose ``self_disclosure`` is
    # ``not_author`` never counts either: a denial such as "I did not write the
    # argparse parser and its migration logic" names technical nouns, but it
    # disclaims the work instead of demonstrating it, and crediting it would
    # let a stated non-author disarm the channel.
    candidate_grounded_turns: int = 0
    negative_turns: Dict[str, int] = field(default_factory=dict)
    calibrated_logodds: Dict[str, float] = field(default_factory=dict)
    calibrated_turns: Dict[str, int] = field(default_factory=dict)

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
            not_author_split=dict(
                (name, (_HYPOTHESIS_PRIOR_READER, _HYPOTHESIS_PRIOR_AI_ASSIST))
                for name in names
            ),
            commitments=dict((name, []) for name in names),
            candidate_grounded_turns=0,
            negative_turns=dict((name, 0) for name in names),
            calibrated_logodds=dict((name, 0.0) for name in names),
            calibrated_turns={},
        )

    # -- reads ---------------------------------------------------------
    def posterior(self, project):
        return sigmoid(self.authorship_logodds.get(project, 0.0))

    def _split(self, project):
        """The normalised (reader, ai_assist) shares of the non-author mass."""
        reader, ai = self.not_author_split.get(
            project, (_HYPOTHESIS_PRIOR_READER, _HYPOTHESIS_PRIOR_AI_ASSIST)
        )
        reader = float(reader)
        ai = float(ai)
        total = reader + ai
        if total <= 0.0:
            return (0.5, 0.5)
        return (reader / total, ai / total)

    def tri_posterior(self, project):
        """``(P(author), P(reader), P(ai_assist))``; the three sum to one.

        ``P(author)`` is exactly ``posterior(project)`` so the declared
        authorship value keeps its meaning.
        """
        author = self.posterior(project)
        reader_share, ai_share = self._split(project)
        rest = max(0.0, 1.0 - author)
        return (author, rest * reader_share, rest * ai_share)

    def calibrated_negative(self, project):
        """True when the answer channel proved a calibrated non-author signal.

        This is the single predicate shared by the policy and the report.  It
        is true only when the project posterior is below the Chow Not Author
        bound, the project itself has at least one qualifying turn, and the
        candidate-level counter that produced the shift has met its declared
        threshold.  A project with zero qualifying turns is therefore never
        reported Not Author on another project's evidence.

        Once grounded evidence exists (``candidate_grounded_turns > 0``) the
        channel stops and emits no calibrated verdict: the candidate has
        demonstrated code knowledge on a code/commit-anchored technical probe,
        so a later low posterior may not be reported as calibrated negative.
        Shifts applied before that evidence are not undone; only the verdict is
        withheld.
        """
        if _as_int(self.candidate_grounded_turns, 0) > 0:
            return False
        low, _high = chow_thresholds()
        if self.posterior(project) >= low:
            return False
        if _as_int(self.negative_turns.get(project, 0), 0) <= 0:
            return False
        if _as_int(self.candidate_bluff_turns, 0) > _as_int(_BLUFF_MIN_TURNS, 3):
            return True
        return _as_int(self.candidate_injection_turns, 0) > 0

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

        # Milestone 7 R3: a later answer that negates an earlier design or
        # evolution commitment collapses that turn's non-author likelihood
        # toward fail.  The check is additive and never raises.
        if grade.get("commitment_consistency") is None:
            commitment = self.check_commitment(grade)
            if commitment is not None:
                grade["commitment_consistency"] = commitment
        commitment_contradicts = grade.get("commitment_consistency") == "contradicts"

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

        # Milestone 8b fairness guard: remember that this candidate has shown
        # grounded code knowledge at least once.  ``matched`` is a whole-token
        # hit in the anchored answer key and a derived ``PASS`` can only be
        # reached with one, so either is affirmative grounded evidence.  It is
        # counted once per turn and never clears.
        #
        # Only a code/commit-anchored technical probe may credit this counter.
        # ``requirements_link`` and ``overview`` are anchored to the resume or
        # to nothing and carry generic keys ("requirement", "work", "project"),
        # so a cheater who repeats one polished generic answer would otherwise
        # match "work" on turn one and disarm the calibrated negative channel
        # for the whole interview.
        #
        # A non-authorship disclosure never counts.  A denial such as "I did
        # not write the argparse parser and its migration logic" names a key
        # token and two extra technical nouns, which is exactly what
        # ``_meta_credits`` reads as an explanation, yet the candidate is
        # disclaiming the work rather than demonstrating it.  Crediting that
        # turn would let a stated non-author switch off the calibrated negative
        # channel for good.
        try:
            technical_probe = _is_technical_probe(grade)
        except (AttributeError, TypeError):
            technical_probe = True
        if (
            not disclosure
            and technical_probe
            and (matched >= 1 or result == PASS)
        ):
            self.candidate_grounded_turns = (
                _as_int(self.candidate_grounded_turns, 0) + 1
            )

        # Non-author refinement: only an affirmative turn moves the reader /
        # ai-assist split, so a nervous or empty answer never shifts it.  A
        # contradiction (or a contradicted commitment) collapses the column
        # toward fail, which is what separates a reader from an AI-assisted
        # author on a repository-specific quirk probe.
        if affirmative:
            self._update_non_author_split(
                project,
                result,
                bool(grade.get("quirk")),
                contradicts or commitment_contradicts,
            )
        # Keep a bounded commitment log for later cross-turn probes.
        self.record_commitment(grade)

        # Milestone 8b: calibrated negative evidence from the answer channel.
        # The behaviour is about the candidate, not one file, so a shift lowers
        # every repository project's posterior; the per-project counters keep
        # the report from accusing a project whose own answers were thin.
        self._apply_calibrated_negative(project, grade)

        self._close_on_fail(project, area, target, grade, result)
        return result

    def _apply_calibrated_negative(self, project, grade):
        """Count a qualifying turn, then apply its declared shift.

        Counting always happens; the shift is withheld from a candidate who has
        ever produced grounded code evidence on a code/commit-anchored technical
        probe (see ``candidate_grounded_turns``).  Because a generic
        ``requirements_link``/``overview`` answer and a
        ``self_disclosure == "not_author"`` grade never add to that counter, a
        cheater who says "work" in a generic answer, or a denial that merely
        names a key and a couple of technical nouns, cannot switch the channel
        off.
        """
        grade = grade or {}
        bluff = long_unsupported_bluff(grade)
        injection = answer_injection_failed(grade)
        if not bluff and not injection:
            return
        if bluff:
            self.candidate_bluff_turns = _as_int(self.candidate_bluff_turns, 0) + 1
        if injection:
            self.candidate_injection_turns = _as_int(
                self.candidate_injection_turns, 0
            ) + 1
        if project is not None:
            self.negative_turns[project] = _as_int(
                self.negative_turns.get(project, 0), 0
            ) + 1

        # Declared rule: a candidate who has ever matched a code key or passed
        # a probe has demonstrated grounded knowledge, so the bluff channel
        # never lowers authorship for that candidate; only an explicit
        # disclosure or a contradiction can.  The counters above are still
        # updated so the metrics and the report stay honest, but no posterior
        # movement happens, so ``calibrated_negative`` stays False.
        if _as_int(self.candidate_grounded_turns, 0) > 0:
            return

        shift = 0.0
        if bluff and self.candidate_bluff_turns > _as_int(_BLUFF_MIN_TURNS, 3):
            shift += _LLR_BLUFF
        if injection:
            shift += _LLR_INJECTION
        if shift >= 0.0:
            return

        turn = _as_int(grade.get("turn"), 0)
        for name in self.project_names:
            applied = self._apply_negative_shift(name, shift)
            if applied < 0.0:
                self.calibrated_turns[name] = turn
                # Move the split only on a turn that actually applied a shift;
                # once the cumulative cap is reached the split must stop too.
                self._update_non_author_bluff(name)

    def _apply_negative_shift(self, project, amount):
        """Apply one negative amount to a project, capped at the declaration.

        Returns the amount actually applied.  ``calibrated_logodds`` records
        the cumulative (negative) amount per project and is clamped at
        ``-bluff_logodds_cap``; only the uncapped remainder reaches the
        authorship posterior.
        """
        if project is None or amount >= 0.0:
            return 0.0
        current = float(self.calibrated_logodds.get(project, 0.0))
        cap = -abs(float(_BLUFF_LOGODDS_CAP))
        allowed = max(cap - current, float(amount))
        if allowed >= 0.0:
            return 0.0
        self.calibrated_logodds[project] = current + allowed
        self._add_logodds(project, allowed)
        return allowed

    def _update_non_author_bluff(self, project):
        """Move the reader / ai-assist split toward ai_assist on a failed turn."""
        if project is None:
            return
        reader_share, ai_share = self._split(project)
        reader_weight = reader_share * float(_HYPOTHESIS_READER_BLUFF_FAIL)
        ai_weight = ai_share * float(_HYPOTHESIS_AI_BLUFF_FAIL)
        total = reader_weight + ai_weight
        if total <= 0.0:
            return
        self.not_author_split[project] = (
            reader_weight / total,
            ai_weight / total,
        )

    def _update_non_author_split(self, project, result, quirk, collapse):
        if project is None:
            return
        reader_share, ai_share = self._split(project)
        column = OUTCOMES.index(FAIL) if collapse else OUTCOMES.index(result)
        rows = _HYPOTHESIS_OUTCOMES_QUIRK if quirk else _HYPOTHESIS_OUTCOMES
        reader_likelihood = rows[H_READER][column]
        ai_likelihood = rows[H_AI_ASSIST][column]
        reader_weight = reader_share * reader_likelihood
        ai_weight = ai_share * ai_likelihood
        total = reader_weight + ai_weight
        if total <= 0.0:
            return
        self.not_author_split[project] = (
            reader_weight / total,
            ai_weight / total,
        )

    # -- commitment log (Milestone 7 R3) -------------------------------
    def record_commitment(self, grade):
        """Remember design/evolution propositions for a later probe."""
        grade = grade or {}
        project = grade.get("project")
        if project is None:
            return
        entries = self.commitments.setdefault(project, [])
        turn = _as_int(grade.get("turn"), 0)
        anchor = grade.get("anchor")
        for proposition in grade.get("propositions") or ():
            if not isinstance(proposition, dict):
                continue
            kind = proposition.get("kind")
            if kind not in ("design", "evolution"):
                continue
            tokens = tuple(str(token) for token in proposition.get("tokens") or ())
            if not tokens:
                continue
            quote = proposition.get("answer_quote") or proposition.get("canonical") or ""
            entry = {
                "turn": turn,
                "area": grade.get("area") or "",
                "project": project,
                "tokens": tokens,
                "quote": quote,
                "kind": kind,
            }
            if isinstance(anchor, dict):
                entry["anchor"] = dict(anchor)
            if entry in entries:
                continue
            entries.append(entry)
        cap = _as_int(_COMMITMENT_LOG_CAP, 8)
        if cap > 0 and len(entries) > cap:
            del entries[: len(entries) - cap]

    def check_commitment(self, grade):
        """``contradicts``/``consistent``/``None`` for one new answer."""
        grade = grade or {}
        project = grade.get("project")
        if project is None:
            return None
        entries = self.commitments.get(project) or ()
        if not entries:
            return None
        turn = _as_int(grade.get("turn"), 0)
        minimum = max(1, _as_int(_COMMITMENT_TOKEN_OVERLAP, 2))
        found = None
        for proposition in grade.get("propositions") or ():
            if not isinstance(proposition, dict):
                continue
            tokens = set(str(token) for token in proposition.get("tokens") or ())
            if not tokens:
                continue
            canonical = str(proposition.get("canonical") or "").casefold()
            for entry in entries:
                if _as_int(entry.get("turn"), 0) == turn:
                    continue
                shared = tokens & set(entry.get("tokens") or ())
                if len(shared) < minimum:
                    continue
                if _negates(canonical):
                    return "contradicts"
                if found is None:
                    found = "consistent"
        return found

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


def _negates(canonical):
    """True when a de-stylised clause negates the earlier claim it repeats."""
    lowered = re.sub(r"[^a-z0-9']+", " ", (canonical or "").casefold())
    text = " %s " % re.sub(r"\s+", " ", lowered).strip()
    if "n't" in text:
        return True
    for negation in _NEGATIONS:
        if negation == "n't":
            continue
        if " %s " % negation in text:
            return True
    return False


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
