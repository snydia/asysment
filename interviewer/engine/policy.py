"""Expected-information-gain policy (DESIGN section 5.3).

The policy is pure: it reads the belief state and the bank and returns one
candidate.  Ties are broken by declared fields so a run is reproducible.
"""

from .. import config
from ..heuristics import constant_value
from . import belief as belief_module
from .followups import anchored_follow_up
from .state import AREA_ORDER

_WEIGHT_AUTHORSHIP = constant_value("eig_weight_authorship", 1.0)
_WEIGHT_LEVEL = constant_value("eig_weight_level", 0.7)
_WEIGHT_JOBFIT = constant_value("eig_weight_jobfit", 0.5)
_EIG_FLOOR = constant_value("stop_eig_low", 0.05)
_CANDIDATE_FLOOR = constant_value("stop_eig_none", 0.02)
_VERDICT_LOW = constant_value("verdict_low", 0.15)
_VERDICT_HIGH = constant_value("verdict_high", 0.85)
_DECIDED = constant_value("stop_level_probability", 0.8)
_MIN_QUESTIONS = constant_value("min_questions", 4)
_COVERAGE_STATE_INDEX = (0, 1, 2)


def _entropy(distribution):
    return belief_module.entropy(distribution)


def _posterior(prior, likelihood):
    values = [p * q for p, q in zip(prior, likelihood)]
    total = sum(values)
    if total <= 0.0:
        return [1.0 / len(values)] * len(values)
    return [value / total for value in values]


def _ig(prior, columns):
    """``H(X) - sum_y P(y) H(X | y)`` in bits for one variable."""
    outcomes = len(columns[0]) if columns else 0
    if outcomes == 0:
        return 0.0
    marginal = [0.0] * outcomes
    for index, probability in enumerate(prior):
        for outcome in range(outcomes):
            marginal[outcome] += probability * columns[index][outcome]
    before = _entropy(prior)
    after = 0.0
    for outcome in range(outcomes):
        posterior = _posterior(prior, [column[outcome] for column in columns])
        after += marginal[outcome] * _entropy(posterior)
    return max(0.0, before - after)


def _authorship_ig(project, state):
    probability = belief_module.sigmoid(state.authorship_logodds.get(project, 0.0))
    prior = [1.0 - probability, probability]
    author = belief_module._AUTHORSHIP["author"]
    not_author = belief_module._AUTHORSHIP["not_author"]
    columns = [
        [not_author[index] for index in range(3)],
        [author[index] for index in range(3)],
    ]
    return _ig(prior, columns)


def _level_ig(candidate, state):
    prior = state.level_dist.get(candidate.area)
    if not prior:
        return 0.0
    columns = []
    for level in range(len(prior)):
        row = belief_module._BANDS[
            belief_module.level_band(candidate.target_level, level)
        ]
        columns.append(list(row))
    return _ig(prior, columns)


def _jobfit_ig(candidate, state):
    requirement_ids = tuple(candidate.requirement_ids or ())
    if not requirement_ids:
        return 0.0
    total = 0.0
    for requirement_id in requirement_ids:
        prior = list(state.coverage.get(requirement_id) or belief_module._COVERAGE_PRIOR)
        rows = [
            belief_module.coverage_row(index) for index in _COVERAGE_STATE_INDEX
        ]
        columns = []
        for index in range(3):
            columns.append([rows[state_index][index] for state_index in range(3)])
        total += _ig(prior, columns)
    return total / float(len(requirement_ids))


def expected_information_gain(candidate, belief):
    """Exact ``1.0*IG_authorship + 0.7*IG_level + 0.5*IG_jobfit`` score."""
    authorship = _authorship_ig(candidate.project, belief)
    level = _level_ig(candidate, belief)
    jobfit = _jobfit_ig(candidate, belief)
    value = _WEIGHT_AUTHORSHIP * authorship + _WEIGHT_LEVEL * level + _WEIGHT_JOBFIT * jobfit
    return round(value, 6)


def _anchor_resolves(candidate, state):
    anchor = candidate.anchor
    if not anchor:
        return True
    store = getattr(state, "store", None)
    if store is None:
        return True
    try:
        store.resolve(anchor)
        return True
    except Exception:
        return False


def _eligible(state, belief, bank):
    asked_ids = set(state.asked_ids)
    asked_texts = set(state.asked_texts)
    rows = []
    for candidate in bank or ():
        if candidate.id in asked_ids or candidate.question in asked_texts:
            continue
        if state.level_closed(candidate.project, candidate.area, candidate.target_level):
            continue
        if not _anchor_resolves(candidate, state):
            continue
        eig = expected_information_gain(candidate, belief)
        rows.append((-eig, candidate))
    rows.sort(
        key=lambda row: (
            row[0],
            row[1].relevance_rank,
            AREA_ORDER.get(row[1].area, 99),
            row[1].target_level,
            row[1].template_id,
            row[1].id,
        )
    )
    return rows


def _repo_names(state, belief, repo_projects):
    if repo_projects is not None:
        return [getattr(project, "name", "") for project in repo_projects]
    return list(belief.project_names)


def _not_author(state, belief):
    # An explicit, unambiguous non-authorship disclosure stops the interview
    # even when the repository forensics look positive: the candidate has told
    # us the code is not theirs.
    for name in belief.project_names:
        if belief.self_disclosure.get(name):
            return True
    return False


def _stop_rule_three(state, belief, repo_projects):
    names = _repo_names(state, belief, repo_projects)
    if not names:
        return False
    for name in names:
        probability = belief.posterior(name)
        if _VERDICT_LOW < probability < _VERDICT_HIGH:
            return False
    return any(belief.area_decided(area) for area in belief.level_dist)


def _fallback(state, belief, bank, rows):
    """Deterministic fallback for copilot rules 2-4: overview, then job fit."""
    for template_id in ("overview", "requirements_link"):
        for _score, candidate in rows:
            if candidate.template_id == template_id:
                return candidate, expected_information_gain(candidate, belief)
    for _score, candidate in rows:
        return candidate, expected_information_gain(candidate, belief)
    return None, 0.0


def choose(state, belief, bank, repo_projects=None):
    """Return the next :class:`QuestionCandidate`, or ``None`` to stop."""
    if state.asked_count >= config.MAX_QUESTIONS:
        state.early_stop = False
        return None
    if state.mode == "ai_only" and _not_author(state, belief):
        state.early_stop = True
        return None

    rows = _eligible(state, belief, bank)
    best_eig = -rows[0][0] if rows else 0.0
    state.last_best_eig = round(best_eig, 6)
    belief.last_best_eig = state.last_best_eig

    if state.asked_count >= _MIN_QUESTIONS:
        rule_two = best_eig < _EIG_FLOOR
        rule_three = _stop_rule_three(state, belief, repo_projects)
        rule_four = not any(-score > _CANDIDATE_FLOOR for score, _ in rows)
        if state.mode == "ai_only":
            if rule_two or rule_three or rule_four:
                state.early_stop = True
                return None
        else:
            if rule_two or rule_three or rule_four:
                candidate, eig = _fallback(state, belief, bank, rows)
                if candidate is None:
                    state.early_stop = True
                    return None
                state.last_best_eig = round(eig, 6)
                belief.last_best_eig = state.last_best_eig
                return candidate

    if not rows:
        state.early_stop = True
        return None
    state.early_stop = False
    return rows[0][1]


def follow_up_for(candidate):
    """A concrete, code-anchored follow-up for a non-passing answer.

    The follow-up always names the anchored path and line range when the turn
    has one, so an interviewer can point the candidate back at the code.
    """
    if candidate is None:
        return None
    return anchored_follow_up(candidate)
