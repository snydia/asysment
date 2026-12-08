"""Expected-information-gain policy (DESIGN section 5.3).

The policy is pure: it reads the belief state and the bank and returns one
candidate.  Ties are broken by declared fields so a run is reproducible.
"""

from .. import config
from ..heuristics import chow_thresholds, constant_value
from . import belief as belief_module
from .followups import anchored_follow_up
from .state import AREA_ORDER

_WEIGHT_AUTHORSHIP = constant_value("eig_weight_authorship", 1.0)
_WEIGHT_LEVEL = constant_value("eig_weight_level", 0.7)
_WEIGHT_JOBFIT = constant_value("eig_weight_jobfit", 0.5)
_EIG_FLOOR = constant_value("stop_eig_low", 0.05)
_CANDIDATE_FLOOR = constant_value("stop_eig_none", 0.02)
_VERDICT_LOW, _VERDICT_HIGH = chow_thresholds()
_DECIDED = constant_value("stop_level_probability", 0.8)
_MIN_QUESTIONS = constant_value("min_questions", 4)
_COVERAGE_STATE_INDEX = (0, 1, 2)
_VOI_FLIP_MARGIN = float(constant_value("voi_flip_margin", 0.0))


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


def _tri_posterior(belief, project):
    """The 3-way posterior, with a 2-way fallback for a bare belief object."""
    tri = getattr(belief, "tri_posterior", None)
    if callable(tri):
        try:
            values = tuple(float(value) for value in tri(project))
        except Exception:
            values = ()
        if len(values) == 3:
            return values
    probability = belief_module.sigmoid(
        (getattr(belief, "authorship_logodds", None) or {}).get(project, 0.0)
    )
    reader = belief_module._HYPOTHESIS_PRIOR_READER
    ai_assist = belief_module._HYPOTHESIS_PRIOR_AI_ASSIST
    total = reader + ai_assist
    if total <= 0.0:
        reader, ai_assist = 0.5, 0.5
    else:
        reader, ai_assist = reader / total, ai_assist / total
    rest = 1.0 - probability
    return (probability, rest * reader, rest * ai_assist)


def _authorship_ig(candidate, belief):
    """Expected information gain on the authorship hypotheses.

    An ordinary question cannot separate a reader from an AI-assisted author,
    so its ranking term keeps the declared DESIGN 5.3 value: the two non-author
    hypotheses share the declared non-author likelihood, which reproduces the
    two-way formula exactly (and the declared six-decimal test value).

    A repository-specific quirk probe can separate them.  For ``candidate.quirk``
    the ranking term is the declared value plus the *extra* mutual information
    the real three-way quirk columns carry about the reader / ai-assist
    distinction, measured against the same three hypotheses coarsened to
    author / not-author at the same split.  That difference is non-negative
    (it is the chain rule: separating the two non-author hypotheses can only
    add information), so a quirk probe always scores at or above an ordinary
    probe on the same prior, while the term stays on the declared scale.
    """
    prior = list(_tri_posterior(belief, candidate.project))
    author = belief_module._HYPOTHESIS_OUTCOMES[belief_module.H_AUTHOR]
    not_author = belief_module._AUTHORSHIP["not_author"]
    declared = _ig(
        prior,
        [
            [author[index] for index in range(3)],
            [not_author[index] for index in range(3)],
            [not_author[index] for index in range(3)],
        ],
    )
    if not bool(getattr(candidate, "quirk", False)):
        return declared
    rows = belief_module._HYPOTHESIS_OUTCOMES_QUIRK
    three_way = _ig(
        prior,
        [
            [rows[hypothesis][index] for index in range(3)]
            for hypothesis in belief_module.HYPOTHESES
        ],
    )
    reader = float(prior[1])
    ai_assist = float(prior[2])
    total = reader + ai_assist
    if total <= 0.0:
        return declared
    reader = reader / total
    ai_assist = ai_assist / total
    coarsened = [
        reader * rows[belief_module.H_READER][index]
        + ai_assist * rows[belief_module.H_AI_ASSIST][index]
        for index in range(3)
    ]
    two_way = _ig(
        prior,
        [
            [rows[belief_module.H_AUTHOR][index] for index in range(3)],
            coarsened,
            coarsened,
        ],
    )
    return declared + max(0.0, three_way - two_way)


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
    authorship = _authorship_ig(candidate, belief)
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
    # Milestone 8b: once the calibrated answer channel has proven a blatant
    # cheater or prompt-injection attacker, ai_only need not keep asking.  The
    # stop is decision-preserving: it waits until every repository verdict is
    # already decided (no project posterior inside the closed Inconclusive
    # band), the same philosophy as ``_value_of_information_stop``, so a
    # candidate-level shift keeps applying to projects that started from a
    # higher forensic prior.  The predicate is optional so a plain stub belief
    # keeps working.
    calibrated = getattr(belief, "calibrated_negative", None)
    if callable(calibrated):
        fired = False
        banded = False
        for name in getattr(belief, "project_names", ()) or ():
            try:
                if calibrated(name):
                    fired = True
            except Exception:
                pass
            try:
                probability = float(belief.posterior(name))
            except Exception:
                # A belief that cannot report the posterior is not proven
                # decided, so it must not trigger the stop.
                banded = True
                continue
            if _VERDICT_LOW <= probability <= _VERDICT_HIGH:
                banded = True
        if fired and not banded:
            return True
    return False


def _stop_rule_three(state, belief, repo_projects):
    names = _repo_names(state, belief, repo_projects)
    if not names:
        return False
    for name in names:
        probability = belief.posterior(name)
        # A probability exactly on a Chow bound is Inconclusive, so the area
        # level gate must still be satisfied: the band is closed at both ends.
        if _VERDICT_LOW <= probability <= _VERDICT_HIGH:
            return False
    return any(belief.area_decided(area) for area in belief.level_dist)


def _commitment_candidates(state, belief, repo_projects):
    """Cross-turn probes for earlier design/evolution commitments.

    Only repo projects are probed, only after the first turn, and only for a
    commitment whose probe was not already asked.  Ordering is deterministic:
    project order, then commitment-log order.
    """
    if state.asked_count < 1 or not repo_projects:
        return []
    from . import questions as questions_module

    asked_ids = set(state.asked_ids)
    asked_texts = set(state.asked_texts)
    store = getattr(state, "store", None)
    extra = []
    for project in repo_projects:
        name = getattr(project, "name", "")
        entries = (getattr(belief, "commitments", None) or {}).get(name) or ()
        for entry in entries:
            try:
                candidate = questions_module.commitment_probe(project, entry, store)
            except Exception:
                candidate = None
            if candidate is None:
                continue
            if candidate.id in asked_ids or candidate.question in asked_texts:
                continue
            if any(existing.id == candidate.id for existing in extra):
                continue
            extra.append(candidate)
    return extra


def _label_from_probability(probability):
    margin = _VOI_FLIP_MARGIN
    if probability > _VERDICT_HIGH + margin:
        return "author"
    if probability < _VERDICT_LOW - margin:
        return "not_author"
    return "inconclusive"


def _verdict_label(belief, project):
    return _label_from_probability(_tri_posterior(belief, project)[0])


def _outcome_can_flip(belief, candidate):
    """True when one of the three outcomes changes the candidate's verdict."""
    prior = list(_tri_posterior(belief, candidate.project))
    rows = (
        belief_module._HYPOTHESIS_OUTCOMES_QUIRK
        if getattr(candidate, "quirk", False)
        else belief_module._HYPOTHESIS_OUTCOMES
    )
    current = _verdict_label(belief, candidate.project)
    for column in range(len(belief_module.HYPOTHESES)):
        posterior = [
            prior[index] * rows[belief_module.HYPOTHESES[index]][column]
            for index in range(len(belief_module.HYPOTHESES))
        ]
        total = sum(posterior)
        if total <= 0.0:
            continue
        if _label_from_probability(posterior[0] / total) != current:
            return True
    return False


def _value_of_information_stop(state, belief, rows, repo_projects):
    """True when the ai-only interview can end without losing a decision.

    The check only fires once every repository verdict is already decided:
    while a project is still Inconclusive more evidence is worth collecting,
    which is exactly why the declared stop rules are conservative below the
    verdict bounds.
    """
    if state.mode != "ai_only" or state.asked_count < _MIN_QUESTIONS:
        return False
    names = _repo_names(state, belief, repo_projects)
    if not names:
        return False
    for name in names:
        if _verdict_label(belief, name) == "inconclusive":
            return False
    evaluated = 0
    for _score, candidate in rows:
        if candidate.project not in names:
            continue
        evaluated += 1
        if _outcome_can_flip(belief, candidate):
            return False
    return evaluated > 0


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

    candidates = list(bank or ())
    candidates.extend(_commitment_candidates(state, belief, repo_projects))
    rows = _eligible(state, belief, candidates)
    best_eig = -rows[0][0] if rows else 0.0
    state.last_best_eig = round(best_eig, 6)
    belief.last_best_eig = state.last_best_eig

    if state.asked_count >= _MIN_QUESTIONS:
        rule_two = best_eig < _EIG_FLOOR
        rule_three = _stop_rule_three(state, belief, repo_projects)
        rule_four = not any(-score > _CANDIDATE_FLOOR for score, _ in rows)
        if state.mode == "ai_only":
            # Value of information: if every outcome of every remaining
            # question leaves every decided verdict unchanged, the interview
            # cannot learn anything decision-bearing.
            if _value_of_information_stop(state, belief, rows, repo_projects):
                state.early_stop = True
                state.voi_stop = True
                return None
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
