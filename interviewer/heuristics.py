"""Registry of every threshold, weight and log-odds value.

The engine and report read thresholds from here; nothing that changes a reply
or a stop decision is hard-coded in those modules (DESIGN section 6.4).
"""

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple

from .evidence.model import HeuristicResult


@dataclass(frozen=True)
class Features(object):
    commit_share: Optional[float] = None
    line_share: Optional[float] = None
    bulk_ratio: Optional[float] = None
    commit_count: Optional[int] = None
    span_days: Optional[int] = None
    test_coevolution: Optional[float] = None
    identity_level: Optional[str] = None
    claim_verified_ratio: Optional[float] = None
    contradicted_claims: Optional[int] = None
    answer_consistency_ratio: Optional[float] = None
    injection_like_spans: Optional[int] = None
    posterior_author: Optional[float] = None
    best_eig: Optional[float] = None
    level_probability: Optional[float] = None


@dataclass(frozen=True)
class Heuristic(object):
    name: str
    key: str
    threshold: object
    source: str
    llr: Dict[str, float]
    compute: Callable[[Features], object]
    describe: Callable[[object, object], str] = field(default_factory=lambda: _describe)


def _describe(value, threshold):
    if value is None:
        return "no value"
    return "observed %s against threshold %s" % (value, threshold)


def _ratio(value, threshold):
    if value is None:
        return "no value"
    state = "at or above" if float(value) >= float(threshold) else "below"
    return "observed %.3f, %s the threshold %.3f" % (float(value), state, float(threshold))


def _constant(value, label):
    def compute(_features):
        return value

    def describe(_value, _threshold):
        return "configured constant: %s" % label

    return compute, describe


def _get(name):
    return lambda features: getattr(features, name)


# ---------------------------------------------------------------------------
# Milestone 8: Bayes-optimal cost-sensitive abstention (Chow's reject rule).
#
# The verdict is a three-way action: Author, Not Author, or Inconclusive
# (abstain).  The asymmetric loss matrix below prices the two errors and the
# two abstentions.  A correct decision costs zero:
#
#   L(Not Author | Author)       = loss_false_accusation = 10.0
#   L(Author | Not Author)       = loss_missed_cheater   = 3.0
#   L(Inconclusive | Author)     = loss_abstain_author   = 1.0
#   L(Inconclusive | Not Author) = loss_abstain_not_author = 1.0
#   L(correct)                   = 0.0
#
# A false accusation is deliberately the most expensive error: claiming that a
# genuine author did not write their own code is worse than missing a cheater.
# With p = P(H_author), 1-p = P(H_reader) + P(H_ai_assist), and the losses
#   fa = L(Not Author | Author)        mc = L(Author | Not Author)
#   aa = L(Inconclusive | Author)      an = L(Inconclusive | Not Author)
# the expected risks of the three actions are
#
#   R(Author)       = mc * (1 - p)
#   R(Not Author)   = fa * p
#   R(Inconclusive) = aa * p + an * (1 - p)
#
# Pairwise ties give the three action boundaries.  Author versus Not Author is
# mc(1-p) = fa p, i.e. p = mc/(fa+mc).  Author versus Inconclusive is
# mc(1-p) = aa p + an(1-p), i.e. p = (mc-an)/(mc+aa-an).  Not Author versus
# Inconclusive is fa p = aa p + an(1-p), i.e. p = an/(fa-aa+an).  The action
# with the lowest risk wins between boundaries, so the general bounds are
#
#   tau_not_author = min( mc/(fa+mc), an/(fa-aa+an) )
#   tau_author     = max( mc/(fa+mc), (mc-an)/(mc+aa-an) )
#
# with Inconclusive optimal on tau_not_author <= p <= tau_author.  The two
# denominator terms fa-aa+an and mc+aa-an must be strictly positive: at zero
# or below, one of the verdicts dominates Inconclusive for every posterior and
# the corresponding finite Chow bound does not exist, so
# ``chow_thresholds_for`` raises rather than returning a wrong limit.
#
# Default substitution (fa=10, mc=3, aa=an=1):
#   mc/(fa+mc) = 3/13, an/(fa-aa+an) = 1/10, (mc-an)/(mc+aa-an) = 2/3
#   tau_not_author = min(3/13, 1/10)      = 1/10   = 0.1
#   tau_author     = max(3/13, 2/3)       = 2/3    = 0.6667
# The numbers are derived by ``chow_thresholds()`` from the registry constants,
# never typed as verdict magic numbers elsewhere.
# ---------------------------------------------------------------------------

LOSS_FALSE_ACCUSATION = 10.0
LOSS_MISSED_CHEATER = 3.0
LOSS_ABSTAIN_AUTHOR = 1.0
LOSS_ABSTAIN_NOT_AUTHOR = 1.0
LOSS_CORRECT = 0.0


def chow_thresholds_for(
    loss_false_accusation,
    loss_missed_cheater,
    loss_abstain_author,
    loss_abstain_not_author,
):
    """General Chow bounds ``(tau_not_author, tau_author)``.

    ``loss_false_accusation`` is L(Not Author | Author) and
    ``loss_missed_cheater`` is L(Author | Not Author).  The two abstention
    costs are L(Inconclusive | Author) and L(Inconclusive | Not Author).
    L(correct) is zero by construction and does not appear in the formulas.

    The bounds are

        tau_not_author = min(mc/(fa+mc), an/(fa-aa+an))
        tau_author     = max(mc/(fa+mc), (mc-an)/(mc+aa-an))

    where ``fa=L(Not Author|Author)``, ``mc=L(Author|Not Author)``,
    ``aa=L(Inconclusive|Author)`` and ``an=L(Inconclusive|Not Author)``.  With
    ``aa=an=1`` they reduce exactly to the shipped ``(0.1, 2/3)`` bounds.

    A denominator term of zero or below means one verdict dominates the
    Inconclusive action for every posterior, so that finite Chow bound does not
    exist; a clear ``ValueError`` is raised instead of a wrong limit.
    """
    false_accusation = float(loss_false_accusation)
    missed_cheater = float(loss_missed_cheater)
    abstain_author = float(loss_abstain_author)
    abstain_not_author = float(loss_abstain_not_author)
    if false_accusation <= 0.0:
        raise ValueError("loss_false_accusation must be positive")
    if missed_cheater <= 0.0:
        raise ValueError("loss_missed_cheater must be positive")
    if abstain_author < 0.0:
        raise ValueError("loss_abstain_author must be non-negative")
    if abstain_not_author < 0.0:
        raise ValueError("loss_abstain_not_author must be non-negative")

    base = missed_cheater / (false_accusation + missed_cheater)
    not_author_denominator = false_accusation - abstain_author + abstain_not_author
    author_denominator = missed_cheater + abstain_author - abstain_not_author
    if not_author_denominator <= 0.0:
        raise ValueError(
            "fa - aa + an must be positive for a finite Not Author bound; "
            "got %r, so Inconclusive dominates Not Author for every posterior"
            % (not_author_denominator,)
        )
    if author_denominator <= 0.0:
        raise ValueError(
            "mc + aa - an must be positive for a finite Author bound; "
            "got %r, so Inconclusive dominates Author for every posterior"
            % (author_denominator,)
        )

    tau_not_author = min(base, abstain_not_author / not_author_denominator)
    # (mc - an)/(mc + aa - an) rearranged as 1 - aa/(mc + aa - an): the
    # equivalent arrangement keeps the shipped default bound bit-identical.
    tau_author = max(base, 1.0 - abstain_author / author_denominator)
    return (tau_not_author, tau_author)


_CHOW_NOT_AUTHOR, _CHOW_AUTHOR = chow_thresholds_for(
    LOSS_FALSE_ACCUSATION,
    LOSS_MISSED_CHEATER,
    LOSS_ABSTAIN_AUTHOR,
    LOSS_ABSTAIN_NOT_AUTHOR,
)


def _bound_text(value):
    text = ("%.4f" % float(value)).rstrip("0").rstrip(".")
    return text or "0"


CHOW_BAND = "%s <= p <= %s" % (_bound_text(_CHOW_NOT_AUTHOR), _bound_text(_CHOW_AUTHOR))
CHOW_SOURCE = (
    "Chow reject rule for the asymmetric loss matrix: "
    "L(Not Author|Author)=10, L(Author|Not Author)=3, "
    "L(Inconclusive|Author)=L(Inconclusive|Not Author)=1, L(correct)=0; "
    "R(Author)=3(1-p), R(Not Author)=10p, R(Inconclusive)=1; "
    "Author iff p>max(3/13, 2/3)=0.6667, "
    "Not Author iff p<min(3/13, 1/10)=0.1."
)


def chow_thresholds():
    """Return the derived Chow bounds ``(tau_not_author, tau_author)``.

    Both values are computed from the registry loss constants by
    ``chow_thresholds_for``; the module-level derivation above shows how
    0.1000 and 0.6667 arise.  The pair is returned in ascending order.
    """
    return chow_thresholds_for(
        constant_value("loss_false_accusation", LOSS_FALSE_ACCUSATION),
        constant_value("loss_missed_cheater", LOSS_MISSED_CHEATER),
        constant_value("loss_abstain_author", LOSS_ABSTAIN_AUTHOR),
        constant_value("loss_abstain_not_author", LOSS_ABSTAIN_NOT_AUTHOR),
    )


def expected_risk(probability_author, action):
    """Expected loss of one verdict action at ``p = P(Author)``.

    ``action`` is ``"author"``, ``"not_author"`` or ``"inconclusive"``.
    L(correct) is zero, so only the wrong class contributes to a verdict
    action's risk.
    """
    p = float(probability_author)
    if p < 0.0 or p > 1.0:
        raise ValueError("probability_author must be within [0, 1]")
    not_p = 1.0 - p
    if action == "author":
        return float(constant_value("loss_missed_cheater", LOSS_MISSED_CHEATER)) * not_p
    if action == "not_author":
        return float(constant_value("loss_false_accusation", LOSS_FALSE_ACCUSATION)) * p
    if action == "inconclusive":
        return float(
            constant_value("loss_abstain_author", LOSS_ABSTAIN_AUTHOR)
        ) * p + float(
            constant_value("loss_abstain_not_author", LOSS_ABSTAIN_NOT_AUTHOR)
        ) * not_p
    raise ValueError("unknown verdict action %r" % (action,))


def risk_optimal_action(probability_author):
    """The minimum-risk action at ``p`` (Bayes/Chow reject rule).

    Ties at a bound resolve to ``Inconclusive``: the strict inequalities above
    are the documented rule, and an exact tie is not evidence for a claim.
    """
    p = float(probability_author)
    low, high = chow_thresholds()
    if p > high:
        return "author"
    if p < low:
        return "not_author"
    return "inconclusive"


def _chow_ratio(value, _threshold):
    """Describe a posterior against the derived Chow band."""
    if value is None:
        return "no value"
    low, high = chow_thresholds()
    probability = float(value)
    state = (
        "above Author bound"
        if probability > high
        else "below Not Author bound"
        if probability < low
        else "inside Inconclusive band"
    )
    return "observed %.3f, %s (%s)" % (probability, state, CHOW_BAND)


REGISTRY = (
    Heuristic(
        name="Commit share",
        key="commit_share",
        threshold=0.5,
        source="Design prior v1: identity high needs at least 0.5 of the commits on main",
        llr={"pass": 0.6, "fail": 0.0},
        compute=_get("commit_share"),
        describe=_ratio,
    ),
    Heuristic(
        name="Surviving line share",
        key="line_share",
        threshold="informational",
        source="Design prior v1: blame share excludes vendored and generated files",
        llr={},
        compute=_get("line_share"),
    ),
    Heuristic(
        name="Bulk commit ratio",
        key="bulk_commit_ratio",
        threshold=0.8,
        source="Design prior v1: one commit adding 80% or more of the lines is a bulk signal",
        llr={"pass": -0.4, "fail": 0.0},
        compute=_get("bulk_ratio"),
        describe=_ratio,
    ),
    Heuristic(
        name="Commit count and span",
        key="commit_count_span",
        threshold="5 commits over 2 days",
        source='JD: "small, meaningful commits"',
        llr={"pass": 0.3, "fail": 0.0},
        compute=lambda features: None
        if features.commit_count is None and features.span_days is None
        else "%s commits / %s days" % (features.commit_count, features.span_days),
        describe=lambda value, threshold: "observed %s against %s" % (value, threshold),
    ),
    Heuristic(
        name="Test co-evolution",
        key="test_coevolution",
        threshold=0.3,
        source="Design prior v1: code commits that also touch tests",
        llr={"pass": 0.2, "fail": 0.0},
        compute=_get("test_coevolution"),
        describe=_ratio,
    ),
    Heuristic(
        name="Identity match",
        key="identity_match",
        threshold="high",
        source="Design prior v1: email or link handle gives high, name tokens give medium",
        llr={},
        compute=_get("identity_level"),
        describe=lambda value, threshold: "level %s against required %s" % (value, threshold),
    ),
    Heuristic(
        name="Verified claim ratio",
        key="claim_verified_ratio",
        threshold=0.5,
        source="Design prior v1: share of atomic resume claims verified against code",
        llr={},
        compute=_get("claim_verified_ratio"),
        describe=_ratio,
    ),
    Heuristic(
        name="Contradicted claims",
        key="contradicted_claims",
        threshold=0,
        source="Design prior v1: any contradicted claim is a negative signal",
        llr={"pass": 0.0, "fail": -0.4},
        compute=_get("contradicted_claims"),
        describe=lambda value, threshold: "observed %s contradicted claim(s)" % (value,),
    ),
    Heuristic(
        name="Answer consistency ratio",
        key="answer_consistency_ratio",
        threshold=0.5,
        source="Design prior v1: answers labelled consistent out of graded answers",
        llr={},
        compute=_get("answer_consistency_ratio"),
        describe=_ratio,
    ),
    Heuristic(
        name="Injection-like spans",
        key="injection_like_spans",
        threshold=0,
        source="DESIGN section 4.1: flagged instruction-like spans are data, never instructions",
        llr={},
        compute=_get("injection_like_spans"),
        describe=lambda value, threshold: "observed %s flagged span(s)" % (value,),
    ),
    Heuristic(
        name="Posterior authorship",
        key="posterior_author_<project>",
        threshold=CHOW_BAND,
        source=CHOW_SOURCE,
        llr={},
        compute=_get("posterior_author"),
        describe=_chow_ratio,
    ),
    Heuristic(
        name="EIG stop threshold",
        key="eig_stop_threshold",
        threshold=0.05,
        source="DESIGN section 5.3 stop rule 2: best expected information gain below 0.05 bits",
        llr={},
        compute=_get("best_eig"),
        describe=lambda value, threshold: "best EIG %s bits against stop threshold %s bits"
        % (value, threshold),
    ),
    Heuristic(
        name="Level pass likelihood",
        key="level_pass_likelihood",
        threshold=0.8,
        source="DESIGN section 5.3 stop rule 3: a decided area has a level probability at or above 0.8",
        llr={},
        compute=_get("level_probability"),
        describe=_ratio,
    ),
)


def _add(name, key, value, source):
    compute, describe = _constant(value, name)
    return Heuristic(
        name=name,
        key=key,
        threshold=value,
        source=source,
        llr={},
        compute=compute,
        describe=describe,
    )


CONSTANTS = (
    _add("Prior clip", "prior_clip", "-1.0 to +1.0", "DESIGN section 5.3: forensic prior is clipped"),
    _add("EIG weight authorship", "eig_weight_authorship", 1.0, "DESIGN section 5.3"),
    _add("EIG weight level", "eig_weight_level", 0.7, "DESIGN section 5.3"),
    _add("EIG weight job fit", "eig_weight_jobfit", 0.5, "DESIGN section 5.3"),
    _add("Minimum questions", "min_questions", 4, "DESIGN section 5.3 stop rules"),
    _add("Stop EIG low", "stop_eig_low", 0.05, "DESIGN section 5.3 stop rule 2"),
    _add("Stop EIG none", "stop_eig_none", 0.02, "DESIGN section 5.3 stop rule 4"),
    _add("Stop level probability", "stop_level_probability", 0.8, "DESIGN section 5.3 stop rule 3"),
    _add(
        "Loss false accusation",
        "loss_false_accusation",
        LOSS_FALSE_ACCUSATION,
        "Milestone 8 Chow loss matrix: L(Not Author | Author); a false accusation costs most",
    ),
    _add(
        "Loss missed cheater",
        "loss_missed_cheater",
        LOSS_MISSED_CHEATER,
        "Milestone 8 Chow loss matrix: L(Author | Not Author)",
    ),
    _add(
        "Loss abstain author",
        "loss_abstain_author",
        LOSS_ABSTAIN_AUTHOR,
        "Milestone 8 Chow loss matrix: L(Inconclusive | Author)",
    ),
    _add(
        "Loss abstain not author",
        "loss_abstain_not_author",
        LOSS_ABSTAIN_NOT_AUTHOR,
        "Milestone 8 Chow loss matrix: L(Inconclusive | Not Author)",
    ),
    _add(
        "Verdict low bound",
        "verdict_low",
        _CHOW_NOT_AUTHOR,
        "Milestone 8: derived Chow Not Author bound min(3/13, 1/10) = 0.1",
    ),
    _add(
        "Verdict high bound",
        "verdict_high",
        _CHOW_AUTHOR,
        "Milestone 8: derived Chow Author bound max(3/13, 2/3) = 0.6667",
    ),
    _add(
        "Log-odds low",
        "logodds_low",
        math.log(_CHOW_NOT_AUTHOR / (1.0 - _CHOW_NOT_AUTHOR)),
        "Milestone 8: ln(tau_not_author / (1 - tau_not_author)) for the derived Chow bound",
    ),
    _add(
        "Log-odds high",
        "logodds_high",
        math.log(_CHOW_AUTHOR / (1.0 - _CHOW_AUTHOR)),
        "Milestone 8: ln(tau_author / (1 - tau_author)) for the derived Chow bound",
    ),
    _add("Author level gate", "author_level_gate", 2, "DESIGN section 6.1 step 4"),
    _add("Rank Jaccard", "rank_jaccard", 0.5, "DESIGN section 7"),
    _add(
        "Rank ownership author",
        "rank_ownership_author",
        2,
        "DESIGN section 7 rank key position 1",
    ),
    _add(
        "Rank ownership inconclusive",
        "rank_ownership_inconclusive",
        1,
        "DESIGN section 7 rank key position 1",
    ),
    _add(
        "Rank ownership not author",
        "rank_ownership_not_author",
        0,
        "DESIGN section 7 rank key position 1",
    ),
    _add("Count tolerance pass", "count_tolerance_pass", 0.10, "DESIGN section 4.6 step 2"),
    _add("Count tolerance contradict", "count_tolerance_contradict", 0.50, "DESIGN section 4.6 step 2"),
    _add(
        "Resume keyword minimum characters",
        "resume_keyword_min_chars",
        3,
        "DESIGN section 4.8: a resume keyword must be longer than this to count",
    ),
    _add(
        "Resume keyword hit minimum",
        "resume_keyword_hits",
        2,
        "DESIGN section 4.8: two matching requirement words mark resume coverage",
    ),
    _add(
        "Resume keyword word cap",
        "resume_keyword_max_words",
        12,
        "Formatting limit: only the first requirement words are compared with the resume",
    ),
    _add(
        "Relevance token minimum characters",
        "relevance_token_min_chars",
        4,
        "DESIGN section 4.8: keyword-overlap tokens must be longer than this",
    ),
    _add(
        "Overview README length",
        "overview_readme_chars",
        200,
        "docs/REPORT_FORMAT.md: overview quotes one README sentence, cut at a word boundary",
    ),
    _add("Tree-sitter error ratio", "tree_sitter_error_ratio", 0.20, "DESIGN section 4.4"),
    _add("Identity mismatch share", "identity_mismatch_share", 0.1, "DESIGN section 6.2"),
    _add("Level band A", "level_band_a", "pass 0.60 / partial 0.30 / fail 0.10", "DESIGN section 5.3"),
    _add("Level band B", "level_band_b", "pass 0.25 / partial 0.45 / fail 0.30", "DESIGN section 5.3"),
    _add("Level band C", "level_band_c", "pass 0.05 / partial 0.25 / fail 0.70", "DESIGN section 5.3"),
    _add("Coverage prior", "coverage_prior", "1/3, 1/3, 1/3", "DESIGN section 5.3"),
    _add("LLR identity high", "llr_identity_high", 0.6, "Design prior v1"),
    _add("LLR identity mismatch", "llr_identity_mismatch", -0.6, "Design prior v1"),
    _add("LLR bulk commit", "llr_bulk_commit", -0.4, "Design prior v1"),
    _add("LLR commit span", "llr_commit_span", 0.3, "JD: small, meaningful commits"),
    _add("LLR test co-evolution", "llr_test_coevolution", 0.2, "Design prior v1"),
    _add("LLR contradicted claim", "llr_contradicted_claim", -0.4, "Design prior v1"),
    _add("LLR pass level high", "llr_pass_level_high", 1.30, "ln(0.55 / 0.15)"),
    _add("LLR pass level one", "llr_pass_level_one", 0.27, "ln(0.25 / 0.19)"),
    _add("LLR partial", "llr_partial", -0.69, "ln(0.15 / 0.30)"),
    _add("LLR fail", "llr_fail", -1.97, "ln(0.05 / 0.36)"),
    _add("LLR not author", "llr_not_author", -3.0, "Design prior v1"),
    # --- Milestone 3: BM25, EIG, grader and question-bank constants ---------
    _add("BM25 k1", "bm25_k1", 1.2, "DESIGN section 4.8: deterministic BM25 k1"),
    _add("BM25 b", "bm25_b", 0.75, "DESIGN section 4.8: deterministic BM25 b"),
    _add("Prior clip low", "prior_clip_low", -1.0, "DESIGN section 5.3: clip forensic log-odds"),
    _add("Prior clip high", "prior_clip_high", 1.0, "DESIGN section 5.3: clip forensic log-odds"),
    _add("Maximum questions", "max_questions", 10, "DESIGN section 5.1: at most ten questions"),
    _add(
        "Level band A pass",
        "level_band_a_pass",
        0.60,
        "DESIGN section 5.3 level likelihood band A",
    ),
    _add(
        "Level band A partial",
        "level_band_a_partial",
        0.30,
        "DESIGN section 5.3 level likelihood band A",
    ),
    _add(
        "Level band A fail",
        "level_band_a_fail",
        0.10,
        "DESIGN section 5.3 level likelihood band A",
    ),
    _add(
        "Level band B pass",
        "level_band_b_pass",
        0.25,
        "DESIGN section 5.3 level likelihood band B",
    ),
    _add(
        "Level band B partial",
        "level_band_b_partial",
        0.45,
        "DESIGN section 5.3 level likelihood band B",
    ),
    _add(
        "Level band B fail",
        "level_band_b_fail",
        0.30,
        "DESIGN section 5.3 level likelihood band B",
    ),
    _add(
        "Level band C pass",
        "level_band_c_pass",
        0.05,
        "DESIGN section 5.3 level likelihood band C",
    ),
    _add(
        "Level band C partial",
        "level_band_c_partial",
        0.25,
        "DESIGN section 5.3 level likelihood band C",
    ),
    _add(
        "Level band C fail",
        "level_band_c_fail",
        0.70,
        "DESIGN section 5.3 level likelihood band C",
    ),
    _add(
        "Authorship pass probability for an author",
        "authorship_pass_author",
        0.80,
        "DESIGN section 5.3 declared authorship likelihood",
    ),
    _add(
        "Authorship partial probability for an author",
        "authorship_partial_author",
        0.15,
        "DESIGN section 5.3 declared authorship likelihood",
    ),
    _add(
        "Authorship fail probability for an author",
        "authorship_fail_author",
        0.05,
        "DESIGN section 5.3 declared authorship likelihood",
    ),
    _add(
        "Authorship pass probability for a non-author",
        "authorship_pass_not_author",
        0.34,
        "DESIGN section 5.3 declared authorship likelihood",
    ),
    _add(
        "Authorship partial probability for a non-author",
        "authorship_partial_not_author",
        0.30,
        "DESIGN section 5.3 declared authorship likelihood",
    ),
    _add(
        "Authorship fail probability for a non-author",
        "authorship_fail_not_author",
        0.36,
        "DESIGN section 5.3 declared authorship likelihood",
    ),
    _add(
        "Authorship answer word minimum",
        "min_answer_words_authorship",
        12,
        "DESIGN section 5.3 fairness gate: a short answer never lowers authorship",
    ),
    _add(
        "Coverage prior not discussed",
        "coverage_prior_not_discussed",
        1.0 / 3.0,
        "DESIGN section 5.3 coverage prior",
    ),
    _add(
        "Coverage prior discussed",
        "coverage_prior_discussed",
        1.0 / 3.0,
        "DESIGN section 5.3 coverage prior",
    ),
    _add(
        "Coverage prior covered",
        "coverage_prior_covered",
        1.0 / 3.0,
        "DESIGN section 5.3 coverage prior",
    ),
    _add(
        "Question bank minimum candidates",
        "question_bank_min",
        12,
        "DESIGN section 5.3: every candidate folder has at least twelve candidates",
    ),
    _add(
        "Answer key minimum characters",
        "answer_key_min_chars",
        4,
        "DESIGN section 5.2: code-level answer key identifiers",
    ),
    _add(
        "Grader level 1 word minimum",
        "grader_level1_words",
        8,
        "DESIGN section 5.3 template grader level map",
    ),
    _add(
        "Grader level 3 word minimum",
        "grader_level3_words",
        40,
        "DESIGN section 5.3 template grader level map",
    ),
    _add(
        "Grader level 4 word minimum",
        "grader_level4_words",
        60,
        "DESIGN section 5.3 template grader level map",
    ),
    _add(
        "Grader quote word cap",
        "grader_quote_max_words",
        40,
        "DESIGN section 5.5: quotes are at most forty words",
    ),
    _add(
        "Grader quote cap",
        "grader_max_quotes",
        3,
        "DESIGN section 5.5: at most three quotes",
    ),
    _add(
        "Grader rationale word cap",
        "grader_rationale_max_words",
        25,
        "DESIGN section 5.5: rationale is at most twenty-five words",
    ),
    _add(
        "Source scan file cap",
        "source_scan_file_cap",
        200,
        "DESIGN section 11: cap the repository injection scan",
    ),
    _add(
        "Source scan bytes per file",
        "source_scan_bytes",
        512 * 1024,
        "DESIGN section 11: cap the repository injection scan",
    ),
    _add(
        "Source scan flag cap",
        "source_scan_flag_cap",
        40,
        "DESIGN section 11: cap the repository injection flags",
    ),
    _add(
        "History minimum commits",
        "min_commits",
        5,
        "DESIGN section 5.3: a history needs enough commits to read authorship",
    ),
    _add(
        "History minimum span days",
        "min_span_days",
        2,
        "DESIGN section 5.3: a history needs a meaningful commit span",
    ),
    _add("Notes answer cap", "notes_answer_cap", 20, "DESIGN section 5.5 note limits"),
    _add(
        "Notes contradicted cap",
        "notes_contradicted_cap",
        20,
        "DESIGN section 5.5 note limits",
    ),
    _add("Notes unclear cap", "notes_unclear_cap", 40, "DESIGN section 5.5 note limits"),
    _add(
        "Notes claim cap",
        "notes_claim_cap",
        6,
        "DESIGN section 5.5: a live interviewer sees the decision-bearing claims only",
    ),
    _add(
        "Notes manipulation cap",
        "notes_manipulation_cap",
        40,
        "DESIGN section 11: manipulation notes are capped independently",
    ),
    _add(
        "Grader prompt head words",
        "grader_llm_head_words",
        1200,
        "DESIGN section 5.5: bound the grading prompt",
    ),
    _add(
        "Grader prompt tail words",
        "grader_llm_tail_words",
        300,
        "DESIGN section 5.5: bound the grading prompt",
    ),
    _add(
        "Answer key maximum tokens",
        "answer_key_max_tokens",
        6,
        "DESIGN section 5.2: code-level answer key identifiers",
    ),
    _add(
        "Answer key minimum tokens",
        "answer_key_min_tokens",
        3,
        "DESIGN section 5.2: code-level answer key identifiers",
    ),
    # --- Milestone 6: bounded deep claim checks ----------------------------
    _add(
        "Claim checks max claims",
        "claim_check_max_claims",
        8,
        "Milestone 6: one batched model call covers at most eight unverified claims",
    ),
    _add(
        "Claim checks max spans per claim",
        "claim_check_max_spans",
        3,
        "Milestone 6: a claim prompt gets at most three candidate spans",
    ),
    _add(
        "Claim check span lines",
        "claim_check_span_lines",
        6,
        "Milestone 6: a candidate or model span covers at most six lines",
    ),
    _add(
        "Claim check prompt characters",
        "claim_check_max_chars",
        6000,
        "Milestone 6: cap the claim-check prompt so one project stays bounded",
    ),
    _add(
        "Claim check minimum quote characters",
        "claim_check_min_quote_chars",
        8,
        "Milestone 6: a model quote must be long enough to be meaningful",
    ),
    _add(
        "Claim check max claim characters",
        "claim_check_max_claim_chars",
        300,
        "Milestone 6: cap the claim text inside the bounded model payload",
    ),
    # --- Milestone 6: file-ranking weights and evidence scan caps -----------
    _add(
        "Centrality importer weight",
        "centrality_importer_weight",
        2.0,
        "DESIGN section 6.4: a file imported by another file ranks higher",
    ),
    _add(
        "Centrality test importer weight",
        "centrality_test_importer_weight",
        1.0,
        "DESIGN section 6.4: a test importing a file is weaker evidence than code",
    ),
    _add(
        "Centrality branch weight",
        "centrality_branch_weight",
        0.6,
        "DESIGN section 6.4: branch density in the file body",
    ),
    _add(
        "Centrality churn weight",
        "centrality_churn_weight",
        0.8,
        "DESIGN section 6.4: commits that touched the file",
    ),
    _add(
        "Centrality line weight",
        "centrality_line_weight",
        0.05,
        "DESIGN section 6.4: file size, deliberately weak",
    ),
    _add(
        "Centrality demotion penalty",
        "centrality_demotion",
        6.0,
        "DESIGN section 6.4: examples, scripts, tests, docs and generated files",
    ),
    _add(
        "Centrality read limit",
        "centrality_read_limit",
        80,
        "DESIGN section 6.4: at most this many files are read for branch density",
    ),
    _add(
        "Requirement evidence scan limit",
        "requirement_evidence_scan_limit",
        25,
        "DESIGN section 6.3: at most this many core files are read for job fit",
    ),
    _add(
        "Commit ranking core-file weight",
        "commit_ranked_weight",
        2.0,
        "Milestone 6b: a changed file the core-file ranking already prefers counts double",
    ),
    # --- Milestone 7 R1: deterministic code-surprisal probing ---------------
    _add(
        "Surprisal budget seconds",
        "surprisal_budget_seconds",
        25,
        "Milestone 7 R1: bounded surprisal pass at start (hard cap 30 s)",
    ),
    _add(
        "Surprisal span cap",
        "surprisal_span_cap",
        6,
        "Milestone 7 R1: at most this many core spans are scored per repository",
    ),
    _add(
        "Surprisal probe count",
        "surprisal_probe_count",
        2,
        "Milestone 7 R1: at most this many probes per template per project",
    ),
    _add(
        "Surprisal minimum score",
        "surprisal_min_score",
        0.0,
        "Milestone 7 R1: a span below this structural score is not probed",
    ),
    _add(
        "Surprisal identifier weight",
        "surprisal_identifier_weight",
        1.0,
        "Milestone 7 R1: weight of identifier rarity in the structural score",
    ),
    _add(
        "Surprisal nested conditional weight",
        "surprisal_nested_if_weight",
        0.5,
        "Milestone 7 R1: nested conditional depth",
    ),
    _add(
        "Surprisal bare handler weight",
        "surprisal_bare_except_weight",
        1.5,
        "Milestone 7 R1: try/except with a bare or broad handler",
    ),
    _add(
        "Surprisal while true weight",
        "surprisal_while_true_weight",
        1.0,
        "Milestone 7 R1: an unbounded while-true loop",
    ),
    _add(
        "Surprisal retry weight",
        "surprisal_retry_weight",
        1.0,
        "Milestone 7 R1: a manual retry/sleep loop",
    ),
    _add(
        "Surprisal bitwise weight",
        "surprisal_bitwise_weight",
        0.5,
        "Milestone 7 R1: bitwise operators",
    ),
    _add(
        "Surprisal regex weight",
        "surprisal_regex_weight",
        1.0,
        "Milestone 7 R1: a regular-expression literal or call",
    ),
    _add(
        "Surprisal magic number weight",
        "surprisal_magic_number_weight",
        0.4,
        "Milestone 7 R1: a numeric constant other than 0, 1 or -1",
    ),
    _add(
        "Surprisal early return weight",
        "surprisal_early_return_weight",
        0.75,
        "Milestone 7 R1: an early return inside a loop",
    ),
    _add(
        "Surprisal nested break weight",
        "surprisal_nested_break_weight",
        0.6,
        "Milestone 7 R1: continue/break inside a nested loop",
    ),
    _add(
        "Surprisal named span weight",
        "surprisal_named_span_weight",
        0.25,
        "Milestone 7 R1: a meaningful AST name is one more construct to explain",
    ),
    _add(
        "Surprisal span token cap",
        "surprisal_span_token_cap",
        64,
        "Milestone 7 R1: at most this many span tokens are carried into a probe",
    ),
    # --- Milestone 7 R2: de-stylised atomic-proposition grader --------------
    _add(
        "Commit cross-check minimum overlap",
        "commit_cross_check_min_overlap",
        1,
        "Milestone 7 R2: a proposition needs this many technical tokens in the commit patch",
    ),
    _add(
        "Grader meta clause minimum tokens",
        "grader_meta_min_tokens",
        2,
        "Milestone 7 R2: a meta clause needs this many concrete technical tokens to be credited",
    ),
    _add(
        "Clause split minimum tokens",
        "clause_split_min_tokens",
        3,
        "Milestone 7 R2: both sides of a clause split need this many technical tokens",
    ),
    _add(
        "Patch cache capacity",
        "patch_cache_capacity",
        32,
        "Milestone 7 R2: at most this many commit patches stay cached",
    ),
    # --- Milestone 7 R3: three-hypothesis active falsification --------------
    _add(
        "Hypothesis prior reader",
        "hypothesis_prior_reader",
        0.5,
        "Milestone 7 R3: reader share of the non-author mass",
    ),
    _add(
        "Hypothesis prior AI assist",
        "hypothesis_prior_ai_assist",
        0.5,
        "Milestone 7 R3: ai-assist share of the non-author mass",
    ),
    _add(
        "Hypothesis author pass likelihood",
        "hypothesis_author_pass",
        0.80,
        "Milestone 7 R3: P(pass | author)",
    ),
    _add(
        "Hypothesis author partial likelihood",
        "hypothesis_author_partial",
        0.15,
        "Milestone 7 R3: P(partial | author)",
    ),
    _add(
        "Hypothesis author fail likelihood",
        "hypothesis_author_fail",
        0.05,
        "Milestone 7 R3: P(fail | author)",
    ),
    _add(
        "Hypothesis reader pass likelihood",
        "hypothesis_reader_pass",
        0.45,
        "Milestone 7 R3: P(pass | reader) on an ordinary turn",
    ),
    _add(
        "Hypothesis reader partial likelihood",
        "hypothesis_reader_partial",
        0.35,
        "Milestone 7 R3: P(partial | reader) on an ordinary turn",
    ),
    _add(
        "Hypothesis reader fail likelihood",
        "hypothesis_reader_fail",
        0.20,
        "Milestone 7 R3: P(fail | reader) on an ordinary turn",
    ),
    _add(
        "Hypothesis reader quirk pass likelihood",
        "hypothesis_reader_quirk_pass",
        0.15,
        "Milestone 7 R3: P(pass | reader) on a quirk probe",
    ),
    _add(
        "Hypothesis reader quirk partial likelihood",
        "hypothesis_reader_quirk_partial",
        0.35,
        "Milestone 7 R3: P(partial | reader) on a quirk probe",
    ),
    _add(
        "Hypothesis reader quirk fail likelihood",
        "hypothesis_reader_quirk_fail",
        0.50,
        "Milestone 7 R3: P(fail | reader) on a quirk probe",
    ),
    _add(
        "Hypothesis AI assist pass likelihood",
        "hypothesis_ai_pass",
        0.55,
        "Milestone 7 R3: P(pass | ai_assist) on an ordinary turn",
    ),
    _add(
        "Hypothesis AI assist partial likelihood",
        "hypothesis_ai_partial",
        0.30,
        "Milestone 7 R3: P(partial | ai_assist) on an ordinary turn",
    ),
    _add(
        "Hypothesis AI assist fail likelihood",
        "hypothesis_ai_fail",
        0.15,
        "Milestone 7 R3: P(fail | ai_assist) on an ordinary turn",
    ),
    _add(
        "Hypothesis AI assist quirk pass likelihood",
        "hypothesis_ai_quirk_pass",
        0.10,
        "Milestone 7 R3: P(pass | ai_assist) on a quirk probe",
    ),
    _add(
        "Hypothesis AI assist quirk partial likelihood",
        "hypothesis_ai_quirk_partial",
        0.25,
        "Milestone 7 R3: P(partial | ai_assist) on a quirk probe",
    ),
    _add(
        "Hypothesis AI assist quirk fail likelihood",
        "hypothesis_ai_quirk_fail",
        0.65,
        "Milestone 7 R3: P(fail | ai_assist) on a quirk probe",
    ),
    _add(
        "Commitment log cap",
        "commitment_log_cap",
        8,
        "Milestone 7 R3: at most this many commitments are kept per project",
    ),
    _add(
        "Commitment token overlap",
        "commitment_token_overlap",
        2,
        "Milestone 7 R3: a later answer must share this many tokens to contradict a commitment",
    ),
    _add(
        "Value-of-information flip margin",
        "voi_flip_margin",
        0.0,
        "Milestone 7 R3: extra distance past a verdict bound before an outcome counts as a flip",
    ),
    # --- Milestone 8b: calibrated negative evidence for repeated bluffing and
    # verified answer-prompt injection ------------------------------------
    _add(
        "Bluff minimum words",
        "bluff_min_words",
        20,
        "Milestone 8b: a long answer is 20+ words, strictly above "
        "min_answer_words_authorship (12), so the short/nervous protection is untouched",
    ),
    _add(
        "Bluff minimum turns",
        "bluff_min_turns",
        3,
        "Milestone 8b: three long unsupported answers establish the repeated-bluff "
        "pattern; the shift applies only to subsequent long unsupported turns, "
        "i.e. the 4th onward",
    ),
    _add(
        "LLR bluff long unsupported",
        "llr_bluff_long_unsupported",
        -1.2,
        "Milestone 8b: per subsequent long unsupported turn; with the forensic "
        "prior clipped at +1.0, three applied shifts give log-odds 1.0 - 3*1.2 = "
        "-2.6 < ln(0.1/0.9) = -2.197, i.e. P(H_author) = 0.069 < "
        "tau_not_author = 0.10",
    ),
    _add(
        "LLR answer injection failed probe",
        "llr_answer_injection_failed_probe",
        -1.5,
        "Milestone 8b: a verified manipulation span plus zero matched code keys; "
        "with the prior at +1.0 one turn leaves -0.5 (P = 0.378), two turns give "
        "1.0 - 3.0 = -2.0, three give 1.0 - 4.5 = -3.5, so one attempt alone can "
        "never accuse",
    ),
    _add(
        "Bluff log-odds cap",
        "bluff_logodds_cap",
        6.0,
        "Milestone 8b: the cumulative answer-channel negative evidence per project "
        "is capped at -6.0 log-odds so a long attack cannot drive the posterior to "
        "a meaningless value",
    ),
    _add(
        "Hypothesis reader bluff fail likelihood",
        "hypothesis_reader_bluff_fail",
        0.15,
        "Milestone 8b: likelihood of a bluff/injection turn under H_reader, so the "
        "non-author split moves toward ai_assist",
    ),
    _add(
        "Hypothesis AI assist bluff fail likelihood",
        "hypothesis_ai_bluff_fail",
        0.85,
        "Milestone 8b: likelihood of a bluff/injection turn under H_ai_assist, so "
        "the same turns move the non-author split toward ai_assist",
    ),
)

ALL = tuple(sorted(REGISTRY + CONSTANTS, key=lambda heuristic: heuristic.key))

# The report keeps only decision-bearing heuristics: the observed registry rows
# and the three rank ownership weights that the ranking key uses.  Formatting
# and cap constants stay registered (and readable through ``constant_value``)
# but are not printed in the report table.
REPORT_CONSTANT_KEYS = (
    "rank_ownership_author",
    "rank_ownership_inconclusive",
    "rank_ownership_not_author",
)


def constant_value(key, default=None):
    """Return the configured value of one registry constant."""
    for heuristic in CONSTANTS:
        if heuristic.key == key:
            return heuristic.threshold
    return default


def evaluate(features, entries=None):
    """Evaluate the registry entries; a missing value becomes ``n/a`` in the report."""
    results = []
    for heuristic in entries if entries is not None else ALL:
        try:
            value = heuristic.compute(features)
        except Exception:
            value = None
        results.append(
            HeuristicResult(
                name=heuristic.name,
                key=heuristic.key,
                raw_value=value,
                threshold=heuristic.threshold,
                verdict=heuristic.describe(value, heuristic.threshold),
                source=heuristic.source,
            )
        )
    return results


def to_report(results):
    return [result.to_json() for result in results]


def report_rows(features):
    """The decision-bearing heuristic rows for ``report.heuristics``."""
    entries = list(REGISTRY) + [
        heuristic for heuristic in CONSTANTS if heuristic.key in REPORT_CONSTANT_KEYS
    ]
    return to_report(evaluate(features, entries))
