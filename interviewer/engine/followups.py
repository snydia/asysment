"""Concrete, code-anchored follow-up questions (DESIGN 5.5).

``record`` always answers with a follow-up that names the anchored file and
line range when the answer was empty, looked like a placeholder, or missed the
anchored code.  A passing answer is the only case with ``follow_up: null``.
"""

from ..util.text import complete_sentences, is_placeholder_answer, normalize_ws
from ..report.requirement_evidence import explain


def _location(anchor):
    """``'(label, path, start, end)'`` for a code or commit anchor."""
    if not isinstance(anchor, dict):
        return "", None, None, None
    kind = anchor.get("type")
    if kind == "code":
        path = anchor.get("path") or ""
        start = anchor.get("start_line")
        end = anchor.get("end_line")
        if not path or not isinstance(start, int) or not isinstance(end, int):
            return "", None, None, None
        return "`%s` lines %d-%d" % (path, start, end), path, start, end
    if kind == "commit":
        sha = anchor.get("commit") or ""
        if not isinstance(sha, str) or not sha:
            return "", None, None, None
        return "commit `%s`" % sha[:7], None, None, None
    return "", None, None, None


def _names_path(answer, path):
    """True when the answer already refers to the anchored file."""
    if not answer or not path:
        return False
    lowered = normalize_ws(answer).casefold()
    if path.casefold() in lowered:
        return True
    base = path.rsplit("/", 1)[-1].casefold()
    return bool(base) and base in lowered


def anchored_follow_up(turn, grade=None):
    """One sentence that names the anchored path and line range."""
    grade = grade if isinstance(grade, dict) else (getattr(turn, "grade", None) or {})
    answer = getattr(turn, "answer", "") or ""
    anchor = getattr(turn, "anchor", None)
    kind = anchor.get("type") if isinstance(anchor, dict) else None
    location, path, start, end = _location(anchor)
    if location:
        if not answer.strip():
            text = (
                "You did not answer. Read %s and tell me what it does when its "
                "input is empty or malformed." % location
            )
        elif is_placeholder_answer(answer):
            text = (
                "That looked like a placeholder rather than your own words. "
                "What does %s actually do, step by step?" % location
            )
        elif kind == "commit":
            text = (
                "Your answer did not discuss %s. What did that commit change, "
                "and why?" % location
            )
        elif _names_path(answer, path):
            text = (
                "Your answer mentioned `%s`. Which branch in lines %d-%d would "
                "you change first, and why?" % (path, start, end)
            )
        else:
            text = (
                "Your answer did not mention `%s`. Which branch in lines %d-%d "
                "would you change first, and why?" % (path, start, end)
            )
    else:
        text = (
            "Which file of the project contains that work, and what does that "
            "part do when the input is empty?"
        )
    return complete_sentences(normalize_ws(text))


def requirement_follow_up(requirement):
    """One line naming what would substantiate an unattached requirement."""
    return complete_sentences(
        "Which part of your work shows this requirement? %s" % explain(requirement)
    )
