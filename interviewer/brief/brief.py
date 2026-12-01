"""Brief assembly (schema ``brief``).

The reply is built from forensic facts only, then passed through the verifier
last (DESIGN section 6.5).  Every statement carries at least one resolving
``code``, ``commit`` or ``build`` evidence object; a ``verified`` claim carries
repository evidence plus its raw resume quote.
"""

import re

from ..evidence.model import Evidence, Statement
from ..heuristics import constant_value
from ..util.text import normalize_ws

PLAN = (
    ("ownership", "Ask which parts of each project the candidate wrote, then compare with the commit history."),
    ("understanding", "Ask what each project does and how its main parts work."),
    ("design_reasoning", "Ask why the project is built the way it is and which trade-offs were made."),
    ("job_fit", "Ask how each project relates to the must-have requirements of the job description."),
)

_HEADING = re.compile(r"^#{1,6}\s")
_FENCE = re.compile(r"^\s*(?:```|~~~)")
_HTML_LINE = re.compile(r"^\s*<")
_BADGE = re.compile(r"shields\.io|^\s*\[!\[|^\s*!\[")
_MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MARKDOWN_MARKS = re.compile(r"\*\*|__|`|\*")


def _line_count(facts, path):
    return (facts.get("file_lines") or {}).get(path)


def _primary_code(project):
    facts = project.facts_map
    index = project.index
    if index is None:
        return None
    candidates = []
    for path in index.files:
        count = _line_count(facts, path)
        if count:
            candidates.append((path, count))
    if not candidates:
        return None
    readmes = [item for item in candidates if "/" not in item[0] and item[0].lower().startswith("readme")]
    path, count = readmes[0] if readmes else candidates[0]
    return Evidence(kind="code", repo=project.repo, path=path, start_line=1, end_line=min(count, 3))


def _test_code(project):
    if project.index is None:
        return None
    facts = project.facts_map
    for test in project.index.tests:
        count = _line_count(facts, test.path)
        if not count:
            continue
        start = max(1, test.line)
        end = min(count, start + 2)
        return Evidence(kind="code", repo=project.repo, path=test.path, start_line=start, end_line=end)
    return None


def _build_quote(build):
    lines = [line.strip() for line in (build.log_text or "").split("\n") if line.strip()]
    if not lines:
        lines = [line.strip() for line in (build.run_output_text or "").split("\n") if line.strip()]
    if not lines:
        return None
    if build.status == "failure":
        chosen = None
        for line in lines:
            if "error" in line.lower() or "fatal" in line.lower():
                chosen = line
                break
        if chosen is None:
            chosen = lines[0]
    else:
        chosen = lines[-1]
    chosen = normalize_ws(chosen)
    return chosen[:120] if chosen else None


def _statements(project, facts):
    statements = []
    history = project.history
    build = project.build
    commit_evidence = None
    if history is not None and history.latest_commit:
        commit_evidence = Evidence(kind="commit", repo=project.repo, commit=history.latest_commit)
        statements.append(
            Statement(
                text="The branch main has %d commit(s). The latest one is %s."
                % (history.commit_count, history.latest_commit),
                evidence=(commit_evidence,),
            )
        )
    code = _primary_code(project)
    if code is not None and project.index is not None:
        items = [code]
        if commit_evidence is not None:
            items.append(commit_evidence)
        statements.append(
            Statement(
                text="The repository has %d file(s) on main. The cited lines are the start of %s."
                % (len(project.index.files), code.path),
                evidence=tuple(items),
            )
        )
    if history is not None and project.identity is not None:
        share = history.commit_share
        share_text = "n/a" if share is None else "%.1f%%" % (share * 100.0)
        items = [commit_evidence] if commit_evidence is not None else []
        if items:
            statements.append(
                Statement(
                    text="The resume matches the git authors with confidence %s; the candidate "
                    "authored %d of %d commit(s) on main (%s)."
                    % (project.identity.level, history.candidate_commits, history.commit_count, share_text),
                    evidence=tuple(items),
                )
            )
    test_code = _test_code(project)
    if test_code is not None and project.index is not None:
        first = project.index.tests[0]
        statements.append(
            Statement(
                text="The code index finds %d test case(s); the first is %s in %s."
                % (len(project.index.tests), first.name, first.path),
                evidence=(test_code,),
            )
        )
    if build is not None and project.repo is not None:
        quote = _build_quote(build)
        item = Evidence(kind="build", repo=project.repo, quote=quote) if quote else Evidence(
            kind="build", repo=project.repo
        )
        statements.append(
            Statement(
                text="The build command `%s` ended with exit code %s, so the build status is %s."
                % (build.build_command or "unknown", build.build_exit_code, build.status),
                evidence=(item,),
            )
        )
    return statements


def _readme_sentence(text, max_chars):
    """Return the first prose paragraph of a README as one short sentence.

    Headings, badges, HTML tag lines and fenced code are skipped, markdown
    emphasis, backticks and link targets are stripped, and the result is cut at
    a word boundary.  Returns ``None`` when the README has no usable prose.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    paragraph = []
    in_fence = False
    for line in text.split("\n"):
        stripped = line.strip()
        if _FENCE.match(line):
            if paragraph:
                break
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if not stripped:
            if paragraph:
                break
            continue
        if _HEADING.match(stripped) or _HTML_LINE.match(stripped) or _BADGE.search(stripped):
            if paragraph:
                break
            continue
        paragraph.append(stripped)
    if not paragraph:
        return None
    joined = normalize_ws(_MARKDOWN_MARKS.sub("", _MARKDOWN_LINK.sub(r"\1", " ".join(paragraph))))
    if not joined:
        return None
    if len(joined) > max_chars:
        cut = joined[:max_chars]
        space = cut.rfind(" ")
        if space > 0:
            cut = cut[:space]
        joined = cut.rstrip(" ,;:-")
    return joined or None


def _overview(project):
    if project.repo is None:
        return "Resume project %s; no repository is linked to it." % project.name
    index = project.index
    history = project.history
    files = len(index.files) if index is not None else 0
    commits = history.commit_count if history is not None else 0
    languages = ", ".join(name for name, _count in (index.languages if index is not None else ()))
    base = "Repository %s on branch main: %d file(s), %d commit(s), languages %s." % (
        project.repo,
        files,
        commits,
        languages or "unknown",
    )
    readme = _readme_sentence(
        project.facts_map.get("readme_text"), constant_value("overview_readme_chars", 200)
    )
    if readme:
        end = "" if readme.endswith((".", "!", "?")) else "."
        return "%s%s %s" % (readme, end, base)
    return base


def _relevance_text(project):
    score = project.relevance_score
    if project.repo is None:
        base = "No repository; relevance is read from the resume text only."
    else:
        base = "Compared with the job description using the deterministic detectors."
    if score is None:
        return base
    return "%s Must-have groups covered: %d; nice-to-have groups covered: %d; keyword overlap: %d." % (
        base,
        score.must_coverage,
        score.nice_coverage,
        score.keyword_score,
    )


def build_brief(projects, requirements, extra_repos=(), repo_less=(), store=None, turns=None):
    """Build the brief, then verify it last (DESIGN section 6.5)."""
    brief_projects = []
    failed = 0
    for project in projects:
        if project.build is not None and project.build.status == "failure":
            failed += 1
        statements = _statements(project, project.facts_map)
        if project.extra:
            relevance = (
                "Extra repository: it is a repository of the candidate with no matching resume "
                "project. Statements use git and build facts only."
            )
        else:
            relevance = _relevance_text(project)
        brief_projects.append(
            {
                "name": project.name,
                "repo": project.repo,
                "overview": _overview(project),
                "relevance": relevance,
                "build_status": project.build_status,
                "claims": [claim.to_json() for claim in project.claims],
                "statements": [statement.to_json() for statement in statements],
            }
        )
    matched = sum(1 for project in projects if project.repo is not None and not project.extra)
    has_statement = any(project["statements"] for project in brief_projects)
    ending = (
        "Every statement cites code, commit or build evidence from branch main."
        if has_statement
        else "No repository-backed statement is available for this resume."
    )
    summary = (
        "Matched %d resume project(s) to repositories; %d extra repository(ies) without a resume "
        "project; %d failed build(s); %d resume project(s) without a repository. %s"
        % (matched, len(list(extra_repos)), failed, len(list(repo_less)), ending)
    )
    brief = {
        "summary": summary,
        "projects": brief_projects,
        "plan": [{"area": area, "focus": focus} for area, focus in PLAN],
    }
    if store is not None:
        from ..evidence.verify import verify_reply

        brief, _downgrades = verify_reply("brief", brief, store, turns)
    return brief
