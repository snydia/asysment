"""Deterministic question bank (DESIGN sections 2.2, 5.2 and 8.4).

Every candidate is anchored to committed ``main`` or to the candidate's own
resume text, so a suggestion never needs the language model and never leaks a
fabricated line.  Templates are a fixed list; a counterfactual is appended for
the artifact types the code index detected.
"""

import hashlib
import re
from dataclasses import replace

from ..analysis.centrality import is_demoted
from ..analysis.surprisal import format_probe, rank_spans
from ..heuristics import constant_value
from ..report.requirement_evidence import attachable, project_evidence
from ..util.text import is_boilerplate
from .state import AREAS, AREA_ORDER, QuestionCandidate

_ANSWER_KEY_MAX = constant_value("answer_key_max_tokens", 6)
_ANSWER_KEY_MIN = constant_value("answer_key_min_tokens", 3)
_COMMIT_RANKED_WEIGHT = float(constant_value("commit_ranked_weight", 2.0))
_SURPRISAL_SPAN_CAP = int(constant_value("surprisal_span_cap", 6))
_SURPRISAL_PROBE_COUNT = int(constant_value("surprisal_probe_count", 2))
_SURPRISAL_MIN_SCORE = float(constant_value("surprisal_min_score", 0.0))

_TOKEN = re.compile(r"[a-z0-9_+#.]{4,}")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]{3,}")
_WORD = re.compile(r"[A-Za-z0-9_+#.]+")
_STRING = re.compile(r"""(?:"([^"\\\n]{3,80})"|'([^'\\\n]{3,80})')""")

_STOPWORDS = frozenset(
    (
        "this",
        "that",
        "with",
        "from",
        "when",
        "what",
        "your",
        "have",
        "will",
        "would",
        "which",
        "there",
        "their",
        "about",
        "into",
        "over",
        "then",
        "than",
        "them",
        "they",
        "been",
        "were",
        "also",
        "more",
        "most",
        "some",
        "such",
        "only",
        "just",
        "like",
        "make",
        "made",
        "does",
        "done",
        "file",
        "code",
    )
)

_TEMPLATE_ORDER = (
    "ownership_change",
    "understanding_symbol",
    "design_change",
    "tests_gap",
    "storage_crash",
    "http_traffic",
    "cli_large",
    "commit_walkthrough",
    "overview",
    "requirements_link",
    "surprisal_probe",
    "mutation_probe",
    "commit_probe",
    "commitment_probe",
)

# Templates that only a person with repository-specific knowledge can answer.
# The policy and the belief update treat them as quirk probes (Milestone 7).
_QUIRK_TEMPLATES = frozenset(
    (
        "surprisal_probe",
        "mutation_probe",
        "commit_probe",
        "commitment_probe",
        "commit_walkthrough",
    )
)

_REASONS = {
    "ownership_change": "Ownership: level 2 means knowing what you changed and why.",
    "understanding_symbol": "Understanding: level 2 is how the code behaves at the edges.",
    "design_change": "Design reasoning: level 3 is trade-offs and future load.",
    "tests_gap": "Job fit: connect the tests to the testing requirement.",
    "storage_crash": "Design reasoning: failure handling inside the storage path.",
    "http_traffic": "Design reasoning: trade-offs under a hundred times the traffic.",
    "cli_large": "Understanding: edge behaviour with an input far above the norm.",
    "commit_walkthrough": "Ownership: history knowledge the README does not give.",
    "overview": "Project overview: level 1 is what the project does.",
    "requirements_link": "Job fit: link your work to one job-description requirement.",
    "surprisal_probe": "Understanding: unusual code is the hardest thing to explain without having written it.",
    "mutation_probe": "Understanding: predict the behaviour change of a one-token mutation.",
    "commit_probe": "Ownership: the line's own history, not the README.",
    "commitment_probe": "Design reasoning: the earlier claim either still holds or it does not.",
}

_FOLLOW_UP = {
    "ownership_change": "Which part of that change was hardest to get right, and how did you check it?",
    "understanding_symbol": "Which input would break that behaviour, and what happens then?",
    "design_change": "What would you measure first if the load grew ten times?",
    "tests_gap": "Which missing case would you add first, and why that one?",
    "storage_crash": "How would you detect a half-written record on the next start?",
    "http_traffic": "Where would the first bottleneck appear under that load?",
    "cli_large": "How would you stream that input instead of holding it in memory?",
    "commit_walkthrough": "What did you learn from that commit that the README omits?",
    "overview": "Which part of the project did you build yourself?",
    "requirements_link": "Which requirement is least covered by your work, and why?",
    "surprisal_probe": "Which input reaches that branch, and what breaks if it goes away?",
    "mutation_probe": "Which test would catch that behaviour change, and why?",
    "commit_probe": "What was the state of that line before that commit?",
    "commitment_probe": "What in the code would prove that claim wrong?",
}

_COUNTERFACTUALS = {
    "storage_crash": "What happens if the process crashes halfway through a write?",
    "http_traffic": "What changes if traffic grows a hundred times?",
    "tests_clock": "Which tests break if the system clock is wrong?",
    "cli_large": "What happens if the input is 1 GB?",
}

_REQUIREMENT_TYPES = {
    "storage_crash": ("data_storage", "design"),
    "http_traffic": ("http_api", "design"),
    "cli_large": ("design", "programming"),
    "tests_gap": ("testing",),
    "requirements_link": ("design", "testing", "programming"),
    "design_change": ("design",),
}

_SOURCE_SUFFIXES = (
    ".py",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".java",
    ".c",
    ".h",
    ".cc",
    ".cpp",
    ".hpp",
    ".go",
    ".rs",
)


def _one_line(value):
    return re.sub(r"[ \t\r\n]+", " ", value or "").strip(" ")


def _embed_fragment(text):
    """Lowercase a sentence fragment embedded mid-sentence.

    Only an uppercase ASCII letter followed by a lowercase letter is changed,
    so ``What`` becomes ``what`` while acronyms (``HTTP``) and identifiers are
    left exactly as they are.
    """
    text = text or ""
    if len(text) >= 2 and "A" <= text[0] <= "Z" and "a" <= text[1] <= "z":
        return text[0].lower() + text[1:]
    return text


def _is_documentation_path(path):
    """True for paths that carry no code change for a walkthrough question."""
    lowered = (path or "").replace("\\", "/").lower()
    if not lowered:
        return True
    if lowered.startswith("docs/"):
        return True
    base = lowered.rsplit("/", 1)[-1]
    if base in ("license", "notice", "copying"):
        return True
    return lowered.endswith((".md", ".rst", ".txt", ".adoc"))


# Packaging, configuration and generated bookkeeping files are not the code a
# commit walkthrough is about.  They must be demoted and their filename tokens
# must never reach an answer key.
_CONFIG_BASES = frozenset(
    (
        "pyproject.toml",
        "setup.py",
        "setup.cfg",
        "pipfile",
        "pipfile.lock",
        "poetry.lock",
        "package.json",
        "package-lock.json",
        "yarn.lock",
        "requirements.txt",
        "manifest.in",
        "makefile",
        "dockerfile",
        ".gitignore",
        ".dockerignore",
    )
)
_DOC_CONFIG_TOKENS = frozenset(
    (
        "demo",
        "demo.py",
        "readme",
        "readme.md",
        "pyproject",
        "pyproject.toml",
        "toml",
        "license",
        "licence",
        "requirements",
        "setup",
        "cfg",
        "ini",
        "yaml",
        "yml",
        "json",
        "lock",
        "md",
        "rst",
        "txt",
        "adoc",
        "dockerfile",
        "makefile",
        "poetry",
        "pipfile",
        "manifest",
        "changelog",
    )
)


def _is_core_change(path):
    """True only for a real source change a walkthrough question can anchor."""
    if not isinstance(path, str) or not path:
        return False
    lowered = path.replace("\\", "/").lower()
    if is_demoted(path) or _is_documentation_path(path):
        return False
    if not lowered.endswith(_SOURCE_SUFFIXES):
        return False
    base = lowered.rsplit("/", 1)[-1]
    if base in _CONFIG_BASES:
        return False
    return not base.startswith(
        ("readme", "license", "licence", "requirements", "setup", "pyproject", "changelog")
    )


def _change_path(change):
    path = change[0] if change else ""
    if not isinstance(path, str):
        return ""
    if "=>" in path:
        # A rename reports ``old => new``; the new path is the code that moved.
        path = path.rsplit("=>", 1)[-1].strip()
    return path


def _change_lines(change):
    try:
        added = int(change[1])
        deleted = int(change[2])
    except (TypeError, ValueError, IndexError):
        return 0
    return max(0, added) + max(0, deleted)


def _commit_impact(changes, ranked):
    """``(score, core_lines)`` for one commit's numstat changes.

    Core source lines raise the score and lines in demo/docs/packaging/config
    files lower it, so a commit that only touches a demo, README or pyproject
    file is demoted below a real code commit.  Core files the ranking already
    prefers count double.
    """
    ranked_set = set(path for path in ranked or () if isinstance(path, str))
    score = 0.0
    core_lines = 0
    for change in changes or ():
        path = _change_path(change)
        lines = _change_lines(change)
        if not path or not lines:
            continue
        if _is_core_change(path):
            core_lines += lines
            score += lines * (_COMMIT_RANKED_WEIGHT if path in ranked_set else 1.0)
        else:
            score -= lines
    return score, core_lines



def _unique(sequence, limit):
    seen = []
    for token in sequence:
        if token not in seen:
            seen.append(token)
        if len(seen) >= limit:
            break
    return seen


def _tokens(text, limit=_ANSWER_KEY_MAX):
    result = []
    for token in _TOKEN.findall((text or "").lower()):
        if is_boilerplate(token):
            continue
        result.append(token)
    return tuple(_unique(result, limit))


def _identifiers(text):
    counts = {}
    for match in _IDENTIFIER.finditer(text or ""):
        token = match.group(0)
        if token.casefold() in _STOPWORDS or is_boilerplate(token):
            continue
        counts[token] = counts.get(token, 0) + 1
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0].casefold()))
    return [name for name, _count in ordered]


def _string_tokens(text):
    """Domain string literals such as a Markdown heading or a JSON key."""
    result = []
    for match in _STRING.finditer(text or ""):
        literal = match.group(1) or match.group(2) or ""
        for token in _IDENTIFIER.findall(literal):
            lowered = token.casefold()
            if lowered in _STOPWORDS or is_boilerplate(token):
                continue
            result.append(lowered)
    return result


def _path_names(parts):
    """File stems and basenames carried by path-like answer-key inputs."""
    names = set()
    for part in parts:
        if not isinstance(part, str):
            continue
        lowered = part.strip().lower().replace("\\", "/")
        if "/" not in lowered and not lowered.endswith(_SOURCE_SUFFIXES):
            continue
        base = lowered.rsplit("/", 1)[-1]
        if base:
            names.add(base)
        for suffix in _SOURCE_SUFFIXES:
            if base.endswith(suffix):
                names.add(base[: -len(suffix)])
    return names


def _answer_key(*parts, **kwargs):
    exclude = {str(value).casefold() for value in (kwargs.get("exclude") or ()) if value}
    excluded_paths = _path_names(parts)
    tokens = []
    for part in parts:
        source = part if isinstance(part, str) else ""
        candidates = _identifiers(source) + _string_tokens(source) + list(
            _tokens(source, _ANSWER_KEY_MAX)
        )
        for token in candidates:
            lowered = token.casefold()
            if lowered in exclude or lowered in excluded_paths:
                continue
            if token not in tokens:
                tokens.append(token)
            if len(tokens) >= _ANSWER_KEY_MAX:
                break
        if len(tokens) >= _ANSWER_KEY_MAX:
            break
    # A too-short key is better than an invented generic one.
    return tuple(tokens[:_ANSWER_KEY_MAX])


def _read_span(code_reader, repo, path, start, end):
    if code_reader is None:
        return ""
    try:
        text = code_reader(repo, path)
    except TypeError:
        try:
            text = code_reader(repo)
        except Exception:
            return ""
    except Exception:
        return ""
    if not isinstance(text, str):
        return ""
    lines = text.splitlines()
    first = max(1, int(start))
    last = max(first, int(end))
    return "\n".join(lines[first - 1 : last])


def _key_for(code_reader, repo, path, start, end, *extra, **kwargs):
    # AST function/class names are the strongest key, so they come first.
    preferred = tuple(kwargs.get("prefer") or ())
    return _answer_key(
        *(preferred + (_read_span(code_reader, repo, path, start, end),) + extra),
        exclude=kwargs.get("exclude") or (),
    )


def _requirement_ids(requirements, types, evidence=None, limit=3):
    result = []
    for requirement in requirements or ():
        if getattr(requirement, "type", "") not in types:
            continue
        # A requirement is attached only when this project can substantiate it.
        if evidence is not None and not attachable(requirement, evidence):
            continue
        requirement_id = getattr(requirement, "id", "")
        if requirement_id and requirement_id not in result:
            result.append(requirement_id)
        if len(result) >= limit:
            break
    return tuple(result)


def _code_anchor(store, repo, path, start, end):
    if store is None or not repo or not path:
        return None
    try:
        return store.code_span(repo, path, int(start), int(end)).to_json()
    except Exception:
        return None


def _commit_anchor(store, repo, sha):
    if store is None or not repo or not sha:
        return None
    try:
        return store.commit(repo, sha).to_json()
    except Exception:
        return None


def _resume_anchor(store, text):
    if store is None or not text:
        return None
    quote = _one_line(text)
    words = quote.split(" ")
    if len(words) > 12:
        quote = " ".join(words[:12])
    try:
        return store.resume(quote).to_json()
    except Exception:
        return None


def _files(project):
    ranked = getattr(project, "facts_map", {}).get("ranked_files") or ()
    if ranked:
        return list(ranked)
    lines = getattr(project, "facts_map", {}).get("file_lines") or {}
    return sorted(path for path in lines if isinstance(path, str))


def _source_files(project):
    paths = [path for path in _files(project) if path.lower().endswith(_SOURCE_SUFFIXES)]
    return paths


def _facts_of(project, kind):
    result = []
    for fact in getattr(project, "facts", ()) or ():
        if getattr(fact, "kind", "") != kind:
            continue
        # A demo or tooling file can never anchor a question about core work.
        if is_demoted(getattr(fact, "path", "")):
            continue
        result.append(fact)
    return result


def _symbol(project):
    index = getattr(project, "index", None)
    if index is None:
        return None
    ranked = list(getattr(project, "facts_map", {}).get("ranked_files") or ())
    order = {path: position for position, path in enumerate(ranked)}
    symbols = [
        symbol
        for symbol in (getattr(index, "symbols", ()) or ())
        if getattr(symbol, "kind", "") in ("function", "method", "class")
    ]
    symbols.sort(
        key=lambda symbol: (
            order.get(getattr(symbol, "path", ""), len(order) + 1),
            int(getattr(symbol, "start_line", 0)),
            getattr(symbol, "name", ""),
        )
    )
    return symbols[0] if symbols else None


def _test(project):
    index = getattr(project, "index", None)
    if index is None:
        return None
    tests = list(getattr(index, "tests", ()) or ())
    return tests[0] if tests else None


def _file_symbols(project, path, limit=4):
    """Function and class names defined in one file, for the answer key."""
    index = getattr(project, "index", None)
    if index is None or not path:
        return []
    names = []
    for symbol in getattr(index, "symbols", ()) or ():
        if getattr(symbol, "path", "") != path:
            continue
        if getattr(symbol, "kind", "") not in ("function", "method", "class"):
            continue
        name = getattr(symbol, "name", "")
        if name and name not in names:
            names.append(name)
        if len(names) >= limit:
            break
    return names


def _line_count(project, path, limit):
    count = (getattr(project, "facts_map", {}).get("file_lines") or {}).get(path)
    if not count:
        return None
    return max(1, min(int(count), int(limit)))


def _candidate(project, area, target, template_id, question, anchor, answer_key,
               requirement_ids=(), relevance_rank=0, project_name=None, follow_up=None,
               quirk=None):
    name = project_name if project_name is not None else getattr(project, "name", "")
    question = _one_line(question)
    if not question:
        return None
    identifier = "%s:%s:%s:%d" % (
        template_id,
        name,
        getattr(project, "resume_order", relevance_rank),
        target,
    )
    return QuestionCandidate(
        id=identifier,
        project=name,
        area=area,
        target_level=int(target),
        template_id=template_id,
        question=question,
        reason=_one_line(_REASONS.get(template_id, "")),
        anchor=anchor,
        answer_key=tuple(answer_key or ()),
        requirement_ids=tuple(requirement_ids or ()),
        relevance_rank=int(relevance_rank),
        follow_up=_one_line(follow_up or _FOLLOW_UP.get(template_id, "")) or None,
        quirk=(template_id in _QUIRK_TEMPLATES) if quirk is None else bool(quirk),
    )


def _surprisal_candidates(project, relevance_rank, store, code_reader, spans):
    """``surprisal_probe``, ``mutation_probe`` and ``commit_probe`` candidates.

    Only the top ranked core spans are probed, every candidate is anchored to
    committed ``main`` and a span whose anchor does not resolve is skipped.  The
    function is pure given the spans, so two runs build the same bank.
    """
    name = getattr(project, "name", "")
    repo = getattr(project, "repo", None)
    if not repo or code_reader is None or not spans:
        return []
    limit = max(0, _SURPRISAL_PROBE_COUNT)
    chosen = [
        span
        for span in spans
        if float(getattr(span, "score", 0.0) or 0.0) >= _SURPRISAL_MIN_SCORE
    ][:limit]
    result = []
    for span in chosen:
        path = getattr(span, "path", "")
        start = int(getattr(span, "start_line", 1) or 1)
        end = int(getattr(span, "end_line", start) or start)
        anchor = _code_anchor(store, repo, path, start, end)
        if anchor is None:
            continue
        key = _key_for(
            code_reader,
            repo,
            path,
            start,
            end,
            path,
            prefer=(getattr(span, "name", "") or "",),
            exclude=(name,) + tuple(_DOC_CONFIG_TOKENS),
        )
        candidate = _candidate(
            project,
            "understanding",
            3,
            "surprisal_probe",
            "In `%s`, the code at line %d does something unusual. "
            "Why is it written that way, and what breaks if it changes?"
            % (path, start),
            anchor,
            key,
            relevance_rank=relevance_rank,
        )
        if candidate is not None:
            # One probe per span: the start line makes the id unique when two
            # spans share a project, level and template.
            result.append(replace(candidate, id="%s:%d" % (candidate.id, start)))
        payload = format_probe(span, _read_span(code_reader, repo, path, start, end))
        mutation = payload.get("mutation") if isinstance(payload, dict) else None
        if isinstance(mutation, dict):
            question = "If `%s` on line %d of `%s` became `%s`, what behaviour would change?" % (
                mutation.get("before", ""),
                int(mutation.get("line", start) or start),
                path,
                mutation.get("after", ""),
            )
        else:
            question = "In `%s`, explain the exact behaviour of line %d." % (path, start)
        candidate = _candidate(
            project,
            "understanding",
            3,
            "mutation_probe",
            question,
            anchor,
            key,
            relevance_rank=relevance_rank,
        )
        if candidate is not None:
            result.append(replace(candidate, id="%s:%d" % (candidate.id, start)))

    commit = _commit_probe_candidate(project, relevance_rank, store, code_reader, chosen, name,
                                     repo)
    if commit is not None:
        result.append(commit)
    return result


def _commit_probe_candidate(project, relevance_rank, store, code_reader, spans, name, repo):
    """One ``commit_probe`` for the blame sha of the highest ranked span."""
    try:
        from ..analysis.gitrepo import GitRepo

        git = GitRepo(_repo_path(store, repo))
    except Exception:
        return None
    for span in spans:
        path = getattr(span, "path", "")
        start = int(getattr(span, "start_line", 1) or 1)
        end = int(getattr(span, "end_line", start) or start)
        middle = start + (end - start) // 2
        try:
            rows = git.blame_range(path, middle, middle)
        except Exception:
            rows = []
        sha = rows[0][0] if rows else ""
        if not sha:
            continue
        anchor = _commit_anchor(store, repo, sha)
        if anchor is None:
            continue
        subject = ""
        try:
            for commit in git.commits():
                if getattr(commit, "sha", "") == sha:
                    subject = _one_line(getattr(commit, "subject", ""))
                    break
        except Exception:
            subject = ""
        label = subject or sha[:7]
        span_text = _read_span(code_reader, repo, path, start, end)
        return _candidate(
            project,
            "ownership",
            3,
            "commit_probe",
            "Line %d of `%s` was last changed in commit `%s`. "
            "What did that change do, and why was it needed?"
            % (middle, path, label),
            anchor,
            _key_for(
                code_reader,
                repo,
                path,
                start,
                end,
                span_text,
                subject,
                prefer=(getattr(span, "name", "") or "",),
                exclude=(name,) + tuple(_DOC_CONFIG_TOKENS),
            ),
            relevance_rank=relevance_rank,
        )
    return None


def _project_candidates(project, relevance_rank, requirements, store, code_reader=None,
                        surprisal_spans=None):
    name = getattr(project, "name", "")
    repo = getattr(project, "repo", None)
    result = []
    evidence = project_evidence(project, code_reader)
    source_files = _source_files(project)
    chosen = source_files[0] if source_files else (_files(project)[0] if _files(project) else None)

    if chosen:
        count = _line_count(project, chosen, 3)
        anchor = _code_anchor(store, repo, chosen, 1, max(1, count or 1))
        if anchor is not None:
            result.append(
                _candidate(
                    project,
                    "ownership",
                    2,
                    "ownership_change",
                    "Walk me through what you changed in `%s` and why." % chosen,
                    anchor,
                    _key_for(
                        code_reader,
                        repo,
                        chosen,
                        1,
                        max(1, count or 1),
                        chosen,
                        prefer=_file_symbols(project, chosen),
                        exclude=(name,),
                    ),
                    relevance_rank=relevance_rank,
                )
            )

    symbol = _symbol(project)
    if symbol is not None:
        end = min(int(getattr(symbol, "end_line", 1)), int(getattr(symbol, "start_line", 1)) + 20)
        anchor = _code_anchor(
            store, repo, getattr(symbol, "path", ""), getattr(symbol, "start_line", 1), end
        )
        if anchor is not None:
            result.append(
                _candidate(
                    project,
                    "understanding",
                    2,
                    "understanding_symbol",
                    "What happens in `%s` when the input is empty or invalid?" % symbol.name,
                    anchor,
                    _key_for(
                        code_reader,
                        repo,
                        getattr(symbol, "path", ""),
                        getattr(symbol, "start_line", 1),
                        end,
                        symbol.name,
                        getattr(symbol, "path", ""),
                    ),
                    relevance_rank=relevance_rank,
                )
            )

    if chosen:
        count = _line_count(project, chosen, 20)
        anchor = _code_anchor(store, repo, chosen, 1, max(1, count or 1))
        if anchor is not None:
            result.append(
                _candidate(
                    project,
                    "design_reasoning",
                    3,
                    "design_change",
                    "Why is `%s` built this way, and what would you change if load grew a lot?"
                    % chosen,
                    anchor,
                    _key_for(
                        code_reader,
                        repo,
                        chosen,
                        1,
                        max(1, count or 1),
                        chosen,
                        "design",
                        "tradeoff",
                        prefer=_file_symbols(project, chosen),
                        exclude=(name,),
                    ),
                    _requirement_ids(
                        requirements, _REQUIREMENT_TYPES["design_change"], evidence
                    ),
                    relevance_rank,
                )
            )

    test = _test(project)
    if test is not None:
        path = getattr(test, "path", "")
        line = int(getattr(test, "line", 1))
        anchor = _code_anchor(store, repo, path, line, line + 2)
        if anchor is not None:
            result.append(
                _candidate(
                    project,
                    "job_fit",
                    2,
                    "tests_gap",
                    "Your tests in `%s` cover some behaviour. Which cases do they not cover?"
                    % path,
                    anchor,
                    _key_for(
                        code_reader,
                        repo,
                        path,
                        line,
                        line + 2,
                        path,
                        getattr(test, "name", ""),
                        exclude=(name,),
                    ),
                    _requirement_ids(
                        requirements, _REQUIREMENT_TYPES["tests_gap"], evidence
                    ),
                    relevance_rank,
                )
            )

    for kind, template_id, area, target, text in (
        (
            "storage",
            "storage_crash",
            "design_reasoning",
            4,
            _COUNTERFACTUALS["storage_crash"],
        ),
        (
            "http_api",
            "http_traffic",
            "design_reasoning",
            4,
            _COUNTERFACTUALS["http_traffic"],
        ),
        (
            "cli",
            "cli_large",
            "understanding",
            2,
            _COUNTERFACTUALS["cli_large"],
        ),
    ):
        facts = _facts_of(project, kind)
        if not facts:
            continue
        fact = facts[0]
        path = getattr(fact, "path", "")
        line = int(getattr(fact, "line", 1))
        anchor = _code_anchor(store, repo, path, line, line + 2)
        if anchor is None:
            continue
        result.append(
            _candidate(
                project,
                area,
                target,
                template_id,
                "In `%s`, %s" % (path, _embed_fragment(text)),
                anchor,
                _key_for(
                    code_reader,
                    repo,
                    path,
                    line,
                    line + 2,
                    path,
                    getattr(fact, "detail", ""),
                    exclude=(name,),
                ),
                _requirement_ids(
                    requirements, _REQUIREMENT_TYPES[template_id], evidence
                ),
                relevance_rank,
            )
        )

    if repo:
        try:
            from ..analysis.gitrepo import GitRepo

            git = GitRepo(_repo_path(store, repo))
            commits = list(git.commits())
            numstat = git.numstat()
        except Exception:
            commits = []
            numstat = {}
        ranked = [
            path
            for path in (getattr(project, "facts_map", {}).get("ranked_files") or ())
            if isinstance(path, str)
        ]
        best = None
        for index, commit in enumerate(commits):
            sha = getattr(commit, "sha", "")
            changes = numstat.get(sha) or []
            score, core_lines = _commit_impact(changes, ranked)
            if core_lines <= 0:
                # A docs-only, packaging-only or empty commit cannot support a
                # question about what changed in the code.
                continue
            # Deterministic order: impact first, then the original recency.
            if best is None or score > best[0]:
                best = (score, index, commit, changes)
        if best is not None:
            _score, _index, commit, changes = best
            sha = getattr(commit, "sha", "")
            anchor = _commit_anchor(store, repo, sha)
            if anchor is not None:
                core_paths = []
                for change in changes:
                    path = _change_path(change)
                    if _is_core_change(path) and path not in core_paths:
                        core_paths.append(path)
                preferred = []
                for path in core_paths:
                    base = path.replace("\\", "/").rsplit("/", 1)[-1]
                    stem = base
                    for suffix in _SOURCE_SUFFIXES:
                        if stem.lower().endswith(suffix):
                            stem = stem[: -len(suffix)]
                            break
                    if stem and stem not in preferred:
                        preferred.append(stem)
                    for symbol in _file_symbols(project, path):
                        if symbol not in preferred:
                            preferred.append(symbol)
                subject = _one_line(getattr(commit, "subject", "")) or "your last commit"
                result.append(
                    _candidate(
                        project,
                        "ownership",
                        3,
                        "commit_walkthrough",
                        "Walk me through `%s` and what changed in the code." % subject,
                        anchor,
                        _answer_key(
                            *(preferred + [subject]),
                            exclude=(name,) + tuple(_DOC_CONFIG_TOKENS),
                        ),
                        relevance_rank=relevance_rank,
                    )
                )

    if repo:
        spans = surprisal_spans
        if spans is None:
            spans = rank_spans(
                getattr(project, "index", None),
                code_reader,
                limit=_SURPRISAL_SPAN_CAP,
                repo=repo,
            )
        result.extend(
            _surprisal_candidates(project, relevance_rank, store, code_reader, spans)
        )

    overview_anchor = None
    section = getattr(project, "section_text", "")
    if not repo and section:
        overview_anchor = _resume_anchor(store, section)
    result.append(
        _candidate(
            project,
            "ownership",
            1,
            "overview",
            "In a few sentences, what does %s do?" % name,
            overview_anchor,
            _answer_key("project", exclude=(name,)),
            relevance_rank=relevance_rank,
        )
    )
    return result


def _repo_path(store, repo):
    repos = getattr(store, "repos", {}) or {}
    return repos.get(repo, "")


def commitment_probe(project, commitment, store):
    """A later-turn probe that re-tests one earlier design/evolution claim.

    ``commitment`` is the lightweight commitment-log entry the belief keeps
    (``turn``, ``area``, ``project``, ``tokens``, ``quote``, ``kind``).  The
    anchor is the entry's stored evidence when it still resolves, else a resume
    quote anchor; a candidate is never emitted without a resolvable anchor when
    the entry carries one.
    """
    if not isinstance(commitment, dict):
        return None
    name = getattr(project, "name", "")
    quote = _one_line(commitment.get("quote") or "")
    tokens = tuple(str(token) for token in commitment.get("tokens") or ())
    kind = str(commitment.get("kind") or "")
    try:
        turn = int(commitment.get("turn") or 0)
    except (TypeError, ValueError):
        turn = 0
    anchor = None
    raw = commitment.get("anchor")
    if isinstance(raw, dict) and store is not None:
        try:
            store.resolve(raw)
            anchor = dict(raw)
        except Exception:
            anchor = None
    if anchor is None and quote:
        anchor = _resume_anchor(store, quote)
    statement = quote or "a design choice you described earlier"
    target = 3 if kind in ("design", "evolution") else 2
    candidate = _candidate(
        project,
        "design_reasoning",
        target,
        "commitment_probe",
        "Earlier you said `%s` about %s. Does that still hold, and what in the code makes it true?"
        % (statement, name or "the project"),
        anchor,
        _answer_key(quote, *tokens, exclude=(name,) + tuple(_DOC_CONFIG_TOKENS)),
    )
    if candidate is None:
        return None
    # Two commitments may share a project, turn and level, so the id also
    # carries a stable digest of the proposition itself.
    proposition = quote or " ".join(tokens) or "commitment"
    digest = hashlib.sha1(proposition.casefold().encode("utf-8")).hexdigest()[:12]
    return replace(
        candidate, id="commitment_probe:%s:%d:%d:%s" % (name, turn, target, digest)
    )


def build_bank(projects, requirements, store, code_reader=None, surprisal_spans=None):
    """Return the deterministic question bank for the current session.

    ``surprisal_spans`` maps a project name to the ranked spans the start pass
    already scored; a project without an entry falls back to the deterministic
    structural ranking, so the bank is never missing a probe it could anchor.
    """
    projects = list(projects or ())
    requirements = tuple(requirements or ())
    spans_by_project = surprisal_spans if isinstance(surprisal_spans, dict) else {}
    bank = []
    for rank, project in enumerate(projects):
        try:
            bank.extend(
                _project_candidates(
                    project,
                    rank,
                    requirements,
                    store,
                    code_reader,
                    spans_by_project.get(getattr(project, "name", "")),
                )
            )
        except Exception:
            continue

    if projects:
        first = projects[0]
        generic_evidence = project_evidence(first, code_reader)
        generic = [
            (
                "job_fit",
                2,
                "requirements_link",
                "Which requirement of this job description does your work show most clearly?",
                _answer_key("requirement", "work"),
            ),
            (
                "design_reasoning",
                3,
                "design_change",
                "Which design decision in %s would you make differently today?"
                % getattr(first, "name", "your project"),
                _answer_key("design", "decision"),
            ),
            (
                "ownership",
                2,
                "ownership_change",
                "Which part of %s did you write yourself, and which part did you not?"
                % getattr(first, "name", "your project"),
                _answer_key("write", "yourself"),
            ),
        ]
        for area, target, template_id, question, key in generic:
            bank.append(
                _candidate(
                    first,
                    area,
                    target,
                    template_id,
                    question,
                    _resume_anchor(store, getattr(first, "section_text", "")),
                    key,
                    _requirement_ids(
                        requirements,
                        _REQUIREMENT_TYPES.get(template_id, ()),
                        generic_evidence,
                    ),
                    0,
                )
            )

    deduped = []
    seen = set()
    for candidate in bank:
        if candidate is None:
            continue
        question = _one_line(candidate.question)
        if not question:
            continue
        key = (question, candidate.project)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(
            candidate
            if candidate.question == question
            else QuestionCandidate(
                id=candidate.id,
                project=candidate.project,
                area=candidate.area,
                target_level=candidate.target_level,
                template_id=candidate.template_id,
                question=question,
                reason=candidate.reason,
                anchor=candidate.anchor,
                answer_key=candidate.answer_key,
                requirement_ids=candidate.requirement_ids,
                relevance_rank=candidate.relevance_rank,
                follow_up=candidate.follow_up,
                quirk=candidate.quirk,
            )
        )
    return deduped


def classify_question(text, projects):
    """Return ``(area, project, target_level, template_guess)``, never raising."""
    projects = list(projects or ())
    text = _one_line(text).lower()
    names = [getattr(project, "name", "") for project in projects]
    project = names[0] if names else ""
    for candidate_project in projects:
        name = getattr(candidate_project, "name", "")
        repo = getattr(candidate_project, "repo", "") or ""
        if (name and name.lower() in text) or (repo and repo.lower() in text):
            project = name or project
            break
    area = "understanding"
    template = "understanding_symbol"
    if any(
        word in text
        for word in ("you change", "you write", "you build", "your change", "your commit", "history")
    ):
        area = "ownership"
        template = "ownership_change"
    if any(word in text for word in ("why", "trade-off", "tradeoff", "design", "scale", "load", "instead of")):
        area = "design_reasoning"
        template = "design_change"
    elif any(
        word in text
        for word in ("what happens", "how does", "walk through", "explain", "empty", "invalid")
    ):
        area = "understanding"
        template = "understanding_symbol"
    if any(word in text for word in ("job", "requirement", "team", "tests cover")):
        area = "job_fit"
        template = "requirements_link"
    if "earlier you said" in text:
        area = "design_reasoning"
        template = "commitment_probe"
    elif "does something unusual" in text or "something unusual" in text:
        area = "understanding"
        template = "surprisal_probe"
    elif "would change" in text and "became" in text:
        area = "understanding"
        template = "mutation_probe"
    elif "exact behaviour of line" in text:
        area = "understanding"
        template = "mutation_probe"
    elif "last changed" in text and "commit" in text:
        area = "ownership"
        template = "commit_probe"
    if area not in AREAS:
        area = "understanding"
    target = {"ownership": 2, "understanding": 2, "design_reasoning": 3, "job_fit": 2}[area]
    return area, project, target, template
