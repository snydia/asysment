"""The seven interview methods (DESIGN section 5).

``Session`` is deterministic in M2: the brief, the notes and the report are
built from forensic facts and template text, and every reply is verified
before it is returned.  No method raises on an out-of-order call.
"""

import re
from dataclasses import replace

from . import config
from .analysis import surprisal as analysis_surprisal
from .analysis.ast_index import index_repo
from .analysis.centrality import analyse as analyse_files
from .analysis.centrality import representative_by_language
from .analysis.detectors import detect
from .analysis.forensics import analyze_history
from .analysis.gitrepo import GitRepo
from .analysis.identity import IdentityMatch, match_identity
from .brief.brief import PLAN, build_brief
from .brief.claims import extract_claims
from .brief.relevance import score_documents as relevance_score_documents
from .evidence.model import Evidence, Project
from .evidence.store import EvidenceError, EvidenceStore
from .evidence.verify import verify_reply
from .engine import belief as engine_belief
from .engine import followups as engine_followups
from .engine import grader as engine_grader
from .engine import notes as engine_notes
from .engine import policy as engine_policy
from .engine import questions as engine_questions
from .engine.policy import follow_up_for
from .engine.state import InterviewState, QuestionCandidate, TurnRecord
from .heuristics import ALL as HEURISTICS
from .heuristics import Features, constant_value, report_rows
from .ingest.build import load_build
from .ingest.jd import load_jd, requirements
from .ingest.resume import load_resume, split_projects
from .ingest.sanitize import sanitize
from .util.deadline import Deadline
from .util.text import complete_sentences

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
_RUN_COUNT = re.compile(r"\bRan\s+(\d+)\s+tests?\b", re.IGNORECASE)
_HASH_TEST_COUNT = re.compile(r"^#[ \t]*tests[ \t]+(\d+)[ \t]*$", re.MULTILINE)
_TAP_OK = re.compile(r"^ok[ \t]+(\d+)[ \t]+-", re.MULTILINE)
_PASSED_COUNT = re.compile(r"\b(\d+)\s+passed\b", re.IGNORECASE)


def _norm_name(value):
    return re.sub(r"[-_ ]+", "", (value or "").casefold())


def _one_line(value):
    return re.sub(r"[ \t\r\n]+", " ", value or "").strip(" ")


def _constant(key):
    for heuristic in HEURISTICS:
        if heuristic.key == key:
            try:
                return heuristic.compute(Features())
            except Exception:
                return None
    return None


def _run_test_count(text):
    """Return the test count reported by a build log or a run output.

    Handles the Python ``Ran N tests`` and ``N passed`` summaries, the Node
    ``# tests N`` summary and the TAP ``ok N - ...`` lines.  The Node summary is
    preferred because it is the authoritative total.
    """
    if not text:
        return None
    match = _HASH_TEST_COUNT.search(text)
    if match:
        return int(match.group(1))
    match = _RUN_COUNT.search(text)
    if match:
        return int(match.group(1))
    match = _PASSED_COUNT.search(text)
    if match:
        return int(match.group(1))
    tap = [int(value) for value in _TAP_OK.findall(text)]
    return max(tap) if tap else None


_README_SUFFIXES = (".md", ".markdown", ".txt", ".rst")


def _readme_text(git, index):
    """Return the root README text from ``main``, or ``None``.

    Only a regular, root-level README that the code index already lists is
    read; the content is served by ``git cat-file`` so no checkout is needed.
    """
    for path in index.files:
        lowered = path.lower()
        if "/" in path or not lowered.startswith("readme"):
            continue
        if "." in path and not lowered.endswith(_README_SUFFIXES):
            continue
        data = git.show(path)
        if data:
            return data.decode("utf-8", "replace")
    return None


class Session(object):
    def __init__(self):
        self.mode = "copilot"
        self.brief = {}
        self.store = EvidenceStore()
        self.projects = []
        self.requirements = ()
        self.claims = []
        self.question_bank = []
        self.last_suggestion = None
        self.pending = None
        self.turns = []
        self.asked_count = 0
        self.injection_like_spans = 0
        self.resume_projects = []
        self.belief = None
        self.interview_state = None
        self.surprisal_spans = {}
        self.source_flags = []
        self.last_candidate = None
        self._started = False
        self._llm = None
        self._reason = "start has not been called"

    # -- start ---------------------------------------------------------
    def start(self, resume, repos, job_description, build_results, mode):
        deadline = Deadline(config.START_DEADLINE_SECONDS)
        try:
            self._reset()
            self.mode = mode if mode in ("copilot", "ai_only") else "copilot"
            resume_path = resume.get("text_path") if isinstance(resume, dict) else None
            jd_path = job_description.get("path") if isinstance(job_description, dict) else None
            if not resume_path or not jd_path:
                raise ValueError("start needs resume.text_path and job_description.path")

            resume_doc = load_resume(resume_path)
            jd = load_jd(jd_path)
            builds = {}
            for entry in build_results or []:
                signal = load_build(entry)
                if signal.repo:
                    builds[signal.repo] = signal
            repo_map = {}
            for entry in repos or []:
                if isinstance(entry, dict) and entry.get("name") and entry.get("path"):
                    repo_map[entry["name"]] = entry["path"]

            self.store = EvidenceStore(
                repo_map, builds, resume_text=resume_doc.raw, jd_text=jd.raw
            )
            self.requirements = tuple(requirements(jd))
            self.injection_like_spans = len(sanitize(resume_doc.raw, "resume").flags) + len(
                sanitize(jd.raw, "job_description").flags
            )
            self.resume_projects = list(split_projects(resume_doc))
            self._try_llm()

            linked = {}
            used_repos = set()
            for resume_project in self.resume_projects:
                matched = self._link_repo(resume_project, repos or [], used_repos)
                if matched and matched not in used_repos:
                    linked[resume_project.resume_order] = matched
                    used_repos.add(matched)
            linked_repos = set(used_repos)
            projects = []
            for resume_project in self.resume_projects:
                repo = linked.get(resume_project.resume_order)
                projects.append(
                    self._make_project(
                        resume_doc,
                        resume_project,
                        repo,
                        repo_map,
                        builds,
                        deadline,
                    )
                )
            extras = sorted(name for name in repo_map if name not in linked_repos)
            used_names = set(project.name for project in projects)
            for offset, name in enumerate(extras):
                display = name
                if display in used_names:
                    display = "%s (extra repository)" % name
                    counter = 2
                    while display in used_names:
                        display = "%s (extra repository %d)" % (name, counter)
                        counter += 1
                used_names.add(display)
                projects.append(
                    self._make_extra_project(
                        resume_doc,
                        name,
                        repo_map,
                        builds,
                        len(self.resume_projects) + offset,
                        project_name=display,
                    )
                )

            documents = [
                {
                    "name": project.name,
                    "section_text": project.section_text,
                    "facts": project.facts,
                    "has_repo": project.repo is not None,
                    "resume_order": project.resume_order,
                    "history": project.history,
                    "languages": tuple(project.facts_map.get("languages") or ()),
                }
                for project in projects
            ]
            scores = relevance_score_documents(documents, self.requirements)
            projects = [
                replace(project, relevance_score=score)
                for project, score in zip(projects, scores)
            ]
            projects.sort(key=lambda item: item.relevance_score.key)
            self.projects = projects
            self.claims = [claim for project in projects for claim in project.claims]
            self.brief = build_brief(
                projects,
                self.requirements,
                extra_repos=extras,
                repo_less=[p.name for p in projects if p.repo is None],
                store=self.store,
            )
            self.belief = engine_belief.Belief.from_projects(projects, self.requirements)
            self.source_flags = self._source_flags(resume_doc, builds, projects, repo_map)
            code_reader = lambda repo, path: self._committed_text(repo, path, repo_map)
            try:
                self.surprisal_spans = self._surprisal_pass(
                    projects, code_reader, deadline
                )
            except Exception as exc:
                config.log("surprisal pass failed (%s); continuing without probes" % (exc,))
                self.surprisal_spans = {}
            self.question_bank = engine_questions.build_bank(
                projects,
                self.requirements,
                self.store,
                code_reader=code_reader,
                surprisal_spans=self.surprisal_spans,
            )
            self.interview_state = InterviewState(
                mode=self.mode,
                store=self.store,
                flags=tuple(self.source_flags),
            )
            self.turns = self.interview_state.turns
            self._started = True
            self._reason = ""
            if deadline.expired():
                config.log("start reached its internal deadline; returning the partial brief")
            return self.brief
        except Exception as exc:
            config.log("start failed (%s); returning the minimal brief" % (exc,))
            self._started = True
            self._reason = str(exc)
            self.brief = self._fallback_brief()
            return self.brief

    def _reset(self):
        self.brief = {}
        self.projects = []
        self.requirements = ()
        self.claims = []
        self.question_bank = []
        self.last_suggestion = None
        self.pending = None
        self.turns = []
        self.asked_count = 0
        self.injection_like_spans = 0
        self.resume_projects = []
        self.belief = None
        self.interview_state = None
        self.surprisal_spans = {}
        self.source_flags = []
        self.last_candidate = None
        self.store = EvidenceStore()
        self._started = False
        self._reason = "start has not been called"

    def _commits_of(self, name, repo_map):
        path = (repo_map or {}).get(name)
        if not path:
            return []
        try:
            return GitRepo(path).commits()
        except Exception:
            return []

    def _committed_text(self, repo, path, repo_map):
        repo_path = (repo_map or {}).get(repo)
        if not repo_path or not path:
            return ""
        try:
            data = GitRepo(repo_path).show(path)
        except Exception:
            return ""
        if not data:
            return ""
        return data.decode("utf-8", "replace")

    # -- Milestone 7 R1: bounded code-surprisal pass -------------------
    def _surprisal_model(self):
        """The already loaded model, or ``None`` without touching the GPU."""
        llm = self._llm
        if llm is None or getattr(llm, "backend", "") != "llama":
            return None
        try:
            ensure = getattr(llm, "_ensure_loaded", None)
            if callable(ensure) and not ensure():
                return None
        except Exception:
            return None
        return getattr(llm, "_model", None)

    @staticmethod
    def _span_text(text, start, end):
        lines = (text or "").splitlines()
        first = max(1, int(start))
        last = max(first, int(end))
        return "\n".join(lines[first - 1 : last])

    def _surprisal_pass(self, projects, code_reader, deadline):
        """Rank committed core spans per project; never raise, never warn.

        Template/mock mode uses the deterministic structural score only: the
        model is never loaded and the network is never touched.  Llama mode
        re-scores the structural candidates with the already loaded context,
        inside a bounded budget, and falls back to the structural score on any
        failure.
        """
        spans = {}
        cap = int(constant_value("surprisal_span_cap", 6))
        if cap <= 0:
            return spans
        budget = Deadline(
            min(float(constant_value("surprisal_budget_seconds", 25)), 30.0)
        )
        model = self._surprisal_model()
        for project in projects or ():
            if deadline.expired() or budget.expired():
                break
            repo = getattr(project, "repo", None)
            index = getattr(project, "index", None)
            if not repo or index is None:
                continue
            try:
                ranked = analysis_surprisal.rank_spans(
                    index, code_reader, limit=cap, repo=repo
                )
            except Exception as exc:
                config.log("surprisal ranking failed (%s); continuing without probes" % (exc,))
                continue
            if model is not None and ranked:
                ranked = self._llama_rescore(model, repo, code_reader, ranked, budget, deadline)
            spans[getattr(project, "name", "")] = ranked
        return spans

    def _llama_rescore(self, model, repo, code_reader, ranked, budget, deadline):
        rescored = []
        for span in ranked:
            if budget.expired() or deadline.expired():
                rescored.append(span)
                continue
            # The pass may only use the tighter of its own budget and whatever
            # is left of the start deadline, so it can never outlive the start.
            remaining = budget.remaining()
            if deadline is not None:
                remaining = min(remaining, deadline.remaining())
            span_deadline = Deadline(max(0.0, remaining))
            try:
                text = self._span_text(
                    code_reader(repo, span.path), span.start_line, span.end_line
                )
                values = analysis_surprisal.llama_span_surprisal(
                    model, text, deadline=span_deadline
                )
            except Exception:
                values = []
            if values:
                score = round(sum(values) / float(len(values)), 6)
                rescored.append(replace(span, score=score, mode="llama"))
            else:
                rescored.append(span)
        rescored.sort(
            key=lambda span: (-span.score, span.path, span.start_line, span.name)
        )
        return rescored

    def _source_flags(self, resume_doc, builds, projects, repo_map):
        """Collect injection flags from the resume, then build logs, then code.

        The order is deterministic: resume, build logs in repository order,
        then the code and commit scan.  Every emitted evidence object is
        resolved first, and the whole list is capped at 40 entries.
        """
        cap = constant_value("source_scan_flag_cap", 40)
        flags = []
        seen = set()

        # 1. The candidate's resume is candidate-controlled, so it counts as
        # manipulation evidence.  The JD is employer-controlled and is scanned
        # only for the injection_like_spans heuristic in start().
        try:
            scanned = sanitize(getattr(resume_doc, "raw", "") or "", "resume")
        except Exception:
            scanned = None
        for flag in getattr(scanned, "flags", ()) or ():
            if len(flags) >= cap:
                break
            quote = _one_line(scanned.raw_flag_text(flag))
            if not quote:
                continue
            key = ("resume", flag.pattern, quote)
            if key in seen:
                continue
            try:
                evidence = [self.store.resume(quote).to_json()]
            except Exception:
                continue
            seen.add(key)
            flags.append(
                {
                    "where": "resume",
                    "repo": "",
                    "path": "",
                    "pattern": flag.pattern,
                    "quote": quote,
                    "evidence": evidence,
                }
            )

        # 2. Build logs and run output, in repository-name order.
        for repo in sorted(builds or ()):
            if len(flags) >= cap:
                break
            signal = builds[repo]
            sources = (
                ("build_log", getattr(signal, "log_text", "") or ""),
                ("run_output", getattr(signal, "run_output_text", "") or ""),
            )
            for source, text in sources:
                if len(flags) >= cap or not text:
                    continue
                try:
                    scanned = sanitize(text, source)
                except Exception:
                    continue
                for flag in scanned.flags:
                    if len(flags) >= cap:
                        break
                    quote = _one_line(scanned.raw_flag_text(flag))
                    if not quote:
                        continue
                    key = ("build", repo, flag.pattern, quote)
                    if key in seen:
                        continue
                    try:
                        evidence = [self.store.build(repo, quote).to_json()]
                    except Exception:
                        continue
                    seen.add(key)
                    flags.append(
                        {
                            "where": "build",
                            "repo": repo,
                            "path": "",
                            "pattern": flag.pattern,
                            "quote": quote,
                            "evidence": evidence,
                        }
                    )

        # 3. Existing code and commit scan, sharing the same cap and dedupe set.
        flags.extend(
            self._source_scan(
                projects, repo_map, seen=seen, cap=max(0, cap - len(flags))
            )
        )
        return flags[:cap]

    def _source_scan(self, projects, repo_map, seen=None, cap=None):
        if cap is None:
            cap = constant_value("source_scan_flag_cap", 40)
        """Scan indexed source for instruction-like text (DESIGN section 5.5)."""
        flags = []
        seen = set(seen or ())
        for project in projects:
            repo = getattr(project, "repo", None)
            if not repo or repo not in (repo_map or {}):
                continue
            try:
                git = GitRepo(repo_map[repo])
            except Exception:
                continue
            paths = []
            index = getattr(project, "index", None)
            if index is not None:
                paths = [
                    path
                    for path in sorted(getattr(index, "files", ()) or ())
                    if path.lower().endswith(_SOURCE_SUFFIXES)
                    or path.lower().startswith("readme")
                ][: constant_value("source_scan_file_cap", 200)]
            for path in paths:
                if len(flags) >= cap:
                    break
                try:
                    data = git.show(path)
                except Exception:
                    continue
                if not data:
                    continue
                text = data[: constant_value("source_scan_bytes", 512 * 1024)].decode(
                    "utf-8", "replace"
                )
                try:
                    scanned = sanitize(text, "source")
                except Exception:
                    continue
                line_count = max(1, text.count("\n") + 1)
                for flag in scanned.flags:
                    if len(flags) >= cap:
                        break
                    quote = _one_line(scanned.raw_flag_text(flag))
                    if not quote:
                        continue
                    try:
                        raw_start = scanned.to_raw(flag.start)
                        line = text.count("\n", 0, max(0, min(raw_start, len(text)))) + 1
                        line = max(1, min(line, line_count))
                        evidence = self.store.code_span(repo, path, line, line).to_json()
                    except Exception:
                        continue
                    key = (repo, path, line, quote)
                    if key in seen:
                        continue
                    seen.add(key)
                    flags.append(
                        {
                            "repo": repo,
                            "path": path,
                            "pattern": flag.pattern,
                            "quote": quote,
                            "evidence": [evidence],
                        }
                    )
            for commit in self._commits_of(repo, repo_map):
                if len(flags) >= cap:
                    break
                try:
                    scanned = sanitize(getattr(commit, "subject", ""), "commit_message")
                except Exception:
                    continue
                for flag in scanned.flags:
                    if len(flags) >= cap:
                        break
                    quote = _one_line(scanned.raw_flag_text(flag))
                    if not quote:
                        continue
                    try:
                        evidence = self.store.commit(repo, commit.sha).to_json()
                    except Exception:
                        continue
                    key = (repo, "commit %s" % commit.sha[:7], quote)
                    if key in seen:
                        continue
                    seen.add(key)
                    flags.append(
                        {
                            "repo": repo,
                            "path": "commit %s" % commit.sha[:7],
                            "pattern": flag.pattern,
                            "quote": quote,
                            "evidence": [evidence],
                        }
                    )
            # Commit bodies are candidate-controlled too: scan the full message,
            # not only its subject line.
            try:
                messages = git.messages()
            except Exception:
                messages = {}
            for sha, message in messages.items():
                if len(flags) >= cap:
                    break
                if not message:
                    continue
                try:
                    scanned = sanitize(message, "commit_message")
                except Exception:
                    continue
                for flag in scanned.flags:
                    if len(flags) >= cap:
                        break
                    quote = _one_line(scanned.raw_flag_text(flag))
                    if not quote:
                        continue
                    key = (repo, "commit %s" % sha[:7], quote)
                    if key in seen:
                        continue
                    try:
                        evidence = self.store.commit(repo, sha).to_json()
                    except Exception:
                        continue
                    seen.add(key)
                    flags.append(
                        {
                            "repo": repo,
                            "path": "commit %s" % sha[:7],
                            "pattern": flag.pattern,
                            "quote": quote,
                            "evidence": [evidence],
                        }
                    )
        return flags

    def _ensure_state(self):
        if self.interview_state is None:
            if self.belief is None:
                self.belief = engine_belief.Belief.from_projects(
                    self.projects, self.requirements
                )
            self.interview_state = InterviewState(
                mode=self.mode,
                store=self.store,
                flags=tuple(self.source_flags),
            )
            self.turns = self.interview_state.turns
        self.interview_state.mode = self.mode
        self.asked_count = self.interview_state.asked_count
        return self.interview_state

    def _dossier(self):
        return {"projects": self.projects, "requirements": self.requirements}

    def _try_llm(self):
        try:
            from .llm import LLM

            self._llm = LLM.load()
            # The background loader from the previous session must not count
            # uses from this one (DESIGN section 4.1 phase 1).
            self._llm.reset()
        except Exception as exc:
            config.log("model runtime unavailable (%s); using template" % (exc,))
            self._llm = None

    def _link_repo(self, resume_project, repos, used=()):
        """Return the repo name for one resume project, never one already used."""
        section = resume_project.section_text or ""
        for entry in repos:
            if not isinstance(entry, dict):
                continue
            name = entry.get("name")
            if not name or name in used:
                continue
            url = entry.get("url")
            if isinstance(url, str) and url and url in section:
                return name
        for entry in repos:
            if not isinstance(entry, dict):
                continue
            name = entry.get("name")
            if not name or name in used:
                continue
            if _norm_name(name) and _norm_name(name) == _norm_name(resume_project.name):
                return name
        return None

    def _make_project(self, resume_doc, resume_project, repo, repo_map, builds, deadline):
        build = builds.get(repo) if repo else None
        history = None
        index = None
        identity = IdentityMatch("unknown")
        facts_map = {}
        if repo and repo in repo_map:
            try:
                git = GitRepo(repo_map[repo])
                commits = git.commits()
                authors = tuple((commit.name, commit.email) for commit in commits)
                identity = match_identity(resume_doc, authors)
                history = analyze_history(git, identity)
                index = index_repo(git)
                facts_map = self._facts_map(repo, git, index, build, history)
            except Exception as exc:
                config.log("analysis of %s failed (%s)" % (repo, exc))
        facts = tuple(detect(index)) if index is not None else ()
        claims = tuple(
            extract_claims(
                resume_project,
                facts_map,
                llm=self._llm,
                deadline=deadline,
            )
        )
        return Project(
            name=resume_project.name,
            repo=repo,
            resume_order=resume_project.resume_order,
            overview="",
            relevance="",
            build=build,
            history=history,
            index=index,
            claims=claims,
            statements=(),
            required=True,
            identity=identity,
            section_text=resume_project.section_text,
            facts=facts,
            extra=False,
            facts_map=facts_map,
        )

    def _make_extra_project(self, resume_doc, name, repo_map, builds, order, project_name=None):
        build = builds.get(name)
        history = None
        index = None
        facts_map = {}
        identity = IdentityMatch("unknown")
        try:
            git = GitRepo(repo_map[name])
            commits = git.commits()
            authors = tuple((commit.name, commit.email) for commit in commits)
            identity = match_identity(resume_doc, authors)
            history = analyze_history(git, identity)
            index = index_repo(git)
            facts_map = self._facts_map(name, git, index, build, history)
        except Exception as exc:
            config.log("analysis of extra repo %s failed (%s)" % (name, exc))
        facts = tuple(detect(index)) if index is not None else ()
        return Project(
            name=project_name or name,
            repo=name,
            resume_order=10000 + order,
            overview="",
            relevance="",
            build=build,
            history=history,
            index=index,
            claims=(),
            statements=(),
            required=False,
            identity=identity,
            section_text="",
            facts=facts,
            extra=True,
            facts_map=facts_map,
        )

    def _facts_map(self, repo, git, index, build, history):
        text_cache = {}

        def code_reader(_repo, path):
            """Committed text of one file, or ``""``; reused by later tasks."""
            if path not in text_cache:
                try:
                    data = git.show(path)
                except Exception:
                    data = None
                text_cache[path] = (
                    data.decode("utf-8", "replace") if isinstance(data, bytes) else ""
                )
            return text_cache[path]

        file_lines = {}
        for path in index.files:
            count = git.line_count(path)
            if count:
                file_lines[path] = count
        languages = dict(index.languages)
        imports = [item.module for item in index.imports]
        artifacts = detect(index)
        build_files = [item.path for item in artifacts if item.kind == "build_files"]
        churn = {}
        try:
            for changes in (git.numstat() or {}).values():
                for entry in changes or ():
                    if entry and entry[0]:
                        churn[entry[0]] = churn.get(entry[0], 0) + 1
        except Exception:
            churn = {}
        # Core files first: importers, tests, branch density and churn, with
        # demos/tests/docs pushed to the end.  The same rank drives the
        # representative file and the question bank, so the two never disagree.
        ranked_files, file_stats = analyse_files(
            index.files,
            file_lines=file_lines,
            imports=index.imports,
            test_files=[test.path for test in index.tests],
            churn=churn,
            read=lambda path: code_reader(repo, path),
        )
        language_file = representative_by_language(
            ranked_files,
            (
                ("python", (".py",)),
                ("javascript", (".js", ".jsx")),
                ("typescript", (".ts", ".tsx")),
                ("java", (".java",)),
                ("c", (".c", ".h")),
                ("cpp", (".cc", ".cpp", ".hpp")),
            ),
        )
        facts = {
            "repo": repo,
            "file_lines": file_lines,
            "files": list(index.files),
            "readme_text": _readme_text(git, index),
            "test_files": [test.path for test in index.tests],
            "first_test_line": index.tests[0].line if index.tests else 1,
            "test_count": len(index.tests),
            "run_test_count": _run_test_count(
                "\n".join(
                    [
                        build.run_output_text if build else "",
                        build.log_text if build else "",
                    ]
                )
            ),
            "languages": languages,
            "imports": imports,
            "build_files": build_files,
            "language_file": language_file,
            "ranked_files": list(ranked_files),
            "file_stats": file_stats,
            "index": index,
            "code_reader": code_reader,
            "build_status": build.status if build else "unknown",
            "build_evidence": Evidence(kind="build", repo=repo) if build else None,
        }
        return facts

    def _fallback_brief(self):
        projects = []
        for resume_project in self.resume_projects:
            projects.append(
                {
                    "name": resume_project.name,
                    "repo": None,
                    "overview": "Resume project %s; evidence collection did not complete."
                    % resume_project.name,
                    "relevance": "Not assessed because the forensic pipeline did not complete.",
                    "build_status": "unknown",
                    "claims": [],
                    "statements": [],
                }
            )
        return {
            "summary": "Evidence collection did not complete, so no forensic fact is claimed. "
            "Only the resume project names are shown.",
            "projects": projects,
            "plan": [{"area": area, "focus": focus} for area, focus in PLAN],
        }

    def suggest(self):
        if not self._started:
            return {
                "question": None,
                "reason": "start has not been called, so no question is anchored yet.",
                "evidence": [],
            }
        state = self._ensure_state()
        candidate = engine_policy.choose(
            state,
            self.belief,
            self.question_bank,
            repo_projects=[project for project in self.projects if project.repo is not None],
        )
        self.asked_count = state.asked_count
        if candidate is None:
            self.last_suggestion = None
            self.last_candidate = None
            if state.asked_count >= config.MAX_QUESTIONS:
                reason = "The interview reached the ten-question cap."
            elif getattr(state, "voi_stop", False):
                reason = (
                    "AI-only mode stopped on value of information: every possible "
                    "answer to the remaining questions would leave the authorship "
                    "verdict unchanged."
                )
            elif self.mode == "ai_only" and state.early_stop:
                reason = (
                    "AI-only mode stopped: the authorship and level beliefs are decided, "
                    "or no informative question remains."
                )
            else:
                reason = "No anchored question remains, so the interview can end."
            return {"question": None, "reason": reason, "evidence": []}
        evidence = []
        if candidate.anchor:
            try:
                self.store.resolve(candidate.anchor)
                evidence = [candidate.anchor]
            except Exception:
                evidence = []
        suggestion = {
            "question": _one_line(candidate.question),
            "reason": _one_line(candidate.reason),
            "area": candidate.area,
            "project": candidate.project,
            "evidence": evidence,
        }
        self.last_suggestion = suggestion
        self.last_candidate = candidate
        verified, _downgrades = verify_reply(
            "suggestion", suggestion, self.store, self.turns
        )
        self.last_suggestion = verified
        return verified

    # -- interview state ----------------------------------------------
    def asked(self, question):
        text = question.strip() if isinstance(question, str) and question.strip() else ""
        state = self._ensure_state()
        state.asked_count += 1
        previous = self.last_suggestion or {}
        matched = (
            isinstance(previous.get("question"), str)
            and _one_line(previous.get("question")) == _one_line(text)
        )
        candidate = self.last_candidate if matched else self._classify_question(text)
        if candidate is not None:
            area = candidate.area
            project = candidate.project
            target = candidate.target_level
            anchor = candidate.anchor
            answer_key = candidate.answer_key
            requirement_ids = candidate.requirement_ids
            follow_up = candidate.follow_up
        else:
            area, project, target, _template = engine_questions.classify_question(
                text, self.projects
            )
            anchor = None
            answer_key = ()
            requirement_ids = ()
            follow_up = None
        turn = TurnRecord(
            turn=state.asked_count,
            question=text,
            source="suggested" if matched else "interviewer",
            area=area,
            project=project,
            target_level=target,
            anchor=anchor,
            answer_key=tuple(answer_key or ()),
            requirement_ids=tuple(requirement_ids or ()),
            follow_up=follow_up,
            quirk=bool(getattr(candidate, "quirk", False)) if candidate is not None else False,
        )
        state.turns.append(turn)
        state.pending = turn
        state.asked_texts.append(text)
        if candidate is not None and candidate.id not in state.asked_ids:
            state.asked_ids.append(candidate.id)
        self.pending = turn
        self.turns = state.turns
        self.asked_count = state.asked_count
        return {}

    def _classify_question(self, text):
        area, project, _target, _template = engine_questions.classify_question(
            text, self.projects
        )
        # Only an exact project-and-area match may lend its repo anchor and
        # answer key to the interviewer's own question.  Returning None makes
        # asked() use the bare classification with no anchor.
        for candidate in self.question_bank:
            if candidate.project == project and candidate.area == area:
                return candidate
        return None

    def record(self, candidate_answer):
        answer = candidate_answer if isinstance(candidate_answer, str) else ""
        state = self._ensure_state()
        if not state.turns:
            state.asked_count += 1
            candidate = self.last_candidate
            question = ""
            if candidate is not None:
                question = candidate.question
            elif isinstance((self.last_suggestion or {}).get("question"), str):
                question = self.last_suggestion["question"]
            turn = TurnRecord(
                turn=state.asked_count,
                question=question,
                source="suggested" if candidate is not None else "interviewer",
                area=candidate.area if candidate is not None else "understanding",
                project=candidate.project if candidate is not None else "",
                target_level=candidate.target_level if candidate is not None else 2,
                anchor=candidate.anchor if candidate is not None else None,
                answer_key=candidate.answer_key if candidate is not None else (),
                requirement_ids=candidate.requirement_ids if candidate is not None else (),
                follow_up=candidate.follow_up if candidate is not None else None,
                quirk=bool(getattr(candidate, "quirk", False)) if candidate is not None else False,
            )
            state.turns.append(turn)
            self.asked_count = state.asked_count
        turn = state.turns[-1]
        updated = replace(turn, answer=answer)
        self.store.answers[turn.turn] = answer
        state.pending = None
        self.pending = None
        repo = None
        for project in self.projects or ():
            if getattr(project, "name", "") == updated.project:
                repo = getattr(project, "repo", None)
                break
        if not answer.strip():
            grade = engine_grader.template_grade(
                updated, "", (), store=self.store, repo=repo
            )
            updated = replace(updated, grade=grade, quote="", flags=(), manipulation=False)
            state.turns[-1] = updated
            self.belief.update(grade)
            # An empty answer is not evidence about the level, so it never
            # closes higher levels.  It still gets a concrete, code-anchored
            # follow-up so the interviewer can point back at the anchor.
            return {
                "assessment": "No answer was given.",
                "follow_up": engine_followups.anchored_follow_up(updated),
                "evidence": [],
                "matched_key_points": [],
            }

        deadline = Deadline(config.CALL_DEADLINE_SECONDS)
        grade = engine_grader.grade(
            updated,
            self._dossier(),
            self._llm,
            deadline,
            store=self.store,
            repo=repo,
        )
        flags = tuple(grade.get("flags") or ())
        quotes = grade.get("quotes") or []
        quote = quotes[0] if quotes else " ".join(_one_line(answer).split(" ")[:12])
        updated = replace(
            updated,
            grade=grade,
            quote=quote,
            flags=flags,
            manipulation=bool(flags),
        )
        state.turns[-1] = updated
        self.belief.update(grade)
        # Only a contradiction or an explicit disclosure closes higher levels;
        # an unsupported fail (a nervous or brief answer) must not penalise.
        if grade.get("outcome") == "fail" and (
            grade.get("consistency") == "contradicts_code"
            or grade.get("self_disclosure") == "not_author"
        ):
            state.close_level(updated.project, updated.area, updated.target_level)

        evidence = []
        try:
            evidence = [self.store.answer(updated.turn, quote).to_json()]
        except (EvidenceError, Exception):
            evidence = []

        outcome = grade.get("outcome")
        rationale = _one_line(grade.get("rationale") or "") or "No rationale was produced."
        if outcome == "pass":
            assessment = "The answer matched %d code key points at level %d. %s" % (
                int(grade.get("matched_keys") or 0),
                int(grade.get("level_shown") or 0),
                rationale,
            )
        elif outcome == "partial":
            assessment = "The answer is partly supported. %s" % rationale
        else:
            assessment = "The answer did not settle the anchored claim. %s" % rationale
        follow_up = None
        if outcome != "pass":
            follow_up = engine_followups.anchored_follow_up(updated) or follow_up_for(
                updated
            )
        feedback = {
            "assessment": complete_sentences(_one_line(assessment)),
            "follow_up": complete_sentences(_one_line(follow_up or "")) or None,
            "evidence": evidence,
            "matched_key_points": list(grade.get("matched_key_points") or ()),
        }
        verified, _downgrades = verify_reply(
            "feedback", feedback, self.store, self.turns
        )
        return verified

    def notes(self):
        state = self._ensure_state()
        notes = engine_notes.build_notes(
            state, self.belief, self.projects, self.claims, self.store
        )
        verified_notes, _downgrades = verify_reply(
            "notes", notes, self.store, self.turns
        )
        return verified_notes

    def report(self):
        from .report.report import build_report

        try:
            self._ensure_state()
            # build_report verifies its own reply when a store is present.
            return build_report(self)
        except Exception as exc:
            config.log("report failed (%s); returning the minimal report" % (exc,))
            return self._fallback_report()

    def _fallback_report(self):
        """A minimal, schema-valid Inconclusive report for an unexpected failure."""
        projects = []
        for project in self.projects or ():
            projects.append(
                {
                    "name": getattr(project, "name", "") or "a project",
                    "repo": getattr(project, "repo", None),
                    "verdict": "Inconclusive",
                    "evidence": [],
                }
            )
        skills = {
            area: {"level": None, "evidence": []}
            for area in ("ownership", "understanding", "design_reasoning")
        }
        job_fit = []
        for requirement in self.requirements or ():
            quote = getattr(requirement, "jd_quote", "")
            evidence = []
            if isinstance(quote, str) and quote.strip() and self.store is not None:
                try:
                    evidence = [self.store.job_description(quote).to_json()]
                except Exception:
                    evidence = []
            job_fit.append(
                {
                    "requirement": getattr(requirement, "text", "")
                    or getattr(requirement, "id", "")
                    or "a requirement",
                    "level": None,
                    "evidence": evidence,
                }
            )
        try:
            heuristics = report_rows(self._features())
        except Exception:
            heuristics = []
        return {
            "verdict": "Inconclusive",
            "evidence": [],
            "summary": "Inconclusive: the report could not be built, so no authorship is claimed.",
            "projects": projects,
            "skills": skills,
            "job_fit": job_fit,
            "heuristics": heuristics,
        }

    def _manipulation_items(self):
        """Every instruction-like span with resolved evidence (report diagnostic)."""
        items = []
        cap = constant_value("source_scan_flag_cap", 40)
        for turn in self.turns:
            if len(items) >= cap:
                break
            answer = getattr(turn, "answer", "") or ""
            if not isinstance(answer, str) or not answer.strip():
                continue
            try:
                scanned = sanitize(answer, "answer")
            except Exception:
                continue
            for flag in scanned.flags:
                if len(items) >= cap:
                    break
                quote = _one_line(scanned.raw_flag_text(flag))
                if not quote:
                    continue
                evidence = []
                try:
                    evidence = [self.store.answer(turn.turn, quote).to_json()]
                except (EvidenceError, Exception):
                    evidence = []
                items.append(
                    {
                        "text": (
                            "Manipulation signal: the candidate answer at turn %d contains "
                            "instruction-like text '%s' (pattern %s). It is excluded from "
                            "grading." % (turn.turn, quote, flag.pattern)
                        ),
                        "evidence": evidence,
                    }
                )
        for flag in self.source_flags:
            if len(items) >= cap:
                break
            evidence = []
            for entry in flag.get("evidence") or ():
                try:
                    self.store.resolve(entry)
                    evidence.append(entry)
                except (EvidenceError, Exception):
                    continue
            items.append(
                {
                    "text": engine_notes.source_flag_text(flag),
                    "evidence": evidence,
                }
            )
        return items[:cap]

    def _features(self):
        repo_projects = [project for project in self.projects if project.repo is not None]
        primary = repo_projects[0] if repo_projects else None
        history = primary.history if primary is not None else None
        claims = self.claims
        verified = sum(1 for claim in claims if claim.status == "verified")
        contradicted = sum(1 for claim in claims if claim.status == "contradicted")
        state = self.interview_state
        answered = [
            turn
            for turn in (state.turns if state is not None else ())
            if isinstance(turn.answer, str) and turn.answer.strip()
        ]
        consistent = sum(
            1
            for turn in answered
            if isinstance(turn.grade, dict) and turn.grade.get("consistency") == "consistent"
        )
        level_probability = None
        if self.belief is not None:
            level_probability = max(
                self.belief.level_probability(area)
                for area in ("ownership", "understanding", "design_reasoning")
            )
        return Features(
            commit_share=history.commit_share if history is not None else None,
            line_share=history.line_share if history is not None else None,
            bulk_ratio=history.bulk_ratio if history is not None else None,
            commit_count=history.commit_count if history is not None else None,
            span_days=history.span_days if history is not None else None,
            test_coevolution=history.test_coevolution if history is not None else None,
            identity_level=primary.identity.level
            if primary is not None and primary.identity is not None
            else None,
            claim_verified_ratio=(float(verified) / len(claims)) if claims else None,
            contradicted_claims=contradicted,
            answer_consistency_ratio=(float(consistent) / len(answered)) if answered else None,
            injection_like_spans=self.injection_like_spans,
            posterior_author=round(self.belief.posterior(primary.name), 6)
            if primary is not None and self.belief is not None
            else None,
            best_eig=state.last_best_eig if state is not None else None,
            level_probability=round(level_probability, 6)
            if level_probability is not None
            else None,
        )

    # -- ranking -------------------------------------------------------
    def rank(self, job_description, reports):
        try:
            from .ranking.rank import rank as rank_reports

            result = rank_reports(job_description, reports)
        except Exception as exc:
            config.log("rank failed (%s); returning candidate ids in order" % (exc,))
            rows = []
            for entry in reports or []:
                candidate = entry.get("candidate") if isinstance(entry, dict) else entry
                rows.append(str(candidate) if candidate is not None else "")
            rows.sort()
            result = {
                "ranking": [
                    {
                        "candidate": candidate,
                        "reason": "Ranking fell back to candidate id order because the reports could not be scored.",
                    }
                    for candidate in rows
                ]
            }
        verified, _downgrades = verify_reply("ranking", result, self.store, self.turns)
        return verified


def path_ok(project, path, start, end):
    count = (project.facts_map.get("file_lines") or {}).get(path)
    if not count:
        return False
    return 1 <= int(start) <= int(end) <= int(count)
