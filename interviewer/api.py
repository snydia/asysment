"""The seven interview methods (DESIGN section 5).

``Session`` is deterministic in M2: the brief, the notes and the report are
built from forensic facts and template text, and every reply is verified
before it is returned.  No method raises on an out-of-order call.
"""

import re
from dataclasses import replace

from . import config
from .analysis.ast_index import index_repo
from .analysis.detectors import detect
from .analysis.forensics import analyze_history
from .analysis.gitrepo import GitRepo
from .analysis.identity import IdentityMatch, match_identity
from .brief.brief import PLAN, build_brief
from .brief.claims import extract_claims
from .brief.relevance import score as relevance_score
from .evidence.model import Evidence, Project
from .evidence.store import EvidenceError, EvidenceStore
from .evidence.verify import verify_reply
from .heuristics import ALL as HEURISTICS
from .heuristics import Features, evaluate, to_report
from .ingest.build import load_build
from .ingest.jd import load_jd, requirements
from .ingest.resume import load_resume, split_projects
from .ingest.sanitize import sanitize
from .util.deadline import Deadline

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
            self.question_bank = self._question_bank()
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
        self.store = EvidenceStore()
        self._started = False
        self._reason = "start has not been called"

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
        claims = tuple(extract_claims(resume_project, facts_map))
        relevance = relevance_score(
            resume_project.name,
            resume_project.section_text,
            self.requirements,
            list(facts),
            bool(repo),
            resume_project.resume_order,
            history,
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
            relevance_score=relevance,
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
        relevance = relevance_score(
            name,
            "",
            self.requirements,
            list(facts),
            True,
            10000 + order,
            history,
        )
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
            relevance_score=relevance,
        )

    def _facts_map(self, repo, git, index, build, history):
        file_lines = {}
        for path in index.files:
            count = git.line_count(path)
            if count:
                file_lines[path] = count
        languages = dict(index.languages)
        imports = [item.module for item in index.imports]
        artifacts = detect(index)
        build_files = [item.path for item in artifacts if item.kind == "build_files"]
        language_file = {}
        for path in index.files:
            lowered = path.lower()
            for suffix, name in (
                (".py", "python"),
                (".js", "javascript"),
                (".jsx", "javascript"),
                (".ts", "typescript"),
                (".tsx", "typescript"),
                (".java", "java"),
                (".c", "c"),
                (".h", "c"),
                (".cc", "cpp"),
                (".cpp", "cpp"),
                (".hpp", "cpp"),
            ):
                if lowered.endswith(suffix):
                    language_file.setdefault(name, path)
                    break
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

    # -- suggestions ---------------------------------------------------
    def _question_bank(self):
        bank = []
        for project in self.projects:
            if project.repo is None or project.index is None:
                bank.append(
                    {
                        "question": "In a few sentences, what does %s do?" % project.name,
                        "reason": "Opening question: level 1 of the skill scale is what the project does.",
                        "area": "ownership",
                        "project": project.name,
                        "evidence": [],
                    }
                )
                continue
            files = [
                path
                for path in project.index.files
                if project.facts_map.get("file_lines", {}).get(path)
            ]
            source_files = [path for path in files if path.lower().endswith(_SOURCE_SUFFIXES)]
            chosen = source_files[0] if source_files else (files[0] if files else None)
            if chosen:
                count = project.facts_map["file_lines"][chosen]
                bank.append(
                    self._bank_item(
                        project,
                        "ownership",
                        "Walk me through what you changed in `%s` and why." % chosen,
                        "Ownership: history knowledge the README does not give.",
                        chosen,
                        1,
                        min(count, 3),
                    )
                )
            symbol = None
            for item in project.index.symbols:
                if item.kind in ("function", "method", "class") and path_ok(
                    project, item.path, item.start_line, item.end_line
                ):
                    symbol = item
                    break
            if symbol is not None:
                bank.append(
                    self._bank_item(
                        project,
                        "understanding",
                        "What happens in `%s` when the input is empty or invalid?" % symbol.name,
                        "Understanding: level 2 of the skill scale is how the code works.",
                        symbol.path,
                        symbol.start_line,
                        min(symbol.end_line, symbol.start_line + 20),
                    )
                )
            if chosen:
                bank.append(
                    self._bank_item(
                        project,
                        "design_reasoning",
                        "Why is `%s` built this way, and what would you change if load grew a lot?"
                        % chosen,
                        "Design reasoning: level 3 of the skill scale is trade-offs.",
                        chosen,
                        1,
                        min(project.facts_map["file_lines"][chosen], 20),
                    )
                )
            if project.index.tests:
                test = project.index.tests[0]
                if path_ok(project, test.path, test.line, test.line + 2):
                    bank.append(
                        self._bank_item(
                            project,
                            "job_fit",
                            "Your tests in `%s` cover some behaviour. Which cases do they not cover?"
                            % test.path,
                            "Job fit: connect the tests to the testing requirement.",
                            test.path,
                            test.line,
                            test.line + 2,
                        )
                    )
        for project in self.projects:
            bank.append(
                {
                    "question": "In a few sentences, what does %s do?" % project.name,
                    "reason": "Project overview: level 1 of the skill scale is what the project does.",
                    "area": "ownership",
                    "project": project.name,
                    "evidence": [],
                }
            )
        bank.append(
            {
                "question": "Which requirement of this job description does your work show most clearly?",
                "reason": "Job fit: the last fallback question links the interview to the job description.",
                "area": "job_fit",
                "project": self.projects[0].name if self.projects else "",
                "evidence": [],
            }
        )
        # A repo-less project gets an opening question and an overview question
        # that are identical; normalize the text and keep one candidate each.
        deduped = []
        seen = set()
        for item in bank:
            question = _one_line(item.get("question") or "")
            if not question:
                continue
            key = (question, item.get("project", ""))
            if key in seen:
                continue
            seen.add(key)
            item["question"] = question
            deduped.append(item)
        return deduped

    def _bank_item(self, project, area, question, reason, path, start, end):
        evidence = []
        try:
            item = self.store.code_span(project.repo, path, start, end)
            evidence = [item.to_json()]
        except (EvidenceError, Exception):
            evidence = []
        return {
            "question": question,
            "reason": reason,
            "area": area,
            "project": project.name,
            "evidence": evidence,
        }

    def suggest(self):
        if not self._started:
            return {
                "question": None,
                "reason": "start has not been called, so no question is anchored yet.",
                "evidence": [],
            }
        if self.mode == "ai_only":
            minimum = _constant("min_questions") or 4
            if self.asked_count >= minimum:
                return {
                    "question": None,
                    "reason": "AI-only mode stops after the minimum number of anchored questions.",
                    "evidence": [],
                }
        if self.asked_count >= config.MAX_QUESTIONS:
            return {
                "question": None,
                "reason": "The interview reached the ten-question cap.",
                "evidence": [],
            }
        index = self.asked_count
        if index < len(self.question_bank):
            item = self.question_bank[index]
        else:
            item = {
                "question": None,
                "reason": "No anchored question remains, so the interview can end.",
                "evidence": [],
            }
        suggestion = {
            "question": _one_line(item["question"]) if item.get("question") else None,
            "reason": _one_line(item["reason"]),
            "area": item.get("area", "ownership"),
            "project": item.get("project", ""),
            "evidence": item.get("evidence", []),
        }
        self.last_suggestion = suggestion
        verified, _downgrades = verify_reply("suggestion", suggestion, self.store, self.turns)
        self.last_suggestion = verified
        return verified

    # -- interview state ----------------------------------------------
    def asked(self, question):
        text = question.strip() if isinstance(question, str) and question.strip() else ""
        self.asked_count += 1
        meta = None
        if self.last_suggestion is not None:
            previous = self.last_suggestion.get("question")
            if isinstance(previous, str) and _one_line(previous) == _one_line(text):
                meta = self.last_suggestion
        self.pending = {
            "turn": self.asked_count,
            "question": text,
            "area": (meta or {}).get("area", ""),
            "project": (meta or {}).get("project", ""),
        }
        self.turns.append(
            {
                "turn": self.asked_count,
                "question": text,
                "answer": None,
                "area": self.pending["area"],
                "project": self.pending["project"],
            }
        )
        return {}

    def record(self, candidate_answer):
        answer = candidate_answer if isinstance(candidate_answer, str) else ""
        if not self.turns:
            self.asked_count += 1
            question = ""
            if self.last_suggestion is not None and isinstance(
                self.last_suggestion.get("question"), str
            ):
                question = self.last_suggestion["question"]
            self.turns.append(
                {
                    "turn": self.asked_count,
                    "question": question,
                    "answer": None,
                    "area": (self.last_suggestion or {}).get("area", ""),
                    "project": (self.last_suggestion or {}).get("project", ""),
                }
            )
            self.pending = {
                "turn": self.asked_count,
                "question": question,
                "area": self.turns[-1]["area"],
                "project": self.turns[-1]["project"],
            }
        turn = self.turns[-1]
        turn["answer"] = answer
        turn_number = turn["turn"]
        self.store.answers[turn_number] = answer
        self.pending = None
        if not answer.strip():
            return {
                "assessment": "No answer was given.",
                "follow_up": None,
                "evidence": [],
            }
        words = _one_line(answer).split(" ")
        quote = " ".join(words[:12])
        evidence = []
        try:
            evidence = [self.store.answer(turn_number, quote).to_json()]
        except (EvidenceError, Exception):
            evidence = []
        feedback = {
            "assessment": "Answer recorded for turn %d; this milestone does not grade it, so no level is claimed."
            % turn_number,
            "follow_up": None,
            "evidence": evidence,
        }
        verified, _downgrades = verify_reply("feedback", feedback, self.store, self.turns)
        return verified

    def notes(self):
        verified = []
        contradicted = []
        unclear = []
        answered = any(
            isinstance(turn.get("answer"), str) and turn.get("answer", "").strip()
            for turn in self.turns
        )
        for claim in self.claims:
            item = {
                "text": claim.text,
                "evidence": [evidence.to_json() for evidence in claim.evidence],
            }
            if answered:
                unclear.append(item)
            elif claim.status == "verified":
                verified.append(item)
            elif claim.status == "contradicted":
                contradicted.append(item)
            else:
                unclear.append(item)
        if not answered and not self.claims and self.brief:
            unclear.append(
                {
                    "text": "No resume claim has been checked yet.",
                    "evidence": [],
                }
            )
        notes = {
            "verified": verified[:20],
            "contradicted": contradicted[:20],
            "unclear": unclear[:40],
        }
        verified_notes, _downgrades = verify_reply("notes", notes, self.store, self.turns)
        return verified_notes

    def report(self):
        features = self._features()
        skills = {
            "ownership": {"level": None, "evidence": []},
            "understanding": {"level": None, "evidence": []},
            "design_reasoning": {"level": None, "evidence": []},
        }
        job_fit = []
        for requirement in self.requirements:
            evidence = []
            try:
                evidence = [
                    self.store.job_description(requirement.jd_quote).to_json()
                ]
            except (EvidenceError, Exception):
                evidence = []
            job_fit.append(
                {
                    "requirement": requirement.text,
                    "level": None,
                    "evidence": evidence,
                }
            )
        projects = [
            {
                "name": project.name,
                "repo": project.repo,
                "verdict": "Inconclusive",
                "evidence": [],
            }
            for project in self.projects
        ]
        summary = (
            "Inconclusive: this milestone records answers but does not grade them, so no level "
            "is claimed. Ownership, understanding and design reasoning are not covered."
            if self.turns
            else "Inconclusive: no answer was graded, so ownership, understanding and design "
            "reasoning are not covered."
        )
        report = {
            "verdict": "Inconclusive",
            "evidence": [],
            "summary": summary,
            "projects": projects,
            "skills": skills,
            "job_fit": job_fit,
            "heuristics": to_report(evaluate(features)),
        }
        verified, _downgrades = verify_reply("report", report, self.store, self.turns)
        return verified

    def _features(self):
        repo_projects = [project for project in self.projects if project.repo is not None]
        primary = repo_projects[0] if repo_projects else None
        history = primary.history if primary is not None else None
        claims = self.claims
        verified = sum(1 for claim in claims if claim.status == "verified")
        contradicted = sum(1 for claim in claims if claim.status == "contradicted")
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
            answer_consistency_ratio=None,
            injection_like_spans=self.injection_like_spans,
            posterior_author=None,
            best_eig=None,
            level_probability=None,
        )

    # -- ranking -------------------------------------------------------
    def rank(self, job_description, reports):
        rows = []
        for entry in reports or []:
            candidate = entry.get("candidate") if isinstance(entry, dict) else entry
            rows.append(str(candidate) if candidate is not None else "")
        rows.sort()
        ranking = [
            {
                "candidate": candidate,
                "reason": "Deterministic M2 stub: candidates are listed in candidate-id order; scoring arrives in M4.",
            }
            for candidate in rows
        ]
        result = {"ranking": ranking}
        verified, _downgrades = verify_reply("ranking", result, self.store, self.turns)
        return verified


def path_ok(project, path, start, end):
    count = (project.facts_map.get("file_lines") or {}).get(path)
    if not count:
        return False
    return 1 <= int(start) <= int(end) <= int(count)
