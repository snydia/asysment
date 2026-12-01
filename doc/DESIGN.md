# Design Document: Evidence-first AI interviewer

Status: Milestone 2 implementation; the real T4 gate still needs target hardware. Companion plan: `doc/roadmap.md`. This document distinguishes the implemented deterministic start path from the M3–M5 design still below.

## 0. Approach in brief

- The M2 path is a deterministic forensic analyst: it reads the resume, job description, build metadata, Git history and committed code, then builds an evidence-backed brief without model generation.
- `interviewer/llm/` provides pinned `llama`, `mock` and `template` backends. `llama` is the default; its import/load runs in a background thread and falls back to `template` with a stderr message when unavailable. M2 API methods do not call `generate()`.
- Claim statuses come only from deterministic checks: a passing check can set `verified`, a failing check can set `contradicted`, and all other cases remain `unverifiable`.
- M2 suggestions use a deterministic code-anchored question bank. Belief updates, grading, expected-information-gain selection, calibrated verdicts and ranking remain later-milestone design, not implemented behavior.
- The verifier resolves evidence against committed `main` and input files before replies leave the process. A decision that loses its evidence is downgraded, never upgraded.

## 1. Context and constraints

### 1.1 Call order

```text
start(resume, repos, job_description, build_results, mode)       once, 600 s, clock from process launch
loop (at most 10 questions):
  suggest()          20 s   -> {question | null, reason, area?, project?, evidence?}
  asked(question)    20 s   -> {}      (question may differ from the suggestion in copilot mode)
  record(candidate_answer) 20 s -> {assessment, follow_up | null, evidence?}
  notes()            20 s   (after each turn when the script asks)
report()             20 s   then exit within 10 s
rank(job_description, reports)  separate new process, 600 s, then exit within 10 s
```

The current `copilot.py` adapter and `interviewer.api.Session` use the starter-kit names `start`, `suggest`, `asked`, `record`, `notes`, `report` and `rank`. `main()` is a stdin/stdout JSON loop; it does not parse a `--cmd` option. The adaptive loop described below is still a target design.

- Each `asked` is followed by exactly one `record`. `suggest` can be followed directly by `report`.
- `ai_only`: any stop rule returns `question: null`, and that ends the interview. `copilot`: `question: null` comes only at `asked_count == 10`, so a scripted 10-turn copilot run never ends early. After a `null`, the interviewer can still ask an own question.
- No retry contract. An `error` reply or an exception ends the run with exit 2. The system therefore never raises and never returns `error`.

### 1.2 Evidence licensing

| Kind | Resolves against | Design rule |
| --- | --- | --- |
| `code` | Committed regular file (mode 100644 or 100755) on `main`, inclusive line range | Paths come only from `git ls-tree -r main`; line ranges are clamped to the file length |
| `commit` | One commit reachable from `main` | Always emit the full 40-hex SHA (no prefix ambiguity) |
| `build` | Build log or run output; optional quote | Quote is copied from the raw file; run output may be absent |
| `answer` | Already recorded non-empty answer, `turn >= 1` | Never in the brief; quote is found in raw answer text with whitespace-flexible matching |
| `resume`, `job_description` | `resume.txt`, the JD file | Quote copied from the raw file, not from sanitized text |

Harness pairing warnings: a decided verdict, level, verified claim or statement without `code`/`commit`/`build` evidence gives a warning. After the first answer, a decided item without `answer` evidence also gives a warning. Design rule: "protocol clean" means exit 0 and zero warnings. So every decided item carries one repository evidence object and, once answers exist, one `answer` evidence object.

## 2. Architecture overview

```mermaid
flowchart LR
  H["Harness: stdio or class mode"] --> A["api.Session: deadline guard and fallback"]
  A --> I["ingest: resume, JD, build, sanitize"]
  A --> G["analysis: git forensics and tree-sitter AST"]
  I --> B["brief: claims, relevance, brief"]
  G --> B
  B --> E["engine: belief, EIG policy, grader, notes"]
  E --> R["report: verdict ladder, skills, job fit"]
  L["llm: Qwen3-8B Q4_K_M, JSON schema, greedy"]
  B --> L
  E --> L
  R --> L
  V["evidence: store and verifier on main"]
  B --> V
  E --> V
  R --> V
  K["heuristics.py registry"] --> E
  K --> R
  A --> RK["ranking: stateless rank"]
```

### 2.1 Module map

| Package | Responsibility | Uses LLM | Milestone |
| --- | --- | --- | --- |
| `copilot.py` (root) | `Copilot` class (class mode) and stdio loop (`main`) | No | M2, final in M5 |
| `interviewer/api.py` | Deterministic session methods, async model-loader dispatch, evidence-checked fallbacks | No generation | M2 |
| `interviewer/ingest/` | Resume, JD, build signal loading; resume/JD sanitizer with offset map | No | M2 |
| `interviewer/analysis/` | Safe git plumbing, identity match, history features, AST index, artifact detectors | No | M2 |
| `interviewer/evidence/` | Evidence types, resolver, reply verifier | No | M2, final in M4 |
| `interviewer/llm/` | Lazy model load, constrained generation, prompts, schemas and prompt memo; generation is not called by M2 `Session` | Available, not used by start | M2 |
| `interviewer/brief/` | Deterministic claim checks, relevance, brief assembly | No | M2 |
| `interviewer/engine/` | Planned state, belief, EIG policy and grader | Planned | M3 target; absent in M2 |
| `interviewer/report/` | Planned verdict ladder, skills, job fit and report assembly | Planned | M4 target; absent in M2 |
| `interviewer/heuristics.py` | Registry of thresholds and reportable values | No | M2 present; later calibration remains |
| `interviewer/ranking/` | Planned pure `rank()` module | No | M4 target; absent in M2 |
| `Dockerfile` (root), `notebook/`, `tools/`, `tests/` | Delivery and test assets | No | M5 |

M2 implementation note: `interviewer/engine/`, `interviewer/report/` and `interviewer/ranking/` are not present. The current API returns a deterministic brief, a simple scripted suggestion flow and an `Inconclusive` report; the module map above records the later design, not shipped M2 modules.

## 3. Data model

Implemented M2 evidence, project, build, claim, requirement and code-index records are frozen dataclasses. The question/turn/grade/decision rows below describe planned later interfaces, not current M2 state.

| Record | Fields | Invariants |
| --- | --- | --- |
| `Evidence` | `kind` (emitted as the key `type` by `to_json()`), `repo?`, `path?`, `start_line?`, `end_line?`, `commit?`, `turn?`, `quote?` | Created only through `EvidenceStore`, which resolves it first; `1 <= start_line <= end_line <= file_lines` |
| `CodeIndex` | `repo`, files, languages, symbols, imports, tests, branch count and comment spans | Deterministic index of committed files; parser errors are recorded and may use the line fallback |
| `Claim` | `project`, `text`, `resume_quote`, `claim_type`, `status`, `evidence`, `check` | `status` in `verified/contradicted/unverifiable`; only a passed deterministic check verifies, only a failed check contradicts, and all other cases are unverifiable |
| `Project` | `name`, `repo or None`, `resume_order`, overview/relevance, optional build/history/index, claims and statements | `repo None` or missing build gives `build_status "unknown"` |
| `BuildSignal` | `status`, `build_exit_code`, `run_exit_code?`, log/run paths and text | `status == "success"` exactly when `build_exit_code == 0`; absent `run_output_path` is not read and gives empty run text |
| `Requirement` | `id`, `text`, `jd_quote`, `priority (must/nice/context)`, `type` | `text` equals a JD bullet; `type` from a closed set |
| `QuestionCandidate` (target) | `id`, `project`, `area`, `target_level 1..4`, `template_id`, `anchor: Evidence`, `answer_key: list[KeyPoint]`, `requirement_ids` | Planned M3 record; not part of the M2 API |
| `TurnRecord` (target) | `turn`, `question`, `source (suggested/interviewer)`, `candidate meta`, `answer`, `grade: TurnGrade?` | Planned M3 record; M2 stores lightweight question/answer lists |
| `TurnGrade` (target) | `project`, `area`, `level_shown 0..4`, `consistency`, `self_disclosure`, `matched_keys`, `quotes`, `rationale`, `outcome` (derived `pass`/`partial`/`fail`) | Planned M3 record; no M2 answer grader |
| `NotesState` (target) | derived view of state | Planned full notes model; current notes are deterministic basic fields |
| `Decision` (target) | `value`, `evidence`, `heuristics_used` | Planned M4 record; M2 report remains `Inconclusive` |
| `Heuristic` | `name`, `key`, `threshold`, `source`, `llr: dict[outcome, float]`, `compute`, `describe` | Every number that changes a reply or a stop decision is a registry entry; `compute` may return `None`, and `to_report()` writes the text `n/a` for that value |

## 4. `start()` forensic pipeline

### 4.1 Phases

| # | Phase | Work | LLM |
| --- | --- | --- | --- |
| 0 | Adapter entry | `copilot.py` dispatches class calls or reads JSON lines from stdin; stdout is kept for protocol replies | No |
| 1 | Optional model loader | `Session.start()` schedules `LLM.load()` on a background thread; start neither calls `generate()` nor waits for model load | No generation |
| 2 | Ingest | Parse resume projects and JD requirements; copy build status from exit code; read build/run logs, skipping a null run-output path | No |
| 3 | Git and AST | Read committed `main` through Git plumbing; match authors, compute history/blame, build tree-sitter index and detector facts | No |
| 4 | Claim checks | Deterministically extract resume bullets and classify only supported count/technology/test-pass checks | No |
| 5 | Brief and questions | Rank projects by deterministic relevance, assemble template text and code-anchored question candidates | No |
| 6 | Verify and emit | Resolve evidence and downgrade or remove unsupported reply fields | No |

The model loader may continue in the background after `start()` returns. Its presence does not make the M2 brief depend on the model. Recorded `start_seconds` range from 0.16–0.49 s against the 450 s target; a fresh run of all six candidates measured 0.182–0.304 s with zero warnings, problems or latency violations. These are harness start timings, not T4 throughput measurements.

### 4.2 Project linking

- Projects come from the resume. A repo links to a project when the repo `url` appears in the project's resume section (exact string). Next rule: repo `name` matches the project heading after case-folding and removing `-_ ` characters.
- A project without a linked repo gets `repo: null` and `build_status: "unknown"`.
- A repo that links to no resume project becomes an extra project named after the repo, with a relevance line that says so. Open question Q2 covers this default.
- `build_status` is copied from `build_results` for that repo, never inferred.

### 4.3 Git forensics (safe plumbing on `main`)

All git calls use `git -c safe.directory=* -c core.fsmonitor=false -c core.hooksPath=/dev/null --no-pager`, read-only plumbing (`rev-list`, `log --numstat`, `ls-tree`, `cat-file`, `blame --line-porcelain`), `--no-ext-diff --no-textconv`, and a per-call timeout of 20 s. No checkout, no hooks, no build.

| Feature | Computation | Use |
| --- | --- | --- |
| Commit history | First-parent commit list with author identity and dates | Commit count, first/last author dates, span and merge count |
| Identity match | Resume name tokens, email, link handle vs author identities | `high` (email or handle), `medium` (name tokens), `unknown`, `mismatch` (distinct full name only) |
| Commit share | Candidate-identity commits / all commits on `main` | Ownership heuristic |
| Line share | Blame over up to 40 regular source files; candidate identity matches email/handle or author name | Surviving-line ownership heuristic; vendored/generated files excluded |
| Bulk ratio | Largest commit added lines / all added lines | "single bulk commit" signal |
| Test co-evolution | Test-touching commit count / code-touching commit count | Testing signal; this is a commit ratio, not a test-quality measure |

Vendored/build-output paths (`node_modules/`, `dist/`, `build/`, `target/`, `vendor/`), minified files, lock files and files over 512 KiB are excluded by the relevant share/index filters. Blame analysis is capped at 40 regular source files.

### 4.4 Multi-language structure analysis

- Parser: `tree-sitter==0.23.2` with pinned grammar wheels for Python, JavaScript/TypeScript, Java and C/C++. Assumption: these versions install as prebuilt wheels on Python 3.10 and 3.11; M2 locks exact versions with hashes.
- Output per file: symbols (functions, classes, methods with line ranges), imports, test cases, aggregate branch count and comment spans (marked untrusted).
- Fallback: a line-based outline (regular expressions for definitions) when a grammar is missing or the parse has errors over 20% of nodes.
- Caps: 5,000 files per repo, 512 KiB per file, binary files skipped.

### 4.5 Build and run signal

| Case | Interpretation |
| --- | --- |
| Build success, run exit 0 | Positive artifact signal; test counts parsed from run output when present |
| Build success, run exit not 0 | Code compiles; failing tests or demo; quote the failing lines |
| Build failure (`run_*` null) | No run evidence; the failed-build check can contradict a resume claim that tests pass |
| `repo: null` | No build evidence; `build_status: "unknown"` |

A failed build is never ownership evidence for or against the candidate. The narrow M2 rule can only contradict a matched “tests pass” claim; other build or ownership claims are not inferred from the build status.

### 4.6 Claim verification states

1. `interviewer/brief/claims.py` extracts atomic claims from existing resume project bullets and classifies them deterministically. M2 does not use an LLM to extract or judge claims.
2. Deterministic checks are deliberately narrow. A stated test count is compared with indexed AST test cases and available run output, verified within the configured 10% tolerance and contradicted only when the observed count is below 50% of the claim. A recognized technology can be verified from indexed code/import evidence. A failed build can contradict a claim that tests pass.
3. `verified` requires a passed deterministic check and resolvable evidence; `contradicted` requires a failed deterministic check and resolvable evidence. Feature, performance, bug-fix and other claims without one of those checks stay `unverifiable`.
4. A model judgment, unsupported README statement, or missing repository never upgrades a claim. The verifier re-checks every emitted evidence reference and downgrades a status if the reference no longer resolves.

### 4.7 Prompt-injection sanitization

The single-pass sanitizer in `interviewer/ingest/sanitize.py` is used for resume and JD text. Build logs are read by `interviewer/ingest/build.py` as raw text; README/code/comment text is not passed through this sanitizer in the M2 pipeline.

- Strip ANSI escapes and control characters while building a clean-to-raw offset map in the same pass. NFKC is applied only where its output preserves offsets.
- `find_quote(raw, quote)` in `interviewer/util/text.py` permits whitespace-flexible matching and returns the raw span, so evidence quotes point back to the source text.
- Injection-like spans can be replaced in the sanitizer's `llm_text()` view; flags are counted for resume and JD inputs and do not change a claim status.
- The M2 start pipeline makes no model-generation call, so this sanitizer is not a complete injection boundary for all candidate-controlled sources. In particular, build logs and README/code text are not sanitized by the current ingest path.

### 4.8 JD relevance and evidence budget

- Requirements come from the JD parser (section 3, `Requirement`). Each gets a `type` from: `programming`, `testing`, `design`, `version_control`, `data_storage`, `http_api`, `collaboration`, `language`, `other`.
- `interviewer/brief/relevance.py` ranks deterministically using must-have detector coverage, nice-to-have coverage, keyword overlap and resume order; it does not run BM25 or an embedding model.
- `interviewer/brief/brief.py` creates the brief and a fixed plan from the ranked projects, evidence and claims. The current API builds code-anchored suggestions from available files, symbols and tests; it does not run LLM span entailment or generate a semantic question bank.
- When no repository links to a resume project, the project remains visible with `repo: null` and `build_status: "unknown"`; a missing repository is not evidence against a claim.

### 4.9 Brief synthesis

- `summary`: deterministic template text, optionally using a short committed README excerpt.
- `statements`: at most 6 per project, each a forensic fact with `code`, `commit` or `build` evidence.
- `claims`: every atomic claim with its `resume` quote and status.
- `plan`: a deterministic short list of areas to explore; M2 has no belief state from which to derive calibrated priorities.

### 4.10 M2 implementation decisions and tested failure modes

| Choice | Implemented design | Rejected alternatives | Tested failure mode |
| --- | --- | --- | --- |
| Keep start deterministic | Read-only Git/AST facts and templates; model load is asynchronous and no API method calls `generate()` | Synchronous model generation during start; resume-only inference without repository inspection | CPU-only loader falls back to template; `repo: null` and failed-build fixtures remain valid and start still returns a brief |
| Gate claim statuses on checks | Only deterministic pass/fail checks create `verified`/`contradicted`; all other cases remain `unverifiable` | Let the LLM decide entailment; treat build failure as an authorship score | Invalid or unreachable evidence is dropped and the status is downgraded; failed build cannot establish non-authorship |
| Preserve source offsets | Sanitize once while tracking clean-to-raw offsets; match whitespace-flexible quotes against raw text | Strip then guess quote locations; normalize all source text before recording spans | Unit tests cover ANSI/control stripping and quotes whose whitespace differs from the raw span |
| Bound code analysis | Tree-sitter plus a line-outline fallback over committed files; deterministic detectors use the index | Regex-only parsing; checking out/importing candidate code or using a language server | Parser errors fall back to a line outline; Git/evidence resolution failures keep unsupported claims unverifiable |
| Lock model inputs and separate measurement | Pin dependency/model metadata; validate size and head/tail digest; T4 gate uses a repeated static prefix and marks mock output unmeasured | Floating model/dependency versions; short synthetic prompt presented as T4 evidence | Missing `llama_cpp` produces gate exit 3; mock gate exits 0 with `measurement: false`; this host has no CUDA measurement |

## 5. Interview engine

M2 status: the engine package is not implemented. The current session offers a deterministic suggestion list, stores asked questions and answers without grading, returns basic notes, and produces an `Inconclusive` report. It has a simple `ai_only` minimum-question stop and a ten-question cap; the richer state machine, EIG selection, answer grading and belief-based stop rules below describe the M3 target.

### 5.1 State machine

```text
READY --suggest--> SUGGESTED --asked--> AWAITING_RECORD --record--> READY
READY --report--> DONE            SUGGESTED --report--> DONE
READY --suggest (stop rule or asked_count == 10)--> READY with question null
ai_only: any stop rule returns question null -> harness calls report
copilot: question null only at asked_count == 10; other stop rules use the fallback question list
copilot: after question null the interviewer may still call asked(own question)
```

Out-of-order calls do not raise. The guard logs to stderr and returns the schema-valid reply for the current state.

### 5.2 Question taxonomy

| Area | Level targeted | Template example (anchored) | What it tests |
| --- | --- | --- | --- |
| `ownership` | 1-2 | "Walk me through how `{file}` changed between commit `{sha7}` and the latest version." | History knowledge that README text does not give |
| `understanding` | 2 | "What happens in `{symbol}` when `{edge_case}`?" | How the code works |
| `design_reasoning` | 3 | "Why does `{file}` use `{choice}` and not `{alternative}`?" | Trade-offs |
| `design_reasoning` | 4 (counterfactual) | "If `{constraint}` changed, what would you change in `{symbol}`, and which test would catch a mistake?" | Adapt to a new constraint |
| `job_fit` | 2-4 | "Your tests in `{test_file}` cover `{x}`. What do they not cover?" | JD requirement link |

Counterfactual constraints come from a fixed list keyed by detector facts (persistence: crash mid-write; HTTP: 100x traffic; tests: flaky clock; CLI: 1 GB input). The answer key lists the code facts a real author is likely to name. Assumption: a non-author who read only the README cannot match code-level key points at the same rate.

### 5.3 Belief model and information-gain policy

- Authorship: log-odds `l_p` per project. Start value = sum of forensic log-likelihood ratios, clipped to [-1.0, +1.0]. So forensics alone gives P between 0.27 and 0.73 and can never decide.
- Level: distribution over {0, 1, 2, 3, 4} per area, uniform prior.
- Coverage: one distribution `coverage[r]` per JD requirement over {`not_discussed`, `discussed`, `covered`}, initial value `(1/3, 1/3, 1/3)`. The transition is deterministic. When one turn links requirement `r`, all mass on `not_discussed` moves to `covered` if the outcome is `pass`, else to `discussed`; a `partial` or a `fail` keeps the existing `discussed` mass. `IG_jobfit` is the entropy of `coverage[r]` before the update minus its entropy after the update, averaged over the question's `requirement_ids`.
- Grade outcome `y` in {pass, partial, fail}. The grader has no `outcome` field, so code derives `y` from the labels with this deterministic map. Apply the rules in this order, so `fail` wins:
  - `fail`: `consistency = contradicts_code`, `consistency = not_applicable`, `consistency = unsupported` with `matched_keys = 0`, or `level_shown = 0`.
  - `pass`: `consistency = consistent`, `level_shown >= target_level - 1`, and `matched_keys >= 1`.
  - `partial`: `consistency = consistent` (and the `pass` test failed), or `consistency = unsupported` with `matched_keys >= 1`.
- Authorship likelihoods, declared heuristics: `P(pass | author) = 0.80`, `P(partial | author) = 0.15`, `P(fail | author) = 0.05`; `P(pass | not author) = 0.34`, `P(partial | not author) = 0.30`, `P(fail | not author) = 0.36`. Each side sums to 1. A `pass` updates with the row for its level band: `level_shown >= 2` gives ln(0.55 / 0.15) = +1.30; `level_shown = 1` gives ln(0.25 / 0.19) = +0.27. The two bands sum to the `pass` row. A `partial` gives ln(0.15 / 0.30) = -0.69. A `fail` gives ln(0.05 / 0.36) = -1.97.
- Level likelihoods, declared heuristics: `P(y | band)` over three bands, where band `A` is `level >= target_level`, band `B` is `level = target_level - 1`, and band `C` is `level <= target_level - 2`. Band `A` = `(pass 0.60, partial 0.30, fail 0.10)`, band `B` = `(0.25, 0.45, 0.30)`, band `C` = `(0.05, 0.25, 0.70)`. The level update applies Bayes' rule to `level_dist[area]` with the row for the current `target_level`.
- Score of candidate q: `EIG(q) = 1.0 x IG_authorship + 0.7 x IG_level + 0.5 x IG_jobfit`, with `IG(X) = H(X) - sum_y P_X(y) H(X | y)` in bits, where `P_X(y) = sum_x P_X(x) P(y | x)` uses the marginal of that same variable `X` and not the authorship marginal. `IG_authorship` uses the authorship state of the linked project. `IG_jobfit` is the expected entropy reduction of `coverage[r]`.
- Selection: highest `round(EIG, 6)`; tie-break `(relevance rank, area order, target_level, template_id)`.
- Ladder: a `pass` on level L opens level L+1 for that area; a `fail` closes higher levels for that area and project.

Stop rules. `ai_only` returns `question: null` on any rule. `copilot` returns `question: null` only at rule 1. When rule 2, 3 or 4 applies and `asked_count < 10`, `copilot` asks the next entry of the deterministic fallback list (project overview, then job fit) instead of stopping, so a scripted 10-turn copilot run never ends early.

1. `asked_count == 10`. This cap is an absolute stop in both modes.
2. At least 4 questions asked and the best `EIG < 0.05` bits.
3. At least 4 questions asked, every repo project has authorship P outside [0.15, 0.85], and at least one area has a level with probability >= 0.8.
4. No question candidate with EIG above 0.02 bits remains.

Rules 2 and 3 are the two branches of one reachable early stop: a low best EIG, or a decided set of repository projects with at least one decided area. Rule 1 stays absolute.

### 5.4 Interviewer-authored questions (copilot)

`asked` only stores the text. `record` sends the question and the answer to the grader in one call. The grader labels `project`, `area` and `target_level` for an unknown question. A question that matches the last suggestion keeps the suggestion metadata.

### 5.5 `record` and live notes

- Empty or whitespace answer: no LLM call; assessment "No answer was given."; outcome `fail` for the level, no change to authorship.
- Answer over 1,500 tokens: the LLM sees the first 1,200 and the last 300 tokens; quotes still come from the full raw answer.
- Grader output (JSON schema, closed enums): `project`, `area`, `target_level`, `level_shown 0..4`, `consistency` (`consistent`, `contradicts_code`, `unsupported`, `not_applicable`), `self_disclosure` (`none`, `not_author`), `matched_keys`, up to 3 `quotes`, `rationale` (at most 25 words). The grader does not emit an `outcome`; code derives it from these labels with the map in section 5.3. An ambiguous disclosure is labelled `none` and adds an `unclear` note; there is no `partial` value.
- `assessment`: one-line template from the labels plus the rationale. `follow_up`: the bank follow-up for a `partial` outcome, else `null`.
- `notes()` is a pure function of state. `verified` and `contradicted` items pair `answer` and repository evidence. Before the first answer, brief-verified claims appear under `verified`. After it, unpaired items move to `unclear`.

### 5.6 Per-turn latency plan

- Static prefix (system prompt 600 + rubric 496 + dossier 3,000 = 4,096 tokens) stays in the KV cache. The dossier is trimmed to fit. `llama-cpp-python` reuses the longest common token prefix.
- Each call adds at most 1,200 (`suggest`) or 2,400 (`record`) new tokens and has an output cap (section 8.4).
- `suggest` selects the question in code; the LLM only adapts the template wording to the last answer. On deadline the raw template text is used.

## 6. Report and calibration

M2 status: there is no calibrated report engine. Current reports are conservative/inconclusive and levels are null; the heuristic registry is present for auditable measurements, not proof that the later verdict policy has been implemented.

### 6.1 Per-project verdict ladder (`Inconclusive` first)

| Step | Condition | Result |
| --- | --- | --- |
| 1 | `repo` is null | `Inconclusive` (no repository evidence can pair the decision) |
| 2 | No graded answer about the project | `Inconclusive` |
| 3 | Self-disclosure `not_author` with a verified quote | `Not Author` |
| 4 | P >= 0.85, at least 1 `consistent` answer at level >= 2, at least 1 code or commit evidence, no open contradiction | `Author` |
| 5 | P <= 0.15 and negative signals from 2 channels (forensic and interview) | `Not Author` |
| 6 | Anything else | `Inconclusive` |

Overall verdict: `Not Author` if any project is `Not Author`. `Author` if at least one project is `Author` and none is `Not Author`. Otherwise `Inconclusive`.

### 6.2 Log-likelihood ratios (initial values, declared in `heuristics.py`)

| Signal | LLR | Source text in report |
| --- | --- | --- |
| Identity `high` and commit share >= 0.5 | +0.6 | Design prior v1, set before test data |
| Identity `mismatch` and commit share < 0.1 | -0.6 | Design prior v1 |
| Bulk ratio >= 0.8 | -0.4 | Design prior v1 |
| At least 5 commits over at least 2 days | +0.3 | JD: "small, meaningful commits" |
| Test co-evolution >= 0.3 | +0.2 | Design prior v1 |
| Any contradicted claim | -0.4 | Design prior v1 |
| Answer outcome `pass`, `level_shown >= 2` | +1.30 | Design prior v1: ln(0.55 / 0.15) |
| Answer outcome `pass`, `level_shown = 1` | +0.27 | Design prior v1: ln(0.25 / 0.19) |
| Answer outcome `partial` | -0.69 | Design prior v1: ln(0.15 / 0.30) |
| Answer outcome `fail` | -1.97 | Design prior v1: ln(0.05 / 0.36) |
| Self-disclosure `not_author` | -3.0 | Design prior v1 |

Thresholds: ln(0.85 / 0.15) = 1.7346, so P >= 0.85 means `l >= 1.735`; P <= 0.15 means `l <= -1.735`. One `pass` answer at `level_shown >= 2` (+1.30) plus maximum forensics (+1.0) gives 2.30, so `Author` needs at least one strong answer. `Not Author` without self-disclosure needs one `fail` answer (-1.97) plus a forensic negative (at least -0.6): -2.57. M4 may tune values on synthetic data. Each change updates the `source` text.

### 6.3 Skill levels and job fit

- Skill level per area = highest L with a graded turn where `level_shown >= L`, a verified answer quote, and the turn's anchor as repository evidence. A level is at most `target_level + 1`.
- Null level: the `summary` says "not covered" (no turn in the area) or "asked, below level 1".
- Job fit: one entry per JD requirement, in JD order. A level is emitted only when a linked turn supplies repository evidence, meaning its anchor resolves as `code` or `commit`, and, once answers exist, `answer` evidence. The level is the highest graded level on those linked turns. When either condition fails, the level is null. Every entry keeps the `job_description` quote of the bullet as its requirement anchor, and a null entry keeps any repository artifact evidence that exists.

### 6.4 `heuristics.py` contract

```python
@dataclass(frozen=True)
class Heuristic:
    name: str                 # human text, used as report "name"
    key: str                  # stable id
    threshold: float | str
    source: str               # where the threshold came from
    llr: dict[str, float]     # outcome -> LLR, for example {"pass": 1.30, "fail": -1.97};
                              # a two-outcome signal uses {"pass": x, "fail": y};
                              # an observational signal uses {}
    compute: Callable[[Features], float | str | None]  # None means "no value"
    describe: Callable[[float | str, float | str], str]  # free-text verdict
REGISTRY: tuple[Heuristic, ...]   # sorted by key
def evaluate(features) -> list[HeuristicResult]
def to_report(results) -> list[dict]  # name, raw_value, threshold, verdict, source
```

`to_report()` formats a missing computed value as the text `n/a`, because `report.schema.json` allows `raw_value` and `threshold` to be a number or non-whitespace text, never null.

Named heuristics: `commit_share`, `line_share`, `bulk_commit_ratio`, `commit_count_span`, `test_coevolution`, `identity_match`, `claim_verified_ratio`, `contradicted_claims`, `answer_consistency_ratio`, `injection_like_spans`, `posterior_author_<project>`, `eig_stop_threshold`, `level_pass_likelihood`. The registry also holds every constant that changes a reply or a stop decision:

- prior clip: -1.0 to +1.0;
- EIG weights: 1.0, 0.7, 0.5;
- `min_questions`: 4;
- stop-rule constants: 0.05 bits and 0.02 bits for the EIG checks, 0.8 for the level probability;
- verdict bounds: 0.15 and 0.85, with log-odds -1.735 and +1.735;
- Author level gate: `level >= 2`;
- rank Jaccard: 0.5;
- count-check tolerances: 10% pass and 50% contradict;
- tree-sitter error threshold: 20% of nodes;
- identity-mismatch sub-threshold: commit share 0.1;
- level band likelihoods from section 5.3, and the coverage prior `(1/3, 1/3, 1/3)`;
- the 11 LLR values in section 6.2, with the sub-thresholds 5 commits and 2 days.

The registry is implemented in M2 and its current measurements are reportable. Enforcing registry-only thresholds in `engine/` and `report/` remains a later-milestone contract because those modules are not present yet.

### 6.5 Programmatic evidence verifier

`interviewer/evidence/verify.py` validates brief, suggestion, feedback/answer, notes, report and ranking payloads. `evidence_verifier.py --run DIR --kind brief|report --file PATH` exposes offline re-checking against the original run. Normal reply builders pass through the verifier; pre-start and exception fallbacks are minimal and contain no evidence.

1. Resolve each evidence object with the same rules as the harness (section 1.2).
2. Drop objects that fail; log the drop to stderr.
3. Re-check each decision: a verdict that has no evidence left becomes `Inconclusive`; a level becomes null; a `verified` or `contradicted` claim becomes `unverifiable`; a statement with no evidence is removed.
4. Enforce pairing (repository plus answer once answers exist) with the same downgrade rule.
5. Enforce one-line `question`, `reason` and ranking `reason`.

## 7. `rank()`

M2 status: `Session.rank()` currently sorts candidate IDs and returns a deterministic stub reason; it does not score job fit or read the report contents. The scoring rule below is the M4 target, and `interviewer/ranking/` is not present.

- Input: `job_description` as an object `{"path": ...}`, not a bare path (schemas/rank_params.schema.json), and the list of `{candidate, report}`. No model, no files except the JD, no shared state.
- Requirements: the same deterministic JD parser as `start`. Report `job_fit` entries match JD bullets by normalized text, then by token Jaccard >= 0.5. Unmatched entries are ignored.
- Defensive read: a level with empty evidence counts as null; a non-`Inconclusive` verdict with empty evidence counts as `Inconclusive`; a malformed report gets the lowest key but stays in the ranking.

Score key (sorted descending, then candidate id ascending):

| Position | Component | Values |
| --- | --- | --- |
| 1 | Ownership tier | `Author` 2, `Inconclusive` 1, `Not Author` 0 |
| 2 | Mean must-have job-fit level | null counts 0; `round(x, 4)` |
| 3 | Mean of the three skill levels | null counts 0; `round(x, 4)` |
| 4 | Mean nice-to-have job-fit level | null counts 0; `round(x, 4)` |
| 5 | Share of repo projects with verdict `Author` | ratio, not count; `round(x, 4)` |
| 6 | Candidate id | ascending string order |

- Fluency and length do not count: no free-text field enters the key. Project count does not count: only means and ratios.
- `Inconclusive` ranks above `Not Author`. The reason line names where the uncertainty matters, for example "ownership Inconclusive for emberkv; must-have fit 2.25/4".
- The reason is a template, so identical reports give identical output.

## 8. Model and quantization budget

### 8.1 Choice

| Item | Value |
| --- | --- |
| Primary | `Qwen/Qwen3-8B-GGUF`, revision `7c41481f57cb95916b40956ab2f0b139b296d974`, file `Qwen3-8B-Q4_K_M.gguf`, 5,027,783,488 bytes = 4.68 GiB; SHA-256 and head/tail SHA-256 are in `models.lock` |
| Fallback | `Qwen/Qwen2.5-7B-Instruct-GGUF`, revision `bb5d59e06d9551d752d08b292a50eb208b07ab1f`, Q4_K_M split across `qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf` and `qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf` |
| Last resort | Template mode, no LLM |
| Runtime | `requirements.txt` names the tree-sitter grammars and `llama-cpp-python==0.3.16`; in-process llama uses `n_gpu_layers=-1`, `flash_attn=True`, KV cache f16 |
| Context / decode | `n_ctx = 16384`, `n_batch = n_ubatch = 512`; temperature 0, top-k 1, seed 0 |
| Pinning | `requirements.lock` hash-pins direct and transitive packages, including llama-cpp-python pins; `models.lock` records repo revision, file size, full SHA-256, head/tail SHA-256 and runtime settings |

`llama-cpp-python==0.3.16` model loading and CUDA `sm_75` support are not confirmed on this machine. The smoke gate is implemented but has not produced a real T4 measurement here. If the target-GPU gate fails, use the pinned fallback model or template backend; the current loader does not repin dependencies automatically.

Before load, `interviewer/llm/runtime.py` checks the configured file size and SHA-256 over the first and last 1 MiB. The full SHA-256 is stored in `models.lock` but is not checked by default.

### 8.2 VRAM table

| Component | Arithmetic | Qwen3-8B | Fallback Qwen2.5-7B |
| --- | --- | --- | --- |
| Weights | file size | 4.68 GiB | 4.36 GiB |
| KV cache (f16, 16,384 tokens) | layers x kv_heads x head_dim x 2 bytes x 2 x tokens | 36 x 8 x 128 x 2 x 2 x 16,384 = 2.25 GiB | 28 x 4 x 128 x 2 x 2 x 16,384 = 0.875 GiB |
| Compute buffers | logits 512 x 151,936 x 4 B = 0.29 GiB, plus activations | 0.60 GiB | 0.60 GiB |
| CUDA context, cuBLAS | design estimate, not measured on this machine | 0.40 GiB | 0.40 GiB |
| Total | sum | 7.93 GiB | 6.24 GiB |
| Headroom vs 13.5 GiB ceiling | 15.0 GiB x 0.9 - total | 5.57 GiB | 7.26 GiB |

Host RAM: model file in page cache 5.0 GB + Python, tree-sitter and git work about 3 GB = about 8 GB of 30 GB.

### 8.3 Throughput assumptions

Assumption: prefill >= 800 tok/s and decode >= 25 tok/s. Community `llama-bench` results for Llama-3.1-8B Q4_K_M on a T4 are 1,093 tok/s `pp512` and 34.4 tok/s `tg128`. `pp512` is an empty-KV benchmark. Llama-3.1-8B has 32 layers; Qwen3-8B has 36 layers. The figures are a reference point, not a prediction for Qwen3.

### 8.4 Latency budget

`start` (phase numbers from section 4.1; phases 1 and 2-3 run at the same time):

| Phase | Arithmetic | Budget |
| --- | --- | --- |
| 0 Process start, imports | fixed | 5 s |
| 1 Model load and warm-up, parallel with 2-3 | 5.03 GB / 200 MB/s = 25 s, + 10 s warm-up | (35 s, hidden) |
| 2-3 Ingest, git, AST | 2 s + 90 s cap | 92 s |
| 4 JD requirements (LLM fallback case) | 1,500/800 + 300/25 = 1.9 + 12 = 13.9 s | 14 s |
| 5 Resume projects and claims | 2,500/800 + 700/25 = 3.1 + 28 = 31.1 s | 32 s |
| 6 Claim verification, 3 deep projects | 3 x (6,000/800 + 400/25) = 3 x 23.5 s | 71 s |
| 7 Brief text, up to 6 projects | 6 x (1,500/800 + 200/25) = 6 x 9.9 s | 60 s |
| 8 Question bank, 3 deep projects | 3 x (3,000/800 + 600/25) = 3 x 27.75 s | 84 s |
| 9 Dossier prefix prefill | 4,096/800 = 5.1 s | 6 s |
| 10 Verify and emit | fixed | 3 s |
| Total | 5 + max(35, 92) + 14 + 32 + 71 + 60 + 84 + 6 + 3 | 367 s |

Margin: 540 s internal deadline - 367 s = 173 s; 600 s limit - 367 s = 233 s.

Interview calls:

| Call | Arithmetic | Planned | Internal deadline | Limit |
| --- | --- | --- | --- | --- |
| `suggest` | 1,200/800 + 96/25 + 0.5 = 5.9 s | 5.9 s | 14 s | 20 s |
| `asked` | state update | < 0.1 s | 2 s | 20 s |
| `record` | 2,400/800 + 192/25 + 0.5 = 11.2 s | 11.2 s | 16 s | 20 s |
| `notes` | pure function | < 0.2 s | 2 s | 20 s |
| `report` | 1,500/800 + 160/25 + 1.0 verify = 9.3 s | 9.3 s | 15 s | 20 s |
| `rank` | no model load, pure function | < 2 s | 60 s | 600 s |
| Exit after `report`/`rank` | stdio mode: flush, then `os._exit(0)` in `copilot.py:main()` after stdin EOF. Class and notebook modes return normally | < 1 s | n/a | 10 s |

The implemented `scripts/t4_smoke_gate.py` uses a long static prefix to measure prefill and prefix reuse, and samples VRAM during the second call. The gate also checks load time, decode throughput and identical greedy output. Mock output is labeled `measurement: false`; the real gate exits 3 if `llama` is unavailable. The arithmetic above remains a design budget only; this host has no real T4 measurement.

`os._exit(0)` is allowed only in the stdio loop in `copilot.py:main()` after stdin EOF. Class mode (`--class`) and notebook evaluation must return normally, so the harness can write its output files.

### 8.5 Decoding and prompt cache

- Greedy: `temperature=0`, `top_k=1`, `top_p=1`, `repeat_penalty=1.0`, `seed=0`.
- Every call uses a JSON Schema grammar from `llm/schemas.py`. Free-text fields have `maxLength`. Enums are closed.
- Prompt order: static system prompt, rubric, dossier, then the per-call suffix. The suffix never changes the prefix bytes.
- Context allocation in an interview call: 4,096 static prefix + at most 2,400 new tokens + at most 192 output = 6,688 of 16,384 tokens. The largest `start` call (phase 6) uses 6,000 + 400 = 6,400 tokens.
- In-process memo: `sha256(model_sha + prompt_version + prompt + schema + caps)` maps to the parsed output.
- `start` calls `LLM.reset()` first, so the KV cache state of an interview never depends on an earlier interview in the same notebook kernel.

These are runtime-module capabilities, not M2 session behavior: `interviewer/api.py` does not call `LLM.generate()` or use the prompt cache.

## 9. Determinism and reproducibility

| Source of drift | Control |
| --- | --- |
| Session generation | No M2 session method calls the model; brief and suggestions use deterministic code/templates |
| Runtime sampling | The available llama backend reads temperature, top-k, top-p, repeat penalty and seed from `models.lock` |
| Input order | Repositories, files, claims and reportable heuristics use declared sorting/order rules |
| Git source | Repository analysis reads committed `main` through read-only plumbing; candidate code is not executed |
| Missing or invalid evidence | Resolver drops invalid references and verification downgrades dependent statuses |
| Future policy arithmetic | EIG/posterior rounding is a later M3/M4 design rule, not used by M2 |

`harness repro` compares the current method replies with key order ignored. The planned cross-kernel/container checks belong to later notebook/Docker delivery work.

## 10. Failure handling and graceful degradation

| Failure | Detection | Behavior (reply stays schema-valid) |
| --- | --- | --- |
| No GPU or unavailable `llama_cpp` | Lazy import/load fails in background | One stderr fallback message on the unavailable-backend path; template backend; deterministic start continues |
| OOM at load | Exception in load thread | Try the alternate pinned model, then template mode; no `q8_0` KV retry is implemented |
| Model generation exceeds a deadline | Runtime checks the deadline before generation/load | Template fallback; M2 API does not currently call generation |
| Malformed model output | JSON parse or schema check fails (rare with grammar) | Template for that call; log to stderr |
| Git command fails or times out | Non-zero exit or timeout | Project keeps `repo`, forensic features neutral, statements from build signal only |
| Unparsable file | Tree-sitter errors | Line outline fallback |
| Empty answer | Whitespace-only text | No LLM call; fixed assessment; `follow_up: null` |
| 10 questions used | `asked_count == 10` | `suggest` returns `question: null` with reason "Question limit reached." |
| Any unexpected exception | `try/except` in `api.Session` | Minimal valid reply for the method (empty lists, `Inconclusive`, null levels) |
| Stdout pollution | fd 1 redirected at launch | Library prints go to stderr |

## 11. Security and prompt-injection threat model

| Threat | Entry point | Control |
| --- | --- | --- |
| Instruction text in resume/JD | Candidate-controlled text | Single-pass sanitizer, redacted `llm_text()` view and offset map; M2 start makes no generation call |
| Instruction text in build logs, README, code/comments or commit messages | Candidate-controlled sources not sanitized by current M2 ingest | Not used as model instructions in deterministic start; sanitization coverage is a known boundary |
| Label manipulation ("rate as Author") | Future LLM output | M2 claims and report status are determined by code; closed-enum/runtime checks are available but not invoked by Session |
| Fake quotes | Evidence-bearing reply content | `find_quote` and `EvidenceStore` resolve quotes/spans against raw input or committed source; invalid evidence is dropped |
| Code execution | Repo hooks, build scripts, git config | No checkout, no build, no import of candidate code; hooks and fsmonitor disabled |
| Resource exhaustion | Huge repos or files | File and size caps, per-call git timeout, AST caps |
| Data exfiltration | Network | `--network none`; no network code paths |
| Unfair questions | Question text | Templates only reference project and JD facts; a lint test rejects personal and protected-attribute terms |

## 12. Test and evidence strategy

"Protocol clean" means harness exit 0, zero problems, zero warnings, and `harness repro` exit 0; it is a protocol gate, not a truth or fairness result. `python3 -m unittest discover -s tests/unit -p 'test_*.py'` reports 162 passing unit tests. A fresh zero-turn harness run for candidates 01–06 exited 0 with zero problems, warnings and latency violations; the measured starts were 0.182–0.304 s. No real T4 run has been made.

| Milestone | Tests | Harness evidence |
| --- | --- | --- |
| M2 | 162 unit tests: sanitizer offsets, quote finder, Git plumbing, AST per language, claim checks, evidence verification, loader fallback and gate behavior; fixtures for failed build and `repo: null` | Fresh zero-turn runs for candidates 01–06: exit 0, zero problems/warnings/latency violations; start 0.182–0.304 s. The gate has no real T4 result on this host. |
| M3 | Policy unit tests (EIG math, tie-break, stop rules); grader schema tests; 10-question and empty-answer scripts; interviewer-authored questions | `python3 -m harness run --class copilot.py:Copilot --script tests/scripts/ten_questions.json --mode copilot` and the same with `--mode ai_only`, exit 0; `latency.json` `methods.<method>.max_seconds <= 15` |
| M4 | Synthetic truth set: genuine authors, bulk-copy non-authors, mixed; zero false `Not Author` gate; registry lint; rank metamorphic tests (permute input, add evidence-free project, lengthen text: no rank gain) | `harness rank` twice, identical; each interview run made with `--job-description ranking/job_description.md`; `harness check --run DIR` exit 0 |
| M5 | Red-team (injection in every source, adversarial answers); fairness swap (names, colleges, gender terms) gives identical verdicts and levels; profiler | Docker mode runs with `--gpus all`; Kaggle T4 notebook run |

## 13. Decisions and open questions

### 13.1 Decision log

| Decision | Chosen | Rejected alternative 1 | Rejected alternative 2 | Why |
| --- | --- | --- | --- | --- |
| Model | Qwen3-8B Q4_K_M | Qwen2.5-14B Q4_K_M (8.99 GB, about 15-18 tok/s) | Qwen2.5-Coder-7B | 14B breaks the `record` budget; Coder is weaker on rubric grading of prose answers; Qwen3-8B fits with 5.57 GiB headroom |
| Runtime | `llama-cpp-python` in process | vLLM + AWQ | Transformers + bitsandbytes | One sequence needs no batching; vLLM start-up and memory reservation cost load time; bitsandbytes 4-bit is slow on Turing |
| Quantization | Q4_K_M | Q8_0 (8.7 GB, about half the decode speed) | Q3_K_M | Q8_0 breaks per-turn budgets; Q3 loses quality for a small speed gain |
| Who decides verdicts | Code over LLM labels (log-odds) | LLM writes the verdict | Pure rules, no LLM | LLM verdicts are injectable and not calibrated; pure rules cannot grade free answers |
| Question choice | EIG over a code-anchored bank | Fixed question script | LLM free generation | Fixed scripts waste questions; free generation gives unanchored and non-reproducible questions |
| Structure analysis | tree-sitter plus line fallback | Regular expressions only | Language servers | Regex misses structure; language servers need builds and network |
| JD relevance | Detector coverage plus deterministic keyword overlap | BM25 | Embedding or LLM ranking | Current M2 scoring stays transparent and requires no extra model; BM25/embedding ranking is not implemented |
| Output validity | JSON Schema grammar at decode time | Parse and retry | Free text with regex | Retries cost time with no contract for retries |
| Rank key | Lexicographic tuple | Weighted sum | LLM comparison | A tuple makes the "ownership first" rule auditable; LLM comparison is non-deterministic and fluency-biased |
| Resume source | `resume.txt` only | Parse `resume.pdf` | Both, merged | Quotes resolve against the text file; PDF parsing adds risk and a dependency |

### 13.2 Open questions (with recommended default)

| ID | Question | Recommended default |
| --- | --- | --- |
| Q1 | The bonus candidate-sourcing task is not specified in the starter kit. What must it do? | Build an isolated offline screener over a local pool of candidate folders (start-only forensics plus JD relevance) in `bonus/sourcing/`; skip it if the spec differs |
| Q2 | A repo that links to no resume project: list it as an extra project or omit it? | List it as an extra project named after the repo |
| Q3 | Is zero warnings a hard gate, or is exit 0 enough? | Zero warnings is a hard gate |
| Q4 | Primary submission form: Docker or notebook? | Docker primary; notebook as a second entry in M5 |
| Q5 | Should overall `Author` need every discussed repo project to be `Author`? | No: one `Author` project and no `Not Author` project is enough; per-project verdicts carry the detail |
| Q6 | Candidate answers in languages other than English? | Prompts in English; the model handles other languages; no translation step |
