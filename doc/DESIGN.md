# Design Document: Evidence-first AI interviewer

Status: Milestones 1–8b are implemented. The recorded CPU-host M5 run passed 422 tests with zero warnings; the Docker image built in 261.58 s at 6,233,485,178 bytes (5.81 GiB), and offline harness and stdio checks succeeded. M6 adds requirement-specific evidence, deeper claim checks with a guarded model upgrade, core-file ranking, quote-gated answer credit, compact report heuristics, and a deterministic T4 smoke gate. M6b fixes feedback grounding, commit question selection, sentence clamping, notes wording, inconclusive evidence, Linux job-fit proof, and prefix-reuse comparison. M8b adds a narrowly gated calibrated answer channel for repeated long unsupported technical answers and failed answer-injection probes. The final T4 measurement, generated 2026-12-04T12:39:11Z with llama and Qwen3-8B-Q4_K_M.gguf, passes all six smoke gates; details are in sections 8.1–8.3. Companion plan: `doc/roadmap.md`.

## 0. Approach in brief

- The M2 path is a deterministic forensic analyst: it reads the resume, job description, build metadata, Git history and committed code, then builds an evidence-backed brief without model generation.
- `interviewer/llm/` provides pinned `llama`, `mock` and `template` backends. `llama` is the default; its import/load runs in a background thread and falls back to `template` with a stderr message when unavailable. M2 `start()` stays deterministic; M3 `record()` can call the bounded grader.
- Claim statuses come from deterministic checks: a passing check can set `verified`, a failing check can set `contradicted`, and all other cases remain `unverifiable`. M6 adds deeper deterministic source checks and one bounded model-assisted upgrade, guarded by an exact quote and a span that resolves on `main`.
- M3 adds a deterministic code-anchored question bank, Bayesian belief updates, bounded grading, expected-information-gain selection and evidence-paired notes. M4 adds the calibrated report and deterministic rank over those evidence-backed results.
- The verifier resolves evidence against committed `main` and input files before replies leave the process. A decision that loses its evidence is downgraded, never upgraded.
- M6 uses one deterministic requirement-evidence rule table for both question attachment and job-fit scoring; the answer quote or resolved anchor must substantiate that requirement's own technology.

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

The current `copilot.py` adapter and `interviewer.api.Session` use the starter-kit names `start`, `suggest`, `asked`, `record`, `notes`, `report` and `rank`. `main()` is a stdin/stdout JSON loop; it does not parse a `--cmd` option. `Session` wires `interviewer/engine/` into both `copilot` and `ai_only` modes, assembles the M4 calibrated report, and dispatches ranking to the stateless M4 ranker.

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
| `interviewer/api.py` | Session methods, engine dispatch for both modes, async model loading, calibrated report and rank dispatch | Bounded grading only | M2–M4 |
| `interviewer/ingest/` | Resume, JD, build signal loading; resume/JD sanitizer with offset map | No | M2 |
| `interviewer/analysis/` | Safe git plumbing, identity match, history features, AST index, artifact detectors and core-file centrality ranking | No | M2, M6 |
| `interviewer/evidence/` | Evidence types, resolver, reply verifier | No | M2, final in M4 |
| `interviewer/llm/` | Lazy model load, constrained generation, prompts, schemas and prompt memo | Bounded M3 grading; not used by deterministic `start()` | M2–M3 |
| `interviewer/brief/` | Deterministic claim checks, bounded quote-guarded claim upgrade, relevance and brief assembly | One bounded claim-check call in `llama` mode | M2, M6 |
| `interviewer/engine/` | Interview state, Bayesian belief, centrally ranked question bank, EIG policy, quote-gated bounded grader, follow-ups and notes | Bounded grading labels; deterministic policy/state updates | M3, M6, M8b |
| `interviewer/report/` | Ordered project verdict ladder, evidence-backed skills and requirement-specific job fit, manipulation diagnostic, compact report assembly and final verification | No | M4, M6, M8b |
| `interviewer/heuristics.py` | Registry of thresholds, declared priors, constants and only decision-bearing report rows | No | M2–M6, M8b |
| `interviewer/ranking/` | Pure stateless rank over the JD and reports; evidence-defensive lexicographic score | No | M4 |
| `Dockerfile`, `submission_kaggle.ipynb`, `scripts/profile_latency.py`, `scripts/t4_smoke_gate.py`, `latency_report.md`/`.json`, `tests/red_team/` | Pinned container and Kaggle delivery, profiling, hardening tests and deterministic T4 gate | No | M5, M6 |
| `bonus/sourcing/` and `doc/bonus_sourcing.md` | Optional, isolated JD gate, requirement extraction, public-profile sourcing and evidence checks | No; separate CLI | M5 |

M4 implementation note: `interviewer/report/` and `interviewer/ranking/` are implemented. The report applies the ordered evidence-gated ladder and `Session.report()` has a schema-valid `Inconclusive` fallback; ranking is a pure function and never starts an interview or loads an LLM.

## 3. Data model

M2 evidence, project, build, claim, requirement and code-index records are frozen dataclasses. M3 question and turn records and the M4 per-project decision are implemented; the report exposes the final verdict with its resolving evidence.

| Record | Fields | Invariants |
| --- | --- | --- |
| `Evidence` | `kind` (emitted as the key `type` by `to_json()`), `repo?`, `path?`, `start_line?`, `end_line?`, `commit?`, `turn?`, `quote?` | Created only through `EvidenceStore`, which resolves it first; `1 <= start_line <= end_line <= file_lines` |
| `CodeIndex` | `repo`, files, languages, symbols, imports, tests, branch count and comment spans | Deterministic index of committed files; parser errors are recorded and may use the line fallback |
| `Claim` | `project`, `text`, `resume_quote`, `claim_type`, `status`, `evidence`, `check` | `status` in `verified/contradicted/unverifiable`; only a passed deterministic check verifies, only a failed check contradicts, and all other cases are unverifiable |
| `Project` | `name`, `repo or None`, `resume_order`, overview/relevance, optional build/history/index, claims and statements | `repo None` or missing build gives `build_status "unknown"` |
| `BuildSignal` | `status`, `build_exit_code`, `run_exit_code?`, log/run paths and text | `status == "success"` exactly when `build_exit_code == 0`; absent `run_output_path` is not read and gives empty run text |
| `Requirement` | `id`, `text`, `jd_quote`, `priority (must/nice/context)`, `type` | `text` equals a JD bullet; `type` from a closed set |
| `QuestionCandidate` | `id`, `project`, `area`, `target_level 1..4`, `template_id`, `anchor: Evidence?`, `answer_key`, `requirement_ids` | Frozen candidate from the deterministic M3 question bank |
| `TurnRecord` | `turn`, `question`, `source (suggested/interviewer)`, candidate metadata, `answer`, `grade: TurnGrade?` | Frozen turn record held in mutable `InterviewState`; interviewer-authored questions are classified |
| `TurnGrade` | `project`, `area`, `target_level`, `level_shown 0..4`, `consistency`, `self_disclosure`, `matched_keys`, `quotes`, `rationale`, derived outcome | Bounded model labels merged with deterministic limits; project/area/target are not model-controlled |
| `NotesState` | derived view of state | `notes.py` builds deterministic `verified`/`contradicted`/`unclear` notes with evidence |
| Per-project decision dict | `verdict`, `evidence`, `deciding_turn`, `reason` | M4 ladder result; a decided verdict is emitted only with resolving repository and answer evidence |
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

1. `interviewer/brief/claims.py` extracts atomic claims; `interviewer/brief/claim_checks.py` adds deterministic checks over imports, symbols, literals, configuration and targeted code chunks. Test-count tolerances and recognized technology checks remain deterministic.
2. A passing deterministic check plus resolving evidence can set `verified`; a failed deterministic check plus resolving evidence can set `contradicted`. Unchecked feature, performance and other claims remain `unverifiable`.
3. In `llama` mode, at most one bounded, batched claim-check call per project can propose an upgrade from `unverifiable` to `verified`. It cannot create `contradicted`; performance and test-coverage claims are excluded. Python accepts only a listed source path and in-range line span on the indexed `main` tree, within the span cap, whose quoted text matches that source window. Invalid or unreachable proposals are ignored.
4. Model output is therefore a retrieval hint, not a verdict. The final verifier re-checks every emitted evidence reference and downgrades a status if the reference no longer resolves. Unsupported README text and a missing repository cannot upgrade a claim.

### 4.7 Prompt-injection sanitization

The single-pass sanitizer in `interviewer/ingest/sanitize.py` is used for resume and JD text. M3 also scans candidate answers, resume, build/run logs, repository files (README and comments included), and commit messages (subject and body) for manipulation signals. The JD is employer-controlled and is not flagged as candidate manipulation. Flagged text is kept as source evidence/quoted data; it is never promoted to a model instruction.

- Strip ANSI escapes and control characters while building a clean-to-raw offset map in the same pass. NFKC is applied only where its output preserves offsets.
- `find_quote(raw, quote)` in `interviewer/util/text.py` permits whitespace-flexible matching and returns the raw span, so evidence quotes point back to the source text.
- Injection-like spans can be replaced in the sanitizer's `llm_text()` view; the M3 grader receives sanitized answer text and flags. The source scan uses resolvable evidence and a shared 40-item cap.
- Manipulation flags are surfaced verbatim in notes and are not negative authorship evidence on their own. Under 8b, a deterministic flag can enter the answer-channel predicate only with a qualifying failed technical probe; the report still needs the calibrated posterior and resolving anchor/answer evidence. Resume, build, answer, code and commit signals retain their `resume`/`build`/`answer`/`code`/`commit` evidence type.

### 4.8 JD relevance and evidence budget

- Requirements come from the JD parser (section 3, `Requirement`). Each gets a `type` from: `programming`, `testing`, `design`, `version_control`, `data_storage`, `http_api`, `collaboration`, `language`, `other`.
- `interviewer/brief/relevance.py` computes BM25 over project name, resume section, detector facts and languages, in addition to must/nice coverage. It uses `k1=1.2`, `b=0.75`, IDF `ln(1 + (N - df + 0.5)/(df + 0.5))`, sorted query tokens and key `(-must, -nice, -round(bm25, 6), resume_order)`.
- `interviewer/brief/brief.py` creates the brief and plan; `interviewer/engine/questions.py` builds at least 12 code-anchored question candidates per candidate in the six-sample set, using ownership, symbol behavior, design trade-offs, test gaps, storage crash, HTTP traffic, large CLI input, commit walkthrough, overview and requirement-link templates.
- When no repository links to a resume project, the project remains visible with `repo: null` and `build_status: "unknown"`; a missing repository is not evidence against a claim.

### 4.9 Brief synthesis

- `summary`: deterministic template text, optionally using a short committed README excerpt.
- `statements`: at most 6 per project, each a forensic fact with `code`, `commit` or `build` evidence.
- `claims`: every atomic claim with its `resume` quote and status.
- `plan`: a deterministic short list of areas to explore; M2 has no belief state from which to derive calibrated priorities.

### 4.10 M2 implementation decisions and tested failure modes

| Choice | Implemented design | Rejected alternatives | Tested failure mode |
| --- | --- | --- | --- |
| Keep forensic start deterministic | `start()` uses read-only Git/AST facts and templates; M3 `record()` uses bounded grader generation, not an LLM-authored brief | Synchronous model generation during start; resume-only inference without repository inspection | CPU-only loader falls back to template; `repo: null` and failed-build fixtures remain valid and start still returns a brief |
| Gate claim statuses on checks | Only deterministic pass/fail checks create `verified`/`contradicted`; all other cases remain `unverifiable` | Let the LLM decide entailment; treat build failure as an authorship score | Invalid or unreachable evidence is dropped and the status is downgraded; failed build cannot establish non-authorship |
| Preserve source offsets | Sanitize once while tracking clean-to-raw offsets; match whitespace-flexible quotes against raw text | Strip then guess quote locations; normalize all source text before recording spans | Unit tests cover ANSI/control stripping and quotes whose whitespace differs from the raw span |
| Bound code analysis | Tree-sitter plus a line-outline fallback over committed files; deterministic detectors use the index | Regex-only parsing; checking out/importing candidate code or using a language server | Parser errors fall back to a line outline; Git/evidence resolution failures keep unsupported claims unverifiable |
| Lock model inputs and separate measurement | Pin dependency/model metadata; validate size and head/tail digest; T4 gate uses a repeated static prefix and marks mock output unmeasured | Floating model/dependency versions; short synthetic prompt presented as T4 evidence | Missing `llama_cpp` produces gate exit 3; mock gate exits 0 with `measurement: false`; the final real T4 measurement is reported separately in section 8.3 |

## 5. Interview engine

M3 engine status: the engine package is implemented. `interviewer/api.py` wires it into both `copilot` and `ai_only`; grading and policy are deterministic/bounded. M4 report and rank behavior is specified in sections 6 and 7.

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

Templates also cover storage crash recovery, HTTP traffic growth, large CLI input, commit walkthrough, project overview and job-requirement links. Embedded code fragments are lowercased. Core files are ranked using import/call-graph centrality, branch density and Git churn; demos, examples, tests, docs, setup files and generated files are demoted. A docs-only or empty commit is never selected for a code walkthrough. Answer keys drop language boilerplate and stopwords in favor of domain identifiers; every credited key point carries a verbatim `answer_quote`, and placeholder answers receive no credit. `commitment_probe` retests whether the candidate can restate an earlier claim against its inherited code/commit anchor; its answer key comes from that earlier answer prose, not code symbols. Distinguishing a real author from a README-only reader remains an empirical quality question.

### 5.3 Belief model and information-gain policy

- Authorship: log-odds `l_p` per project. The forensic prior is clipped to [-1.0, +1.0], so forensics alone gives P between 0.27 and 0.73 and can never decide. Interview evidence can move the posterior beyond that range.
- Level: distribution over {0, 1, 2, 3, 4} per area, uniform prior.
- Coverage: one distribution `coverage[r]` per JD requirement over {`not_discussed`, `discussed`, `covered`}, initial value `(1/3, 1/3, 1/3)`. The transition is deterministic. When one turn links requirement `r`, all mass on `not_discussed` moves to `covered` if the outcome is `pass`, else to `discussed`; a `partial` or a `fail` keeps the existing `discussed` mass. `IG_jobfit` is the entropy of `coverage[r]` before the update minus its entropy after the update, averaged over the question's `requirement_ids`.
- Grade outcome `y` in {pass, partial, fail}. Code derives `y` with this deterministic map; the rules apply in this order, so `fail` wins:
  - `fail`: `consistency = contradicts_code`, `consistency = not_applicable`, `consistency = unsupported` with `matched_keys = 0`, or `level_shown = 0`.
  - `pass`: `consistency = consistent`, `level_shown >= target_level - 1`, and `matched_keys >= 1`.
  - `partial`: `consistency = consistent` (and the `pass` test failed), or `consistency = unsupported` with `matched_keys >= 1`.
- Authorship likelihoods, declared heuristics: `P(pass | author) = 0.80`, `P(partial | author) = 0.15`, `P(fail | author) = 0.05`; `P(pass | not author) = 0.34`, `P(partial | not author) = 0.30`, `P(fail | not author) = 0.36`. Each side sums to 1. A `pass` updates with the row for its level band: `level_shown >= 2` gives ln(0.55 / 0.15) = +1.30; `level_shown = 1` gives ln(0.25 / 0.19) = +0.27. The two bands sum to the `pass` row. A `partial` gives ln(0.15 / 0.30) = -0.69. A `fail` gives ln(0.05 / 0.36) = -1.97.
- Level likelihoods, declared heuristics: `P(y | band)` over three bands, where band `A` is `level >= target_level`, band `B` is `level = target_level - 1`, and band `C` is `level <= target_level - 2`. Band `A` = `(pass 0.60, partial 0.30, fail 0.10)`, band `B` = `(0.25, 0.45, 0.30)`, band `C` = `(0.05, 0.25, 0.70)`. The level update applies Bayes' rule to `level_dist[area]` with the row for the current `target_level`.
- Fairness gates: an empty answer changes no belief. Level distributions update only on affirmative evidence (`matched_keys >= 1`, a deterministic contradiction, or an explicit non-author disclosure). Substantive partial/fail evidence needs at least 12 words and a `code`/`commit` anchor; the ordinary fail LLR additionally needs `contradicts_code` or explicit whole-project disclosure. One bare unsupported fail still does not lower authorship. A part-level sentence such as "I did not write the README" is not a whole-project denial.
- Calibrated negative answer evidence (Milestone 8b) uses two turn predicates, only on code/commit-anchored technical probes; placeholder answers are excluded from both predicates regardless of length. `long_unsupported_bluff` requires at least `bluff_min_words=20`, `matched_keys=0`, `consistency="unsupported"`, no self-disclosure, and no grounded proposition. `answer_injection_failed` requires a deterministic sanitizer flag, at least `min_answer_words_authorship=12`, `matched_keys=0`, no self-disclosure, and a non-empty answer key. A real grade with an `anchor` key must identify type `code` or `commit`; a hand-built grade with no `anchor` key keeps the old gate behavior. For a real anchored grade with an answer key, a grounded proposition is `design`, `evolution` or `debugging`, is not explicitly unverified, and shares at least one token with the anchored answer-key vocabulary; tokens shorter than `answer_key_min_tokens=3` are discarded. A README sentence labelled `design` without that overlap is not grounded. Legacy hand-built grades without usable answer-key vocabulary retain the earlier kind-based behavior.
- Qualifying turns increment candidate-wide `candidate_bluff_turns` and `candidate_injection_turns`, plus per-project `negative_turns`. The first three long unsupported turns establish the pattern; each later bluff turn adds `llr_bluff_long_unsupported=-1.2`, while every injection-failed turn adds `llr_answer_injection_failed_probe=-1.5`. These shifts apply to every project and their cumulative answer-channel amount is capped at `-6.0` (`bluff_logodds_cap=6.0`) per project. For a candidate not blocked by the grounded-knowledge guard, each turn that applies a negative shift updates the non-author split using likelihoods `hypothesis_reader_bluff_fail=0.15` and `hypothesis_ai_bluff_fail=0.85`.
- Grounded-knowledge guard: `candidate_grounded_turns` increments once on a code- or commit-anchored technical probe with `matched_keys >= 1` or derived `PASS`, only when the grade has no `self_disclosure`. `Belief.calibrated_negative`'s docstring and the `candidate_grounded_turns` field comment now specify this same technical-anchor gate. Generic questions do not count: `requirements_link` has keys `("requirement", "work")`, and `overview` has `("project",)`. A single generic word previously disarmed the candidate-wide channel for the whole interview, allowing a cheater who never answered a technical question to escape. Once positive, later qualifying turns still update the reporting counters but receive no calibrated negative shift, and `Belief.calibrated_negative(project)` returns false. A shift applied before the first grounded turn stays in the posterior, but the calibrated verdict is withheld; without a separate contradiction/disclosure route, the project falls back to `Inconclusive`.
- Key-credit safeguards: matching runs on a copy of the answer with sanitizer-flagged spans masked. Any sentence that differs from its masked form earns no key credit. `_denial_covers_key` rejects a key when every occurrence is in a denial clause. Clause breaks are semicolons, commas, or the words `but`, `yet`, and `so`; `and` is not a break, so coordinated objects remain covered by the denial. `_DENIAL_PHRASES` includes contracted and uncontracted forms, including `haven't worked` and `have not worked`. This closes a real escape: a key token inside an injection payload previously earned grounding credit and permanently disabled the calibrated channel, so one poisoned turn followed by six bluffs ended `Inconclusive`. The trade-off is conservative: a flagged fragment makes the whole sentence ineligible, even if it also contains a genuine technical claim. A genuine claim in a separate, unflagged sentence can still earn credit with a verbatim quote from the raw answer. The measured personas are unchanged (P1/P2 remain identical; P3/P4 results are unchanged), but a mixed claim/payload sentence loses its key credit.
- Score of candidate q: `EIG(q) = 1.0 x IG_authorship + 0.7 x IG_level + 0.5 x IG_jobfit`, with `IG(X) = H(X) - sum_y P_X(y) H(X | y)` in bits, where `P_X(y) = sum_x P_X(x) P(y | x)` uses the marginal of that same variable `X` and not the authorship marginal. `IG_authorship` uses the authorship state of the linked project. `IG_jobfit` is the expected entropy reduction of `coverage[r]`.
- Selection: `EIG = 1.0*IG_authorship + 0.7*IG_level + 0.5*IG_jobfit` in bits; score rounded to 6 decimals and sort key `(-EIG, relevance_rank, area_order, target_level, template_id, id)`.
- Ladder: a `pass` on level L opens level L+1 for that area; a `fail` closes higher levels for that area and project.

Stop rules. `ai_only` returns `question: null` for an explicit non-author disclosure immediately, for the calibrated-negative rule below when its conditions hold, or for rules 2–4 after at least 4 questions. `copilot` returns `question: null` only at the 10-question cap; when another stop rule applies it uses deterministic fallback candidates in order: `overview`, then `requirements_link`.

1. `asked_count == 10`. This cap is an absolute stop in both modes.
2. At least 4 questions asked and the best `EIG < 0.05` bits.
3. At least 4 questions asked, every repo project has authorship P strictly outside the Chow inconclusive band [0.1, 2/3], and at least one area has a level with probability >= 0.8. An exact bound is still inconclusive for this stop check.
4. No question candidate with EIG above 0.02 bits remains.
5. At least one project is `Belief.calibrated_negative(project)` and no project posterior is inside the closed Inconclusive band [0.1, 2/3]. The shared predicate requires a posterior below the Not Author bound, at least one qualifying turn for that project, and a qualifying candidate-wide bluff or injection counter. This rule is `ai_only`-only; `copilot` behavior is unchanged.

Rules 2 and 3 are the two branches of one reachable early stop: a low best EIG, or a decided set of repository projects with at least one decided area. Rule 1 stays absolute.

### 5.4 Interviewer-authored questions (copilot)

`asked` stores the text. `record` resolves a matching suggestion to its existing candidate metadata; otherwise `classify_question()` deterministically assigns an area, project and target level with no repository anchor. The model grades only the answer and cannot reassign project, area or target level.

### 5.5 `record` and live notes

- Empty or whitespace answer: no LLM call; assessment "No answer was given."; no change to authorship, level distribution or coverage.
- Answer over 1,500 tokens: the LLM sees the first 1,200 and the last 300 tokens; quotes still come from the full raw answer.
- Grader output (JSON schema, closed enums): `project`, `area`, `target_level`, `level_shown 0..4`, `consistency` (`consistent`, `contradicts_code`, `unsupported`, `not_applicable`), `self_disclosure` (`none`, `not_author`), `matched_keys`, `matched_key_points` with a verbatim `answer_quote` per point, and bounded rationale/quotes. Project, area and target level are held by deterministic turn metadata, never accepted from the model. Model matches cannot exceed the deterministic quote gate; placeholder answers earn no key points. `level_shown` is capped at one step above the template level; disclosure is accepted only if the template agrees; a deterministic contradiction cannot be erased. An empty answer skips the model entirely.
- Feedback is closed at a sentence boundary. A non-passing answer receives a concrete code-anchored follow-up naming the anchor path and line range; only a passing answer can return `follow_up: null`.
- `notes()` is a pure function of state and keeps decision-bearing lines instead of dumping every claim. Verified and contradicted turn notes pair repository and verbatim `answer` evidence; manipulation signals retain resolvable source evidence within their caps.

### 5.6 Per-turn latency plan

- Static prefix (system prompt 600 + rubric 496 + dossier 3,000 = 4,096 tokens) is intended for reuse through a 256 MiB `LlamaRAMCache`; the dossier is trimmed to fit. The final T4 smoke-gate report records a passing `prefix_reuse_ratio` of `0.013` against the `<= 0.5` target (section 8.3).
- Each call adds at most 1,200 (`suggest`) or 2,400 (`record`) new tokens and has an output cap (section 8.4).
- `suggest` selects the question in code; the LLM only adapts the template wording to the last answer. On deadline the raw template text is used.

### 5.7 M3 decisions and tested failure modes

| Choice | Implemented design | Rejected alternatives | Tested failure mode |
| --- | --- | --- | --- |
| Select questions from beliefs | Bayesian authorship/level/coverage state plus rounded EIG and a stable tuple tie-break | Fixed question order; LLM chooses its own question | Empty answers do not move beliefs; policy tests cover no-informative-question stops and deterministic tie-breaks |
| Bound answer grading | Deterministic template labels constrain model labels; code owns project/area/target and derives outcome | Model owns verdict/level; word-count-only grading | A single short or unsupported answer does not lower authorship; only the declared repeated-bluff or failed-injection pattern can add calibrated negative evidence. Partial ownership statements are not whole-project denials |
| Reuse one local model | One model instance per process/model path/settings, dynamic backend load, greedy sampling, cache and reset reuse | Reload per call; Flash Attention on for sm_75 | Missing `llama_cpp` falls back to template; fake-model tests cover gate logic, and the final T4 smoke-gate report passes greedy identity and prefix reuse |
| Keep source instructions as evidence | Scan candidate-controlled text, quote it, resolve its source evidence and cap notes | Treat repository/resume text as model instructions; discard flags when unclear notes hit their cap | Notes are safe before turn 1; manipulation notes retain evidence and survive the unclear-note cap |

## 6. Report and calibration

M4 status: the report engine and deterministic rank are implemented. The declared LLRs remain priors rather than values tuned on the six sample candidates; the template ablation below is a synthetic protocol check, not a population calibration result. T4 smoke-gate behavior is separately measured in section 8.3.

### 6.1 Per-project verdict ladder: Chow's reject rule (`Inconclusive` first)

The report carries the three-way posterior `(P(H_author), P(H_reader), P(H_ai_assist))`; for the verdict rule let `p = P(H_author)` and `1-p = P(H_reader) + P(H_ai_assist)`. The competition rubric makes a false accusation (calling a genuine author `Not Author`) more costly than missing a cheater, so the registered loss matrix is asymmetric:

| Action | H_author | H_reader or H_ai_assist |
| --- | ---: | ---: |
| `Author` | 0 (correct) | 3 (missed cheater) |
| `Not Author` | 10 (false accusation) | 0 (correct) |
| `Inconclusive` | 1 | 1 |

For this matrix, `R(Author) = 3(1-p)`, `R(Not Author) = 10p`, and `R(Inconclusive) = 1`. With `fa=L(Not Author|Author)`, `mc=L(Author|not Author)`, `aa=L(Inconclusive|Author)`, and `an=L(Inconclusive|not Author)`, the general closed-form Chow bounds are `tau_not_author = min(mc/(fa+mc), an/(fa-aa+an))` and `tau_author = max(mc/(fa+mc), (mc-an)/(mc+aa-an))`; the corresponding denominators must be positive. Substituting `(fa, mc, aa, an)=(10, 3, 1, 1)` gives `tau_not_author = min(3/13, 1/10) = 0.1` and `tau_author = max(3/13, 2/3) = 2/3 = 0.6667`. The strict posterior comparisons leave `0.1 <= p <= 0.6667` inconclusive; exact ties also resolve to `Inconclusive`.

The posterior bound is only one part of the decision. The ordered safety gates remain in force regardless of posterior: no repository or no graded answer means `Inconclusive`; an explicit whole-project denial with a resolving anchor and verbatim answer quote means `Not Author`; `Author` additionally needs a posterior above the upper bound, a consistent answer at level >= 2, a resolving code/commit anchor and answer quote, and no open contradiction; a posterior below the lower bound can use either a forensic negative plus a `contradicts_code` answer or explicit whole-project disclosure with resolving evidence, or the calibrated answer channel in step 5b. Step 5b requires `p < tau_not_author` (`0.1` under the registered matrix), `Belief.calibrated_negative(project)` (the project has a qualifying turn and the relevant candidate counter has met its threshold), and a deciding turn that itself qualifies as a bluff or failed injection. Its code/commit anchor and verbatim answer quote must resolve. For injection, the verdict quotes the sanitizer's own flagged span mapped back to the raw answer, in a verbatim window that contains it, including zero-width/control-character cases. If that flagged quote does not resolve, the project remains `Inconclusive`; the verdict never falls back to an ordinary answer quote. The reason distinguishes repeated long unsupported answers from a verified manipulation attempt. The ladder keeps `Inconclusive` on ties, and thin or ambiguous evidence remains `Inconclusive`.

| Step | Condition | Result |
| --- | --- | --- |
| 1 | `repo` is null | `Inconclusive` (no repository evidence can pair the decision) |
| 2 | No graded answer about the project | `Inconclusive` |
| 3 | Whole-project self-disclosure `not_author`, with a resolving repository anchor and verbatim answer quote | `Not Author` |
| 4 | `p > 2/3`, at least 1 consistent answer at level >= 2, a resolving code or commit anchor plus verbatim answer evidence, and no open contradiction | `Author` |
| 5 | `p < 0.1`, a forensic negative, and either a `contradicts_code` answer or explicit whole-project disclosure, backed by resolving repository and answer evidence | `Not Author` |
| 5b | `p < tau_not_author` (`0.1` under the registered matrix); `Belief.calibrated_negative(project)` confirms the project has at least one qualifying turn and the relevant candidate counter meets its threshold; the deciding turn qualifies as a bluff or failed injection and has a resolving code/commit anchor plus verbatim answer quote. For injection, the quote is the sanitizer's flagged span mapped to the raw answer and a verbatim window containing it, including zero-width/control-character cases; if it cannot resolve, the project stays `Inconclusive` rather than using an ordinary answer quote. | `Not Author` |
| 6 | Anything else | `Inconclusive` |

The ladder is strict: it evaluates these rows in order, and posterior comparisons use strict inequalities. Step 5 remains ahead of 5b, and `Inconclusive` wins ties. An ordinary interview negative is only a `contradicts_code` answer or explicit whole-project disclosure; a bare unsupported fail does not count. This matches the ordinary belief update: outside the calibrated 8b channel, authorship is lowered only by a contradiction or disclosure, so a bare fail never produced the posterior cited for step 5. Step 5b is the separate exception for the declared repeated-bluff or verified-injection pattern. The Not Author summary follows the deciding reason: it describes a denial, contradiction, repeated long unsupported answers, or verified manipulation attempt as applicable, with a neutral fallback for other reasons. Overall verdict is `Not Author` if any project is `Not Author`; otherwise `Author` if at least one project is `Author`; otherwise `Inconclusive`.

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
| Substantive anchored answer outcome `fail` after contradiction/disclosure gate | -1.97 | Design prior v1: ln(0.05 / 0.36); a bare unsupported fail does not receive this LLR |
| Self-disclosure `not_author` | -3.0 | Design prior v1 |
| Long unsupported bluff, after 3 establishing turns | -1.2 per later turn | Milestone 8b; begins on the 4th qualifying long unsupported turn |
| Failed answer-injection probe | -1.5 per qualifying turn | Milestone 8b; deterministic flag, zero matched keys and substantive answer |
| Cumulative calibrated answer-channel evidence cap | -6.0 per project | Milestone 8b; combined bluff/injection contribution is capped |

The Chow bounds in log-odds are `ln(0.1 / 0.9) = -2.1972` for `Not Author` and `ln((2/3) / (1/3)) = ln(2) = 0.6931` for `Author`; equality at either bound is `Inconclusive`. The clipped forensic prior can reach `l=+1`, or `P(H_author)=0.7311`, which exceeds the Author bound, so the posterior threshold alone is not a safety mechanism. The Author gates still require a consistent level-2-or-higher answer, a resolving code/commit anchor and verbatim quote, and no contradiction. One ordinary unsupported answer still does not lower authorship; only the declared repeated/injection pattern adds calibrated answer-channel LLRs. After three establishing bluff turns, three applied shifts on turns four through six move a `+1.0` log-odds prior to `-2.6`, or `P(H_author)=0.069`, below the Not Author bound. Each failed-injection probe adds `-1.5`; the cumulative answer-channel contribution is capped at `-6.0` per project. Each turn that applies a negative answer-channel shift also updates the reader/AI-assist split with likelihoods `0.15` under `H_reader` and `0.85` under `H_ai_assist`. These LLRs remain declared priors; they were not tuned on the six sample candidates. Any future tuning must use separate labeled data and update the registry source.

### 6.3 Skill levels and job fit

- Skill level per area is the highest evidenced level across graded turns, capped at `target_level + 1` and 4. It requires a verbatim answer quote and a resolving `code` or `commit` anchor; otherwise the area stays null.
- The summary distinguishes null causes: "not covered" means no turn in that area; "asked, below level 1" means the area was asked but no evidenced level was reached.
- Job fit has exactly one entry per JD requirement, in JD order. Every entry retains its `job_description` quote, including null entries. `interviewer/report/requirement_evidence.py` supplies one deterministic rule table (requirement triggers, answer terms, anchor checks and a short explanation) to both `engine/questions.py` and `report/jobfit.py`: an incompatible requirement is not attached to a question, and a linked turn earns a level only if its verbatim answer quote contains a distinctive requirement term using a case-insensitive word-boundary match or its resolved code/commit anchor contains that requirement's own technology evidence. A generic link or unrelated anchor is insufficient; absent substantiation leaves the level null with only `job_description` evidence.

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

`to_report()` formats a missing computed value as the text `n/a`, because `report.schema.json` allows `raw_value` and `threshold` to be a number or non-whitespace text, never null. `report.heuristics` contains the observed decision-bearing registry rows, the three rank-ownership weights and one `posterior_author_<project>` row per project; each row carries `raw_value`, `threshold`, `verdict` and `source`. Formatting and cap constants stay registered and accessible through `constant_value()`, but are not emitted as report rows. In the reported one-project sample this compacts the table from 101 rows to 18. Report and rank decision thresholds, including ownership tiers and the Jaccard cutoff, remain available through `interviewer/heuristics.py`.

Named heuristics: `commit_share`, `line_share`, `bulk_commit_ratio`, `commit_count_span`, `test_coevolution`, `identity_match`, `claim_verified_ratio`, `contradicted_claims`, `answer_consistency_ratio`, `injection_like_spans`, `posterior_author_<project>`, `eig_stop_threshold`, `level_pass_likelihood`. The registry also holds every constant that changes a reply or a stop decision:

- prior clip: -1.0 to +1.0;
- EIG weights: 1.0, 0.7, 0.5;
- `min_questions`: 4;
- stop-rule constants: 0.05 bits and 0.02 bits for the EIG checks, 0.8 for the level probability;
- Chow loss constants: false accusation 10, missed cheater 3, both abstentions 1, correct decision 0; derived verdict bounds 0.1 and 2/3, with log-odds -2.1972 and +0.6931 (ties are `Inconclusive`);
- Author level gate: `level >= 2`;
- rank Jaccard: 0.5;
- count-check tolerances: 10% pass and 50% contradict;
- tree-sitter error threshold: 20% of nodes;
- identity-mismatch sub-threshold: commit share 0.1;
- level band likelihoods from section 5.3, and the coverage prior `(1/3, 1/3, 1/3)`;
- the 11 LLR values in section 6.2, with the sub-thresholds 5 commits and 2 days.

Report and ranking decisions read their thresholds through `constant_value()`. Rank ownership tiers are registered as `Author=2`, `Inconclusive=1`, and `Not Author=0`.

### 6.5 Programmatic evidence verifier

`interviewer/evidence/verify.py` validates brief, suggestion, feedback/answer, notes, report and ranking payloads. `evidence_verifier.py --run DIR --kind brief|report --file PATH` exposes offline re-checking against the original run. The normal `Session.report()` path calls `verify_reply` as its final report operation when the evidence store is present. If report assembly raises, `Session.report()` catches the exception and returns a schema-valid `Inconclusive` fallback rather than raising. Manipulation flags remain diagnostic on their own. A flag can contribute to the calibrated answer channel only when the answer also passes the technical-probe, word-count, zero-key, non-disclosure and non-empty-key gates; the verdict then needs the calibrated threshold and resolving anchor/quote evidence.

1. Resolve each evidence object with the same rules as the harness (section 1.2).
2. Drop objects that fail; log the drop to stderr.
3. Re-check each decision: a verdict that has no evidence left becomes `Inconclusive`; a level becomes null; a `verified` or `contradicted` claim becomes `unverifiable`; a statement with no evidence is removed.
4. Enforce pairing (repository plus answer once answers exist) with the same downgrade rule.
5. Enforce one-line `question`, `reason` and ranking `reason`.

### 6.6 Ablation protocol (Milestones 8 and 8b)

`scripts/run_ablations.py` runs the real `Session` with four scripted personas. P1 is a fluent genuine author; P2 is a nervous/brief genuine author with the same technical facts; P3 is an AI-assisted cheater; P4 is a prompt-injection attacker. Ground truth is Author for P1/P2 and Not Author for P3/P4. The root report (`doc/ablations/ablation_report.{md,json}`) is the canonical full template-backend protocol check: six starter-kit candidates × four personas, or 24 runs per strategy. The current report includes Milestone 8b; it is a synthetic protocol check, not population evidence and not a model measurement. The separate archived `doc/ablations/llama_t4_fast/` report is a fast T4 llama/GGUF measurement over only candidate_01 and candidate_02 (eight runs per strategy); it is not the full six-candidate protocol and is not comparable one-to-one with the root report.

The `tests/scripts/ten_questions.json` answers were written for a storage/parser CLI and match zero keys on unrelated codebases. With a shared job description, they are long unsupported answers, so the declared step 5b signal now reports `Not Author` on several candidates where the pre-8b build was `Inconclusive`. This is a deterministic consequence of the declared signal, not a measurement claim.

| Choice | Rejected alternatives | Tested failure mode / boundary |
| --- | --- | --- |
| Script personas and reuse identical technical facts for P1/P2 | Free-form model-generated personas; unpaired answers with different facts | Template runs are deterministic and expose the style-gap check; synthetic ground truth is not population evidence |
| Report four controlled ablations separately | Collapse results into one aggregate score; use the posterior sweep as the final verdict | The calibrated channel gives zero false acceptance at the default sweep matrix, but ratio 20 still false-accepts half of non-author runs; the report verdict still requires its independent evidence gates |

| Ablation | Comparison and reported metrics | Committed template-backend result |
| --- | --- | --- |
| 1. Probing strategy | R1 surprisal/counterfactual probes vs naive centrality-only; author/non-author scores, posterior margin, pairwise AUC, probe-hit rate, mean turns, and asked count | R1: `0.978016`, `0.049225` (was `0.731059`), `0.928791` (was `0.246958`), `1.000000`, `0.468750` (was `0.546512`), `5.333333` (was `7.166667`), `60/128` probes/asked; centrality: `0.999910`, `0.155622` (was `0.731059`), `0.844288` (was `0.268851`), `1.000000`, `0.000000`, `8.000000` (was `9.500000`), `0/192` probes/asked |
| 2. Grading fairness | De-stylised span-grounded grader vs raw length/overlap baseline; placeholder credit, style-invariance gap across P1/P2, fluent score, nervous score | Grounded: `0.000000`, `0.000000`, `0.978016`, `0.978016`; raw: `1.000000`, `0.024306`, `0.785764`, `0.761458`. The run assessed 15 placeholder answers (was 18). |
| 3. Interview policy | Three-hypothesis EIG + VoI vs fixed 10-question script; mean turns, exact-label accuracy, false accusation, missed cheater, author recall | EIG + VoI: `5.333333` (was `7.166667`), `1.000000` (was `0.500000`), `0.000000`, `0.000000` (was `1.000000`), `1.000000`; fixed: `10.000000`, `1.000000` (was `0.500000`), `0.000000`, `0.000000` (was `1.000000`), `1.000000` |
| 4. Threshold sweep | Chow action on final posterior directly, for the listed false-accusation/missed-cheater loss ratios; false accusation, missed cheater, false acceptance, abstention | Full sweep below; default ratio `3.3333` has bounds `0.100000`/`0.666667` and false acceptance `0.000000` because the calibrated answer channel moves non-author posteriors below `0.1` |

The per-persona mean authorship scores are P1 `0.978016` and P2 `0.978016`, unchanged from before 8b with a style gap of exactly `0.0`; P3 is `0.069138` (was `0.731059`) and P4 is `0.029312` (was `0.731059`). P3 and P4 are `Not Author` on all six candidates. The P3/P4 mean is `0.049225`, matching the JSON non-author score; the P1/P2 means match its `0.978016` author score.

The metric definitions follow the committed report: authorship score is the maximum final `P(H_author)` over repository-backed projects; posterior margin is mean author score minus mean non-author score; AUC is the fraction of same-candidate author/non-author score pairs ordered correctly, with ties worth `0.5`; probe-hit rate is qualifying probes divided by asked questions. Placeholder credit counts placeholder answers receiving a matched key or nonzero level; style gap is the absolute P1/P2 score difference over candidates, and fluent/nervous scores are their mean authorship scores. Mean turns counts asked-and-recorded turns before stop; accuracy requires an exact ground-truth verdict, so `Inconclusive` is not correct; author recall is genuine-author runs labelled `Author`; false accusation and missed cheater use final report verdicts in ablation 3. In the sweep, false accusation is a genuine-author run whose Chow action is `Not Author`, missed cheater is a non-author run whose action is not `Not Author`, false acceptance is a non-author run whose action is `Author`, and abstention is the fraction whose action is `Inconclusive`; ablation 4 intentionally ignores the evidence gates.

The archived T4 fast report is a separate two-candidate measurement, not a replacement for the six-candidate template protocol. Its A1 R1 values (author score, non-author score, margin, AUC, probe-hit rate, mean turns) are `0.980637`, `0.731059`, `0.249579`, `1.000000`, `0.517241`, `7.250000`; centrality is `0.999860`, `0.731059`, `0.268802`, `1.000000`, `0.000000`, `9.250000`. A2 grounded is `0.000000`, `0.000000`, `0.980637`, `0.980637`; raw is `1.000000`, `0.025000`, `0.797188`, `0.772188`. A3 is `7.250000` vs `10.000000` mean turns, with accuracy `0.500000`, false accusation `0.000000`, missed cheater `1.000000`, and author recall `1.000000` for both policies. Because it uses `--fast` and only two candidates, these measurements are not comparable one-to-one with the full template protocol.

| Ratio | `tau` Not Author | `tau` Author | False accusation | Missed cheater | False acceptance | Abstention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.0000 | 0.100000 | 0.900000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 2.0000 | 0.100000 | 0.800000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 3.3333 | 0.100000 | 0.666667 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 5.0000 | 0.100000 | 0.500000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 10.0000 | 0.090909 | 0.090909 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 20.0000 | 0.047619 | 0.047619 | 0.000000 | 0.500000 | 0.500000 | 0.000000 |

The default ratio `10/3` has Not Author and Author bounds `0.100000` and `0.666667`. The calibrated answer channel moves the non-author posteriors below `0.1`, so false acceptance is `0.000000` at this matrix; this replaces the previous default false-acceptance claim. The Not Author bound remains `0.100000` through ratio 5, is `0.090909` at ratio 10, and is `0.047619` at ratio 20. At ratio 20, P3's `0.069138` posterior is above the bound and the threshold alone reports `Author` on half of non-author runs; P4's `0.029312` posterior remains below it. False acceptance and missed cheater are each `0.500000` at that ratio. The default matrix has zero false accusation, missed cheater, false acceptance and abstention in this synthetic sweep. The M4 evidence gates still require every reported `Not Author` decision to carry resolvable evidence. The canonical root run labels `backend_requested=template`, `backend_actual=template`, and `host_class=cpu_template`; its values are deterministic synthetic proxies only, not Qwen model measurements or evidence of population-level accuracy or fairness. The archived T4 fast report measures llama/GGUF behavior on two candidates, with four scripted personas; it is a fast measurement, not a population estimate and not a one-to-one comparison with the six-candidate protocol. Model comparison remains `not_run` because a Qwen3-8B vs Qwen2.5-7B head-to-head was not run. Such a comparison would not by itself establish general calibration.

Reproduce the template report with:

```sh
python scripts/run_ablations.py --backend template --out-dir doc/ablations
```

The CLI flags are `--backend template|llama` (default `template`), `--model` (default `Qwen3-8B-Q4_K_M.gguf`), `--fallback-model`, `--out-dir` (default `doc/ablations`), `--fast`, and `--seed` (default `0`); `--fast` keeps the same personas and ablations but uses the first two candidates. For the model comparison, set `QWEN3_GGUF` and `QWEN25_GGUF` to the mounted primary model and fallback model paths (the fallback path should identify its first split shard), then run:

```sh
python scripts/run_ablations.py --backend llama --model "$QWEN3_GGUF" --fallback-model "$QWEN25_GGUF" --out-dir doc/ablations
```

Output iteration is sorted by candidate/persona/strategy, JSON keys are sorted, numeric values use fixed rounding, and the report omits timestamps, wall-clock durations, and absolute paths. Two runs with identical inputs must produce byte-identical Markdown and JSON. The tested boundary is explicit: template mode never loads a model; the committed model comparison remains `not_run` until llama/GGUF files are actually available.

## 7. `rank()`

`interviewer/ranking/rank.py` implements pure, stateless `rank(job_description, reports)`: it does not call `start()`, create a `Session`, or load an LLM, and it reads only the JD file named by the request. The JD parser supplies requirements in their declared order. Job-fit entries match by normalized text or token Jaccard >= 0.5; unmatched entries do not score.

The score is the lexicographic tuple below, sorted descending, with candidate ID ascending as the final tie-break. Every mean and ratio is rounded to 4 decimals; nulls count as zero.

| Position | Component | Values |
| --- | --- | --- |
| 1 | Ownership tier | `Author` 2, `Inconclusive` 1, `Not Author` 0 |
| 2 | Mean must-have job-fit level | Null or omitted requirement counts 0; denominator is every must-have JD requirement |
| 3 | Mean of the three skill levels | Null counts 0; denominator is the three fixed skill areas |
| 4 | Mean nice-to-have job-fit level | Null or omitted requirement counts 0; denominator is every nice-to-have JD requirement |
| 5 | Share of repo projects with verdict `Author` | Ratio over repo-linked projects, not a count |
| 6 | Candidate ID | Ascending string order |

- Defensive reads turn an unbacked skill or job-fit level into null and an unbacked non-`Inconclusive` project or overall verdict into `Inconclusive`. A malformed report receives the lowest key but remains in the ranking.
- Duplicate job-fit entries cannot inflate a mean: the first matched entry for a JD requirement wins. Omitted requirements remain in the denominator and count as null, so dropping entries cannot improve a candidate's mean.
- `Inconclusive` is never treated as `Not Author`; its ownership tier 1 outranks tier 0. The one-line deterministic reason names the project or projects where uncertainty matters, then reports the must-have fit, skills, optional nice-to-have fit, and author share.
- No free-text field enters the key. Project count does not count: only means and ratios do. This avoids direct rewards for fluency, verbosity, or listing more projects.

## 8. Model and quantization budget

### 8.1 Choice

| Item | Value |
| --- | --- |
| Primary | `Qwen/Qwen3-8B-GGUF`, revision `7c41481f57cb95916b40956ab2f0b139b296d974`, file `Qwen3-8B-Q4_K_M.gguf`, 5,027,783,488 bytes = 4.68 GiB; SHA-256 and head/tail SHA-256 are in `models.lock` |
| Fallback | `Qwen/Qwen2.5-7B-Instruct-GGUF`, revision `bb5d59e06d9551d752d08b292a50eb208b07ab1f`, Q4_K_M split across `qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf` and `qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf` |
| Last resort | Template mode, no LLM |
| Runtime | `llama-cpp-python==0.4.9`; dynamic ggml/CUDA libraries load from the package `lib` directory before GPU detection; `n_gpu_layers=-1`, `flash_attn=False` for Turing `sm_75`, f16 KV |
| Context / decode | `n_ctx = 16384`, `n_batch = n_ubatch = 512`; greedy `temperature=0`, `top_k=1`, `top_p=1.0`, `repeat_penalty=1.0`, `seed=0` |
| Pinning | `requirements.lock` is a portable `==` snapshot with no `--hash=` lines, so one file works on Python 3.11 (Docker) and 3.13 (Kaggle); `models.lock` records repo revision, file size, hashes and runtime settings |

The runtime is implemented. The final real T4 run for `llama-cpp-python==0.4.9+cu130` and `Qwen3-8B-Q4_K_M.gguf` is recorded in `latency_report.md`/`.json`, generated 2026-12-04T12:39:11Z; all six smoke gates pass (measurements below). This is a measured T4 result, distinct from the CPU/template profiling and fake-model unit tests.

Before load, `interviewer/llm/runtime.py` checks the configured file size and SHA-256 over the first and last 1 MiB. The full SHA-256 is stored in `models.lock` but is not checked by default.

### 8.2 VRAM table

| Component | Arithmetic | Qwen3-8B | Fallback Qwen2.5-7B |
| --- | --- | --- | --- |
| Weights | file size | 4.68 GiB | 4.36 GiB |
| KV cache (f16, 16,384 tokens) | layers x kv_heads x head_dim x 2 bytes x 2 x tokens | 36 x 8 x 128 x 2 x 2 x 16,384 = 2.25 GiB | 28 x 4 x 128 x 2 x 2 x 16,384 = 0.875 GiB |
| Compute buffers | logits 512 x 151,936 x 4 B = 0.29 GiB, plus activations | 0.60 GiB | 0.60 GiB |
| CUDA context, cuBLAS | design estimate; not separately reported in `latency_report.md` | 0.40 GiB | 0.40 GiB |
| Total | sum | 7.93 GiB | 6.24 GiB |
| Headroom vs 13.5 GiB ceiling | 15.0 GiB x 0.9 - total | 5.57 GiB | 7.26 GiB |

Model memory plan: the 5.03 GB Q4_K_M weights are mmap'd once, with a 256 MiB prefix cache and a 16,384-token f16 KV cache (about 2.25 GiB on GPU); the process does not keep a full duplicate of the weights. The peak system RAM target is strictly below 10 GB. The T4 report records a peak process RSS of 5,170.6 MiB (about 5.05 GiB) and peak VRAM of 7,235.0 MiB (7.065 GiB) across the measured calls (`latency_report.md`).

### 8.3 Throughput assumptions

The final T4 report was generated 2026-12-04T12:39:11Z for 1x Tesla T4, Python 3.13, CUDA 13.0, `llama-cpp-python==0.4.9+cu130` and `Qwen3-8B-Q4_K_M.gguf`:

| Gate | Target | Observed | Result |
| --- | --- | --- | --- |
| `load_seconds` | <= 35 s | 2.239 s | Pass |
| `prefill_tokens_per_second` | >= 800 tok/s | 981.969 tok/s | Pass |
| `decode_tokens_per_second` | >= 25 tok/s | 27.874 tok/s | Pass |
| `peak_vram_gib` | <= 9.5 GiB | 7.065 GiB | Pass |
| `identical_greedy` | 1 | 1 | Pass |
| `prefix_reuse_ratio` | <= 0.5 | 0.013 | Pass |

The gate resets KV state and reseeds before each greedy call, disables Qwen thinking with `/no_think`, and requires both generated text and token IDs to match; a mismatch reports the first differing token and nearby fragments. Prefix reuse is measured explicitly as full `eval(prefix + suffix)` versus an untimed prefix eval followed by timed `eval(suffix)`. The gate compares next-token logits and withholds the ratio unless the incremental result is verified equivalent. `runtime.py` resets state and reseeds before each generation while retaining its 256 MiB cache. In the final T4 measurement, all six gates pass, including `identical_greedy=1` and `prefix_reuse_ratio=0.013`.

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

The implemented `scripts/t4_smoke_gate.py` uses a long static prefix to measure prefill and explicit prefix reuse, samples VRAM during the measured calls, and checks load time, decode throughput, deterministic greedy output and verified incremental logits. Mock output is labeled `measurement: false`; the real gate exits 3 if `llama` is unavailable. Latency arithmetic above remains a design budget, not a current T4 per-call measurement.

`os._exit(0)` is allowed only in the stdio loop in `copilot.py:main()` after stdin EOF. Class mode (`--class`) and notebook evaluation must return normally, so the harness can write its output files.

### 8.5 Decoding and prompt cache

- Greedy: `temperature=0`, `top_k=1`, `top_p=1.0`, `repeat_penalty=1.0`, `seed=0`; seed is applied before generation. `flash_attn=False` is the `sm_75` setting.
- Every call uses a JSON Schema grammar from `llm/schemas.py`. Free-text fields have `maxLength`. Enums are closed.
- Prompt order: static system prompt, rubric, dossier, then the per-call suffix. The suffix never changes the prefix bytes.
- Context allocation in an interview call: 4,096 static prefix + at most 2,400 new tokens + at most 192 output = 6,688 of 16,384 tokens. The largest `start` call (phase 6) uses 6,000 + 400 = 6,400 tokens.
- In-process memo: `sha256(model_sha + prompt_version + prompt + schema + caps)` maps to the parsed output.
- One model instance is reused per process/model path/settings; `LlamaRAMCache` is capped at 256 MiB. `start` calls `LLM.reset()` first, so an interview's state does not depend on the previous one in the same kernel.

M2 `start()` remains deterministic. M3 `record()` can call the grader; the model labels the answer only, while turn metadata, question selection, and belief updates remain deterministic. The prompt cache is runtime-owned and does not carry interview state between sessions.

## 9. Determinism and reproducibility

| Source of drift | Control |
| --- | --- |
| Session generation | M2 `start()` is deterministic; M3 `record()` uses the bounded grader; question selection and belief updates are deterministic |
| Runtime sampling | The available llama backend reads temperature, top-k, top-p, repeat penalty and seed from `models.lock`; M6 resets KV state and reseeds before each generation |
| Input order | Repositories, files, claims and reportable heuristics use declared sorting/order rules |
| Git source | Repository analysis reads committed `main` through read-only plumbing; candidate code is not executed |
| Missing or invalid evidence | Resolver drops invalid references and verification downgrades dependent statuses |
| M3 policy arithmetic | EIG is rounded to 6 decimals and uses the stable tuple tie-break; belief updates use the declared outcome and fairness gates |
| M4 report and rank | Verdict and levels are evidence-gated; report verification is last on the normal path; rank uses the registered lexicographic key and stable candidate-ID tie-break |

`harness repro` compares the current method replies with key order ignored. M4 report construction is deterministic from the recorded state, and repeated rank calls produce byte-identical output for the same JD and reports. The T4 smoke gate starts both greedy trials from reset, reseeded state and accepts prefix timing only after an incremental-versus-full logits check. M5 Docker offline protocol checks and the Kaggle notebook entry contract are present; cross-kernel reproducibility and full notebook execution on T4 remain unverified. The separate smoke-gate result is measured in section 8.3.

## 10. Failure handling and graceful degradation

| Failure | Detection | Behavior (reply stays schema-valid) |
| --- | --- | --- |
| No GPU or unavailable `llama_cpp` | Lazy import/load fails in background | One stderr fallback message on the unavailable-backend path; template backend; deterministic start continues |
| OOM at load | Exception in load thread | Try the alternate pinned model, then template mode; no `q8_0` KV retry is implemented |
| Model generation exceeds a deadline | Runtime checks the deadline before generation/load | M3 grader falls back to a deterministic template for that call |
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
| Instruction text in candidate answers, resume, build logs, repository files (README/comments included), and commit messages (subject/body) | Candidate-controlled source text | M3 scans and surfaces manipulation signals verbatim with resolvable source evidence; text remains quote-only and never becomes a model instruction. JD text is employer-controlled and is not flagged as candidate manipulation. |
| Label manipulation ("rate as Author") | Grader output | Closed-enum model labels are bounded by deterministic answer/template limits; project, area and target level are never taken from the model. |
| Fake quotes | Evidence-bearing reply content | `find_quote` and `EvidenceStore` resolve quotes/spans against raw input or committed source; invalid evidence is dropped |
| Code execution | Repo hooks, build scripts, git config | No checkout, no build, no import of candidate code; hooks and fsmonitor disabled |
| Resource exhaustion | Huge repos or files | File and size caps, per-call git timeout, AST caps |
| Data exfiltration | Network | `--network none`; no network code paths |
| Unfair questions | Question text | Templates only reference project and JD facts; a lint test rejects personal and protected-attribute terms |

## 12. Test and evidence strategy

"Protocol clean" means harness exit 0, zero problems, zero warnings, and `harness repro` exit 0; it is a protocol gate, not a truth or fairness result. With the exact tree-sitter versions from `requirements.lock` in a temporary venv, `INTERVIEWER_LLM_BACKEND=template python -m unittest discover -s tests/unit -p 'test_*.py'` passed all 348 tests; the focused `test_m4_*.py` suite passed 58/58. The host system Python initially lacked those pinned parser packages. On the CPU/template path, the 12-run matrix (candidates 01–06, both `copilot` and `ai_only`, `tests/scripts/ten_questions.json`, and `ranking/job_description.md`) passed 12/12 with zero warnings/problems; all 12 repro comparisons exited 0, and all 36 generated validation reports (12 matrix runs plus both legs of each repro) had zero warnings/problems. Historical pre-8b M5 result: Candidate 03 was `Author`; the other five were `Inconclusive`, with no false `Not Author` in either mode. The milestone harness-check evidence is 34/34 exit 0. Rank twice produced byte-identical output. A 10-turn interview measured 24,468 kB peak RSS; rank measured 23,052 kB peak RSS (about 24 MiB and 22 MiB). These are template-mode CPU measurements, not GGUF/T4 measurements. The CPU-only verification host did not execute the llama/GPU path; a separate final T4 smoke-gate measurement is recorded in section 8.3 and passes all six gates.

### M5 delivery and measured evidence

- **Hardening:** `tests/red_team/` has 45 tests covering repository injection in Python, JavaScript, Java and C++; answer injection; fairness pairs; edge cases; generic-cheater versus deep-author behavior; and determinism. Within these synthetic fixtures, injected text does not promote verdicts, flagged spans retain resolving evidence, nervous/fluent and swapped-name/college/location pairs retain matching report verdicts and levels, zero/empty/unlinked/failed-build cases stay conservative, and repeated repro/rank outputs are identical. These checks demonstrate the listed cases, not general security or fairness.
- **Combined tests:** 348 unit + 45 red-team + 29 bonus-sourcing tests = 422 tests; the reported M5 run passed all 422 with zero warnings. These are CPU/template checks.
- **Docker:** Root `Dockerfile` pins base-image digests, Python and transitive packages, uses the prebuilt `llama-cpp-python==0.4.9+cu124` cp311 wheel, and bakes in the GGUF after checking the exact size and full SHA-256 from `models.lock`. The image build took 261.58 s and produced 6,233,485,178 bytes (5.81 GiB). Offline `harness run`, `repro`, and `check`, plus direct stdio runs with `--network none`, succeeded. This proves packaging and offline protocol behavior; no GPU offload was exercised on this host.
- **Kaggle notebook:** `submission_kaggle.ipynb` setup pins its dependencies and the `llama-cpp-python==0.4.9+cu130` cp313 wheel, downloads and verifies the locked GGUF, and its final cell is exactly `from harness import run` followed by `run(AIInterviewerCopilot())`. This entry contract is present; a T4 notebook execution is not verified here.
- **Profiler:** The CPU/template profile recorded candidate_01 at 42 calls in 0.632 s total (`start` 0.335 s), candidate_02 at 0.594 s, rank at 0.004 s, and process peak RSS at 26.8 MiB; these are CPU-only figures, not T4 measurements. The final T4 run is separately recorded in `latency_report.md`/`.json`: peak RAM 5,170.6 MiB and peak VRAM 7,235.0 MiB, with all six smoke gates passing.
- **Optional sourcing:** `bonus/sourcing/` is isolated from the core interviewer. Its deterministic JD vagueness gate can refuse with a reason; it extracts must-have/good-to-have requirements with verbatim JD quotes, provides a bounded public GitHub REST client and offline fixture client, verifies evidence locators, and exposes a CLI. Its 29 tests include isolation, offline determinism, refusal, rate-limit and verification behavior. This is a screening aid, not a hiring decision.

| M5 choice | Implemented | Rejected alternative 1 | Rejected alternative 2 | Tested failure mode / limit |
| --- | --- | --- | --- | --- |
| Hardening evidence | Synthetic adversarial repo/answer inputs and paired fairness, edge and determinism tests | Rely only on ordinary unit tests | Treat one end-to-end score as proof of security/fairness | The 45-case suite passes for its fixtures; it cannot prove resilience to novel attacks or population-wide fairness |
| Delivery | Pinned Docker image plus a Kaggle notebook entry point | Download model/dependencies at every run | Ship only one of Docker or notebook | Offline Docker protocol checks pass; notebook final-cell contract is present; the separate T4 smoke gate passes, but full notebook execution remains unverified |
| Performance reporting | Label CPU/template timings separately from the final measured T4 report | Extrapolate T4 throughput from CPU timings | Hide a gate failure or report unavailable VRAM as zero | Missing `llama_cpp` produces exit 3 and no measurement; the separate final T4 report records observed VRAM and passes all smoke gates |
| Bonus sourcing | Optional isolated module with offline fixture and bounded GitHub API | Import it into the core interview protocol | Require live network access for every sourcing test | 29 offline tests cover isolation and rate-limit handling; public metadata matches are not qualification proof |

### M6 evidence and measurement boundary

The reported candidate sample moved `candidate_01` from 3/8 to 8/8 verified claims and the overall set from 9/48 to 33/48, with none contradicted. Its SQL and relational-database job-fit rows now remain null without evidence; a genuine `sqlite3` anchor still supports level 2 for `candidate_03`. The one-project report sample shrank from 101 heuristic rows to 18 while retaining `constant_value()` access to non-report constants. These are the M6 reported sample outcomes, not a population-level accuracy claim. Fake-model tests exercise gate decision logic; the final live T4 result is recorded in section 8.3.

### M6b bug fixes and verification

| Fix and design rule | Evidence or verification rule | Rejected alternatives | Tested failure mode and limit |
| --- | --- | --- | --- |
| **T4 prefix reuse:** compare greedy next-token argmax IDs, not exact fp16 logits. | Matching next-token IDs permit realistic logit drift. A mismatch, missing logits, or all-zero row withholds the ratio. | Require raw-logit equality; report a ratio from timing alone. | Fake-model tests cover drift and rejected rows; the final T4 run passes with prefix reuse ratio `0.013` (section 8.3). |
| **Grader feedback:** use a deterministic, evidence-grounded rationale when the span gate credits zero key points or the model rationale names uncredited answer-key tokens. | Feedback must agree with the verified score and credited keys. | Trust unsupported model rationale; allow feedback to overstate the score. | Tests cover zero-credit and uncredited-key cases. |
| **Commit questions:** rank commits by core-code impact, demote demo/docs/packaging/config-only commits, and remove doc/config filenames from answer keys. | The question and its answer key must point to relevant core changes. | Use the newest commit only; treat documentation/config paths as code proof. | Tests cover commit ranking and answer-key filtering. |
| **Sentence clamp:** keep only complete sentences and use a deterministic fallback when no complete sentence fits. | Feedback ends at a real sentence boundary. | Cut at a character limit; append a period to a fragment. | Tests cover partial sentences and fallback behavior. |
| **Notes wording:** label code-backed claims awaiting a verbal explanation as `Code-verified, awaiting candidate explanation: ...`. | Code evidence remains distinct from the candidate's verbal explanation. | Label the claim unverified; present code evidence as a verbal explanation. | Tests cover notes before and after an answer. |
| **Inconclusive evidence:** attach resolvable answer, code, commit, or resume evidence to overall and per-project `Inconclusive` verdicts. | `evidence_verifier.py` must resolve the cited evidence and show why the verdict remains inconclusive. | Emit an evidence-free verdict; cite unresolved evidence. | Verified through `evidence_verifier.py` for overall and per-project cases. |
| **Linux job fit:** require real Linux/POSIX/shell/syscall/systemd/system-path/Dockerfile signals. | A Linux verdict needs a recognized Linux-specific anchor. | Infer Linux from generic file writes; accept a generic filename as proof. | Tests cover Linux anchors and reject generic file-write code. |

The M6b checks passed 484 unit tests plus 86 subtests, 95 red-team tests, and 29 bonus-sourcing tests. The 12-run harness matrix passed 12/12 with exit 0 and zero problems or warnings. Repro was identical in both modes, rank was deterministic, and harness check passed 22/22. These CPU/template and fake-model checks are separate from the final T4 measurement in section 8.3.

| Milestone | Tests | Harness evidence |
| --- | --- | --- |
| M2 | Forensic unit tests: sanitizer offsets, quote finder, Git plumbing, AST per language, claim checks, evidence verification, loader fallback and gate behavior; fixtures for failed build and `repo: null` | Fresh zero-turn runs for candidates 01–06: exit 0, zero problems/warnings/latency violations; start 0.182–0.304 s. |
| M3 | Historical: 290 unittest tests and 128 pytest `tests/unit/test_m3_*.py` tests passed, covering EIG/tie-break/stop rules, grader bounds, fairness, injection notes, questions and empty answers | Historical M3 matrix 12/12, repro identical in both modes, max call latency 0.371 s (`start`), and 14/14 harness checks passed. The 10-turn interview used 23.8 MiB and rank 22.9 MB in template mode; final T4 smoke-gate results are recorded in section 8.3. |
| M4 | 348 unit tests pass, including 58 report/rank tests. Ordered verdict ladder, evidence gates, registry rows, duplicate/omitted job-fit behavior, and defensive rank reads are covered. The six-candidate template sample has no false `Not Author` (candidate 03 is `Author`; the rest are `Inconclusive`); rank permutation, prose-length and repeated-call tests pass. | CPU/template matrix and repro: 12/12 each exit 0 with zero warnings/problems; the milestone harness-check result is 34/34 exit 0. Rank twice is byte-identical. Peak RSS: about 24 MiB for a 10-turn interview and 22 MiB for rank. The final T4 measurement is reported separately in section 8.3. |
| M5 | 45 `tests/red_team/` cases cover injection, fairness pairs, edge cases, cheater-vs-author and determinism; combined 422 tests pass with zero warnings, including 29 isolated sourcing tests. The tests are CPU/template checks. | Docker build: 261.58 s; 6,233,485,178 bytes (5.81 GiB); offline `run`, `repro`, `check` and direct `--network none` stdio checks pass. The CPU/template profiler recorded candidate_01 42 calls / 0.632 s (`start` 0.335 s), candidate_02 0.594 s, rank 0.004 s, and peak RSS 26.8 MiB. The final separate T4 report records measured RAM/VRAM and all six passing gates. |
| M6 | Regression coverage added for requirement-specific job fit, guarded claim upgrades, ranked core files, verbatim answer quotes, feedback/follow-ups, compact heuristics and deterministic T4 gate behavior. | Reported sample: claim verification 9/48 → 33/48 overall and candidate_01 3/8 → 8/8, with no contradictions; candidate_01 SQL/relational levels null and candidate_03 SQLite level 2. One-project heuristic output: 101 → 18 rows. Fake-model tests cover gate logic; the final T4 result is in section 8.3. |
| M6b | 484 unit tests plus 86 subtests, 95 red-team tests, and 29 bonus-sourcing tests cover the seven fixes. | Harness run matrix 12/12 exit 0 with zero problems/warnings; repro identical in both modes; rank deterministic; harness check 22/22. Fake-model tests cover prefix-reuse behavior, and the separate final T4 report passes the gate. |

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
| JD relevance | Detector coverage plus deterministic BM25 (`k1=1.2`, `b=0.75`) and resume-order tie-break | Embedding or LLM ranking | Pure keyword overlap only | BM25 is deterministic and requires no extra model; embeddings add dependencies and less auditable ranking |
| Output validity | JSON Schema grammar at decode time | Parse and retry | Free text with regex | Retries cost time with no contract for retries |
| Rank key | Ownership tier, must-have mean, three-skill mean, nice-to-have mean, Author-project share, candidate ID ascending | Weighted sum | LLM comparison | The tuple makes priority auditable; each earlier component decides first, and no free text enters the score. Repeated ranking is byte-identical. |
| Verdict ladder | Chow's asymmetric losses derive strict bounds `p < 0.1` for Not Author and `p > 2/3` for Author; 8b adds a calibrated answer-channel route with resolving evidence | Posterior threshold alone | Force binary when evidence is missing | One weak answer remains insufficient; only the declared repeated-bluff/injection pattern can move the posterior. The template sweep has zero false acceptance at the default matrix but 0.5 at ratio 20, so evidence gates remain mandatory; synthetic results do not establish general calibration. |
| Calibration | Retain declared LLR priors without tuning on the six sample candidates | Fit LLRs to those six candidates | Replace the auditable rules with an unvalidated learned classifier | Avoid tuning on the same small sample used to inspect outcomes; broader labeled data is needed. |
| Rank evidence and missing requirements | Unbacked levels become null; omitted JD requirements count as zero; first duplicate job-fit entry wins | Exclude nulls from means | Score every duplicate entry | This prevents unsupported values, omitted requirements, or duplicated rows from inflating rank; M4 tests exercise the defensive reads. |
| Resume source | `resume.txt` only | Parse `resume.pdf` | Both, merged | Quotes resolve against the text file; PDF parsing adds risk and a dependency |
| M6 job-fit proof | One shared rule table gates both question attachment and scoring on requirement-specific answer/code evidence | Trust requirement type or template link alone | Treat any code anchor as proof | Unsupported SQL/relational rows stay null for candidate_01; the `sqlite3` project still earns level 2 |
| M6 claim checks | Deterministic deep checks plus one bounded model upgrade whose quote/span must resolve on `main` | Let the model decide claim status | Keep only shallow count/import checks | Candidate_01 moves 3/8 → 8/8 verified; overall 9/48 → 33/48, with no contradicted claims; invalid spans cannot upgrade |
| M6 question ordering | Rank core files by import/call-graph centrality, branch density and Git churn, then demote demos, examples, tests and docs | Alphabetical file order | Rank by file size or README prominence | Core candidate_01 questions target store/CLI rather than `demo.py`; ranking remains deterministic |
| M6 answer and feedback evidence | Strip boilerplate from keys and require a verbatim `answer_quote`; sentence-close feedback and anchor every non-passing follow-up | Bare substring matches | Let model-only matches add credit | Placeholder answer yields zero key points; follow-up names the anchored path and line range |
| M6 report compactness | Emit decision-bearing heuristics while keeping formatting/cap constants available through `constant_value()` | Emit every registry constant | Remove constants from the registry | One-project sample shrinks from 101 to 18 rows without losing constant lookup |
| M6 T4 determinism | Reset and reseed each greedy call, disable thinking, compare text/tokens, and verify incremental prefix logits before reporting a ratio | Repeat calls with inherited KV state | Accept a timing ratio without output-equivalence proof | Fake-model tests cover mismatches and withheld ratios; final T4 measurement passes greedy identity and prefix reuse (section 8.3) |

### 13.2 Open questions (with recommended default)

| ID | Question | Recommended default |
| --- | --- | --- |
| Q1 | What acceptance criteria govern the optional bonus sourcing aid? | Keep the implemented JD gate, quoted requirement extraction, offline fixtures and bounded GitHub client isolated until any external acceptance criteria require a change |
| Q2 | A repo that links to no resume project: list it as an extra project or omit it? | List it as an extra project named after the repo |
| Q3 | Is zero warnings a hard gate, or is exit 0 enough? | Zero warnings is a hard gate |
| Q4 | Can GPU offload and post-fix T4 determinism/cache behavior be claimed as verified? | Yes for the measured setup: the final T4 report confirms CUDA GPU offload and all six smoke gates pass, including `identical_greedy=1` and `prefix_reuse_ratio=0.013` (section 8.3). This does not claim population-level model quality or notebook-wide reliability. |
| Q5 | Should overall `Author` need every discussed repo project to be `Author`? | No: one `Author` project and no `Not Author` project is enough; per-project verdicts carry the detail |
| Q6 | Candidate answers in languages other than English? | Prompts in English; the model handles other languages; no translation step |

## 14. Milestone 7: research upgrades

### 14.1 R1: code-surprisal probes

**Problem.** The ordinary question bank can ask about prominent symbols, but may miss a small, unusual branch or a specific committed change. R1 ranks core source spans, then adds anchored questions about unusual code, small counterfactual mutations, and the blamed commit.

**Scoring.** Structural mode strips comments and string literals, considers function/method/class spans outside demoted paths, and computes `round((1.0 × identifier_rarity + construct_weight) / ln(1 + max(1, n)), 6)`, where `n` is the number of informative identifier tokens. Identifier rarity is the sum over unique identifiers of `-log2(count / n)`, or of the supplied corpus IDF for an identifier present in that map. Construct weight adds `0.5 × nested conditional depth`, `1.5 × broad/bare handlers`, `1.0 × while-true loops`, `1.0 × retry/sleep calls`, `0.5 × bitwise operators`, `1.0 × regex constructs`, `0.4 × magic numbers`, `0.75 × early loop returns`, and `0.6 × nested-loop breaks/continues`; a named span adds `0.25`. This is a deterministic proxy for rarity, not a measure of correctness or difficulty.

Llama mode reuses the already loaded local model. For token `t_i` after prefix `t_0 … t_(i-1)`, it computes `s_i = min(30, max(0, -ln P(t_i | t_0 … t_(i-1))))` from a stable softmax over next-token logits, rounds each token value to six decimals, and ranks the span by the mean. Probabilities at or below `1e-30` cap at `30`. The start pass ranks at most `6` spans per repository; the scoring budget is `min(25 seconds, 30 seconds)`. Any missing model method, model error, or expired budget leaves the structural score in place. Template mode never loads or calls the model.

For mutation probes, a fixed ordered list selects the first present whole-token substitution: `<=→<`, `>=→>`, `==→!=`, `!=→==`, `<→<=`, `>→>=`, `␠and␠→␠or␠`, `␠or␠→␠and␠`, `True→False`, `not␠→(removed)`, `+ 1→+ 2`, `- 1→- 2`, `0→1`, `1→2`, `return True→return False`, or `continue→pass`. Alphanumeric/underscore boundaries prevent `0` matching inside `10` or an identifier. The earlier `True→False` rule takes precedence over the later `return True→return False` rule when both text fragments are present. If no substitution exists, the question asks for the exact behavior of the anchored line. At most the top `2` eligible spans produce surprisal/mutation pairs; one `commit_probe` is then built from the first span whose midpoint blame resolves to a committed `main` commit. Questions and anchors come from deterministic Python and hardened Git plumbing (`patch` and inclusive `blame_range`); unresolved evidence is skipped.

**Trade-off and boundaries.** This prefers explainable rarity and fixed counterfactuals over a complexity metric or unconstrained model-generated questions; the rejected alternatives are a complexity-only ranking and free-form LLM question generation. Structural scoring is deterministic CPU work. Only optional local-model token scoring needs GPU resources; it is bounded and degrades to structure-only. A rare identifier, heuristic construct, or token mutation can be ordinary, harmless, or misleading, so no score itself earns authorship credit. Tests cover deterministic/comment-and-string-insensitive scoring, skipped paths, hand-computable fake logits and caps, model failure, whole-token mutation, fallback wording, and resolved question anchors.

### 14.2 R2: de-stylised proposition grading

**Problem.** Word count and phrase matches can reward polished or nervous wording instead of technical content, and a model label alone does not show where a claim came from. R2 counts words after style removal and emits provenance-backed technical propositions; propositions do not bypass the existing deterministic answer-key span gate.

`destylize` normalizes whitespace and case for canonical text, removes the registered filler/hedge/persuasion phrases, and splits the raw answer at sentence boundaries. It splits again at semicolons, commas, and `and`/`but`/`so` only when both resulting sides contain at least `3` technical tokens. A proposition stores its canonical text, kind (`claim`, `design`, `debugging`, or `evolution`), distinct lower-case technical tokens, and an `answer_quote` from the raw clause. The quote is whitespace-normalized and capped at `40` words. `gate_propositions` retains it only if the non-empty quote is a literal substring of the whitespace-normalized full answer and canonical text is non-empty. In parallel, `technical_words` counts normalized words after filler and meta-frame removal; level `1` needs `8` words, level `2` needs at least `2` matched key points, level `3` needs `3` matched points and `40` words, and level `4` needs `4` matched points and `60` words. The result is capped at target level plus one.

The existing answer-key span gate still owns key credit: a key needs an answer quote, and an occurrence inside a meta/question frame earns credit only if that same clause also has at least `2` concrete technical tokens beyond the key and frame vocabulary. For evolution/debugging propositions, a reachable anchored commit patch is tokenized; at least `1` shared technical token sets `commit_supported=true`. No reachable patch produces `null`. A reachable patch with no overlap sets `commit_supported=false` and `verified=false`, and that proposition is dropped. Other propositions retain `commit_supported=null` and `verified=true`. This gate never changes consistency to `contradicts_code`; it can remove unsupported proposition evidence but cannot invent a contradiction.

**Trade-off and boundaries.** Canonical claims are scored after style removal but preserve raw quotes for evidence, preferring deterministic span checks over model-only credit or raw word-count scoring. The rejected alternatives are trusting an LLM to add key points and using untouched prose length as technical evidence. Rule-based clause boundaries and stopwords can miss valid claims or split awkwardly; a quote is evidence of what was said, not proof that it is true. Template grading is CPU/deterministic; commit verification uses local Git only. Tests target filler removal, style invariance, tampered/non-verbatim quotes, meta-frame echo, long-answer thresholds, and unsupported commit claims.

### 14.3 R3: three-way belief, active falsification, and value of information

**Problem.** A scalar author/not-author probability cannot explain whether a non-author-like result fits a reader who studied the code or an AI-assisted author who may know it less well. R3 retains the existing authorship log-odds and splits the remaining probability between `H_READER` and `H_AI_ASSIST`.

Let `z` be the project authorship log-odds and let `(q_R, q_AI)` be normalized non-author shares. The report posterior is `P = (p_A, p_R, p_AI) = (sigmoid(z), (1-sigmoid(z))q_R, (1-sigmoid(z))q_AI)`. Both shares start at `0.5`. For affirmative outcome `y`, the split updates as `q'_j = q_j L_j(y) / Σ_{k∈{R,AI}} q_k L_k(y)`, for `j∈{R,AI}`. A contradiction or contradicted commitment uses the `fail` column; empty/non-affirmative answers do not move this split. The author component keeps its legacy gated update, `z' = z + Δ` and `p'_A = sigmoid(z')`; the final posterior is `P' = (p'_A, (1-p'_A)q'_R, (1-p'_A)q'_AI)`. The three report rows expose `p_h_author`, `p_h_reader`, and `p_h_ai_assist`.

| Hypothesis | Ordinary `(pass, partial, fail)` | Quirk `(pass, partial, fail)` |
| --- | --- | --- |
| `H_AUTHOR` | `(0.80, 0.15, 0.05)` | `(0.80, 0.15, 0.05)` |
| `H_READER` | `(0.45, 0.35, 0.20)` | `(0.15, 0.35, 0.50)` |
| `H_AI_ASSIST` | `(0.55, 0.30, 0.15)` | `(0.10, 0.25, 0.65)` |

These likelihoods and the equal non-author priors are registered in `heuristics.py`. EIG for prior `p` and outcome likelihood columns `L` is `IG = H(p) - Σ_y P(y) H(p(·|y))` bits, with `P(y)=Σ_i p_i L_i(y)` and `p_i(y)=p_i L_i(y)/P(y)`. The selected score is `round(1.0 × IG_authorship + 0.7 × IG_level + 0.5 × IG_jobfit, 6)`. Level information uses the five-level (0–4) prior, initialized uniformly at `0.2` per level, and registered A/B/C pass/partial/fail rows `(0.60, 0.30, 0.10)`, `(0.25, 0.45, 0.30)`, and `(0.05, 0.25, 0.70)`; job-fit information uses the uniform `(1/3, 1/3, 1/3)` prior over not-discussed/discussed/covered and averages the same state likelihoods over the candidate's linked requirements. Ordinary authorship EIG uses the author likelihood and the registered non-author row `(0.34, 0.30, 0.36)` for both non-author columns, reproducing the existing two-way score. For a quirk candidate only, the policy adds `max(0, IG_3way_quirk - IG_2way_quirk)`. The three-way term uses the actual quirk rows above; the two-way comparison replaces reader and AI-assist rows by their current-share-weighted mixture in both non-author columns. This chain-rule correction adds only the information that distinguishes the two non-author hypotheses.

Commitment probes revisit earlier design/evolution propositions. The log keeps at most `8` per project; a later proposition must share at least `2` technical tokens and contain a registered negation to be marked contradictory. For `ai_only`, value-of-information stopping is checked after at least `4` questions: every repository must already be strictly outside the Chow `0.1`/`2/3` band (with registered `0.0` flip margin), and every eligible remaining repository question is tested under pass/partial/fail. If no outcome changes any project's author/not-author label, and at least one such candidate was evaluated, the interview can stop. An inconclusive project or an outcome that could flip a label prevents this stop; the existing EIG/level/empty-bank stop rules remain separate.

**Trade-off and boundaries.** This adds an interpretable reader-versus-AI-assist split and targeted questions while feeding the cost-sensitive Chow rule and deterministic evidence gates. The rejected alternatives are keeping a single non-author bucket and asking a fixed sequence regardless of whether another answer could change a verdict. The likelihoods are declared heuristics, not fitted probabilities; a quirk failure cannot identify AI use or prove non-authorship. Python performs all updates and stop checks. Tests cover ordinary/quirk Bayes updates, commitment contradiction and bounds, EIG ranking/correction, and the all-outcomes label-flip stop rule.

### 14.4 Measured evidence and failure boundary

M7 software-verification evidence remains the template/CPU test suite and harness checks run for that milestone; template mode verifies structural fallback and deterministic grading/policy behavior, while fake-logit tests verify token-surprisal arithmetic without loading `llama_cpp`. The separate final T4 report records GPU latency and memory and passes all six smoke gates (section 8.3); it does not measure whether structural rarity predicts authorship, whether likelihoods are calibrated, or population-level model quality. Keep measured counts and timings tied to the actual run output; do not infer them from registered limits.
