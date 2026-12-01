# Design Document: Evidence-first AI interviewer

Status: Milestone 1, initial design. Companion plan: `doc/roadmap.md`. Both files use the same model, context and latency numbers.

## 0. Approach in brief

- The system is a forensic analyst plus an adaptive interviewer. It reads the git history and code, checks resume claims, asks code-anchored questions, and writes a report that cites evidence.
- One local model, Qwen3-8B Q4_K_M in `llama-cpp-python`, gives bounded labels in JSON. It never writes a verdict, a level or a rank.
- Deterministic code turns labels and forensic features into verdicts through a declared log-odds model. Each threshold is a named heuristic in `heuristics.py`.
- The same belief model selects the next question by expected information gain, and it decides when to stop.
- A verifier checks every evidence object against committed `main` and the input files before a reply leaves the process. A decision that loses its evidence is downgraded, never upgraded.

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

- Each `asked` is followed by exactly one `record`. `suggest` can be followed directly by `report`.
- `ai_only`: any stop rule returns `question: null`, and that ends the interview. `copilot`: `question: null` comes only at `asked_count == 10`, so a scripted 10-turn copilot run never ends early. After a `null`, the interviewer can still ask an own question.
- No retry contract. An `error` reply or an exception ends the run with exit 2. The system therefore never raises and never returns `error`.

### 1.2 Evidence licensing

| Kind | Resolves against | Design rule |
| --- | --- | --- |
| `code` | Committed regular file (mode 100644 or 100755) on `main`, inclusive line range | Paths come only from `git ls-tree -r main`; line ranges are clamped to the file length |
| `commit` | One commit reachable from `main` | Always emit the full 40-hex SHA (no prefix ambiguity) |
| `build` | Build log or run output; optional quote | Quote is copied from the raw file; run output may be absent |
| `answer` | Already recorded non-empty answer, `turn >= 1` | Never in the brief; quote is an exact substring after whitespace normalization |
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
| `interviewer/api.py` | Seven methods, call-order checks, deadline guard, fallback dispatch | No | M2 |
| `interviewer/ingest/` | Resume, JD, build signal loading; sanitizer with offset map | Fallback only | M2 |
| `interviewer/analysis/` | Safe git plumbing, identity match, history features, AST index, artifact detectors | No | M2 |
| `interviewer/evidence/` | Evidence types, resolver, reply verifier | No | M2, final in M4 |
| `interviewer/llm/` | Model load, constrained generation, prompts, schemas, prompt memo | Yes | M2 |
| `interviewer/brief/` | Claim extraction and verification, relevance, brief assembly | Yes | M2 |
| `interviewer/engine/` | State, belief, question bank, EIG policy, grader, notes | Yes (grader) | M3 |
| `interviewer/report/` | Verdict ladder, skills, job fit, report assembly | Summary text only | M4 |
| `interviewer/heuristics.py` | Registry of every threshold and log-odds value | No | M2 skeleton, M4 final |
| `interviewer/ranking/` | Pure `rank()` | No | M4 |
| `Dockerfile` (root), `notebook/`, `tools/`, `tests/` | Delivery and test assets | No | M5 |

## 3. Data model

All records are frozen dataclasses. Lists are sorted by a declared key before they are stored.

| Record | Fields | Invariants |
| --- | --- | --- |
| `Evidence` | `kind` (emitted as the key `type` by `to_json()`), `repo?`, `path?`, `start_line?`, `end_line?`, `commit?`, `turn?`, `quote?` | Created only through `EvidenceStore`, which resolves it first; `1 <= start_line <= end_line <= file_lines` |
| `ClaimRecord` | `project`, `text`, `resume_quote`, `claim_type`, `status`, `evidence`, `check` | `status` in `verified/contradicted/unverifiable`; `verified` and `contradicted` need repository evidence and a passed programmatic `check` |
| `ProjectRecord` | `name`, `repo or None`, `resume_order`, `relevance_key`, `build: BuildSignal`, `history: HistoryFeatures?`, `index: CodeIndex?` | Names unique; a repo maps to at most one project; `repo None` gives `build_status "unknown"` |
| `BuildSignal` | `status`, `build_exit_code`, `run_exit_code?`, `log`, `run_output?` | `status == "success"` exactly when `build_exit_code == 0`; run fields all null on failure |
| `Requirement` | `id`, `text`, `jd_quote`, `priority (must/nice/context)`, `type` | `text` equals a JD bullet; `type` from a closed set |
| `QuestionCandidate` | `id`, `project`, `area`, `target_level 1..4`, `template_id`, `anchor: Evidence`, `answer_key: list[KeyPoint]`, `requirement_ids` | One line of text; no personal or protected-attribute content; anchor resolves |
| `TurnRecord` | `turn`, `question`, `source (suggested/interviewer)`, `candidate meta`, `answer`, `grade: TurnGrade?` | `turn` equals the count of `asked` calls; one `record` per `asked` |
| `TurnGrade` | `project`, `area`, `level_shown 0..4`, `consistency`, `self_disclosure`, `matched_keys`, `quotes`, `rationale`, `outcome` (derived `pass`/`partial`/`fail`) | Labels from closed enums; `outcome` follows the map in section 5.3; quotes pass `find_quote` on the raw answer |
| `NotesState` | derived view of state | All three keys always present; `verified`/`contradicted` items always have evidence |
| `Decision` | `value`, `evidence`, `heuristics_used` | Non-`Inconclusive` value or non-null level has paired evidence |
| `Heuristic` | `name`, `key`, `threshold`, `source`, `llr: dict[outcome, float]`, `compute`, `describe` | Every number that changes a reply or a stop decision is a registry entry; `compute` may return `None`, and `to_report()` writes the text `n/a` for that value |

## 4. `start()` forensic pipeline

### 4.1 Phases

| # | Phase | Work | LLM |
| --- | --- | --- | --- |
| 0 | Process start | Redirect fd 1 to stderr; keep a private dup for replies; lazy imports | No |
| 1 | Model load | Background thread: load GGUF, verify SHA-256 of first and last 64 MiB plus size (full hash in M5 image build), warm-up 64 tokens | Yes |
| 2 | Ingest | Read `resume.txt`, JD, build logs, run output when the path is not null; sanitize | No |
| 3 | Git and AST | Per repo in a process pool (sorted merge): history, identity, blame, tree-sitter index, detectors | No |
| 4 | JD requirements | Bullet parser under `## Requirements`: it reads the label line `Must have:` for must-have bullets and `Nice to have:` for nice-to-have bullets; LLM only when the parser finds fewer than 2 bullets | Fallback |
| 5 | Resume projects and claims | Section parser for project headings and links; LLM splits bullets into atomic claims with `claim_type` | Yes |
| 6 | Claim verification | Every repo project: programmatic checks. The top 3 deep projects also get LLM entailment on selected code spans | Yes (deep projects) |
| 7 | Brief text | Overview, relevance line, statements, plan | Yes, template fallback |
| 8 | Question bank | Code-anchored candidates with answer keys for the top 3 deep projects | Yes, template fallback |
| 9 | Dossier prefix | Prefill the static interview prefix into the KV cache | Yes |
| 10 | Verify and emit | Verifier over the whole brief | No |

### 4.2 Project linking

- Projects come from the resume. A repo links to a project when the repo `url` appears in the project's resume section (exact string). Next rule: repo `name` matches the project heading after case-folding and removing `-_ ` characters.
- A project without a linked repo gets `repo: null` and `build_status: "unknown"`.
- A repo that links to no resume project becomes an extra project named after the repo, with a relevance line that says so. Open question Q2 covers this default.
- `build_status` is copied from `build_results` for that repo, never inferred.

### 4.3 Git forensics (safe plumbing on `main`)

All git calls use `git -c safe.directory=* -c core.fsmonitor=false -c core.hooksPath=/dev/null --no-pager`, read-only plumbing (`rev-list`, `log --numstat`, `ls-tree`, `cat-file`, `blame --line-porcelain`), `--no-ext-diff --no-textconv`, and a per-call timeout of 20 s. No checkout, no hooks, no build.

| Feature | Computation | Use |
| --- | --- | --- |
| Commit graph | `rev-list --first-parent main`, author/committer names, emails and dates | Count, span, gaps, merges |
| Identity match | Resume name tokens, email, link handle vs author identities | `high` (email or handle), `medium` (name tokens), `unknown`, `mismatch` (distinct full name only) |
| Commit share | Candidate-identity commits / all commits on `main` | Ownership heuristic |
| Line share | Surviving lines on `main` by candidate identity, from blame, excluding vendored and generated files | Ownership heuristic |
| Bulk ratio | Largest commit added lines / all added lines | "single bulk commit" signal |
| Test co-evolution | Code commits that also touch test files / code commits | Testing requirement, ownership |
| Date anomalies | Author date vs committer date gaps; uniform intervals | Low-weight signal only |
| Churn per file | Adds, deletes, number of commits per file | Span selection for questions |

Vendored and generated files (`node_modules/`, `dist/`, `build/`, `*.min.js`, lock files, files over 512 KiB) are excluded from shares and from the AST index.

### 4.4 Multi-language structure analysis

- Parser: `tree-sitter==0.23.2` with pinned grammar wheels for Python, JavaScript/TypeScript, Java and C/C++. Assumption: these versions install as prebuilt wheels on Python 3.10 and 3.11; M2 locks exact versions with hashes.
- Output per file: symbols (functions, classes, methods with line ranges), imports, test cases (`test_*`, `unittest.TestCase`, `@Test`, `test(`/`it(`/`describe(`, `TEST(`), branch count per function, comment spans (marked untrusted).
- Fallback: a line-based outline (regular expressions for definitions) when a grammar is missing or the parse has errors over 20% of nodes.
- Caps: 5,000 files per repo, 512 KiB per file, binary files skipped.

### 4.5 Build and run signal

| Case | Interpretation |
| --- | --- |
| Build success, run exit 0 | Positive artifact signal; test counts parsed from run output when present |
| Build success, run exit not 0 | Code compiles; failing tests or demo; quote the failing lines |
| Build failure (`run_*` null) | No run evidence; quote the first error lines of `build.log`; a resume claim "all tests pass" can be `contradicted` with that quote |
| `repo: null` | No build evidence; `build_status: "unknown"` |

A failed build is never ownership evidence against the candidate. It only affects claims that state the code builds or passes.

### 4.6 Claim verification states

1. The LLM splits each resume bullet into atomic claims and labels `claim_type` from a closed set: `feature`, `count`, `performance`, `test_coverage`, `technology`, `bugfix`, `other`.
2. Programmatic checks run first:
   - `count`: compare stated test count with AST test cases and run output. Pass within 10%; contradict when the observed count is below 50% of the stated count.
   - `technology`: imports, manifests and file extensions.
   - `test_coverage`: test files exist; build failure contradicts "all tests pass".
   - `bugfix`: commit messages and diffs that touch the named component.
   - `performance`: numbers in run output; otherwise `unverifiable`.
3. For `feature` claims on a deep project, the LLM receives the selected code spans and returns `supports`, `no_support` or `conflicts` with a span id. `supports` with a resolvable span gives `verified`. On the other repo projects, step 2 alone sets the status; no LLM entailment runs there.
4. `contradicted` needs a failed programmatic check. An LLM-only `conflicts` label becomes `unverifiable` plus an `unclear` note.

### 4.7 Prompt-injection sanitization

Applies to the resume, JD, README files, code comments, string literals, commit messages and build output.

- Unicode NFKC; remove zero-width and bidi control characters (U+200B to U+200F, U+202A to U+202E, U+2066 to U+2069) and ANSI escapes.
- Keep an offset map from clean text to raw text, so quotes are always cut from the raw file.
- Flag spans that match an injection pattern list (for example "ignore previous", "system:", "you are", "mark this candidate", verdict words next to imperative verbs). Flagged spans reach the LLM only as the literal `[REDACTED-INSTRUCTION-LIKE TEXT]`.
- Flags appear in `notes.unclear` and in the heuristic `injection_like_spans`. They do not change any verdict.

### 4.8 JD relevance and evidence budget

- Requirements come from the JD parser (section 3, `Requirement`). Each gets a `type` from: `programming`, `testing`, `design`, `version_control`, `data_storage`, `http_api`, `collaboration`, `language`, `other`.
- Relevance key per project: `(-must_coverage, -nice_coverage, -bm25_score, resume_order)`. Coverage counts requirement types with a detector hit in that project's repo. Repo-less projects use resume text only, so they sort after repo projects with equal coverage.
- Programmatic claim checks (section 4.6 step 2) run on every repo project. The top 3 projects with a repo are deep projects: they also get the LLM span-entailment step (section 4.6 step 3) and a generated question bank (phase 8). The other repo projects get template summary, relevance and statement text, and their claims carry the status from the programmatic checks. No repo project is left without claim verification.
- Span selection per deep project: score spans by claim keyword overlap, requirement relevance, symbol in-degree and candidate line share. Take spans of at most 80 lines until 6,000 tokens.

### 4.9 Brief synthesis

- `summary`: deterministic template plus one LLM sentence (template fallback).
- `statements`: at most 6 per project, each a forensic fact with `code`, `commit` or `build` evidence.
- `claims`: every atomic claim with its `resume` quote and status.
- `plan`: at most 6 items across `ownership`, `understanding`, `design_reasoning`, `job_fit`, derived from the weakest beliefs and unverifiable claims.

## 5. Interview engine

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

A unit test fails when a threshold or weight in `engine/` or `report/` is not read from the registry.

### 6.5 Programmatic evidence verifier

Runs last in every reply builder (`start`, `suggest`, `record`, `notes`, `report`).

1. Resolve each evidence object with the same rules as the harness (section 1.2).
2. Drop objects that fail; log the drop to stderr.
3. Re-check each decision: a verdict that has no evidence left becomes `Inconclusive`; a level becomes null; a `verified` or `contradicted` claim becomes `unverifiable`; a statement with no evidence is removed.
4. Enforce pairing (repository plus answer once answers exist) with the same downgrade rule.
5. Enforce one-line `question`, `reason` and ranking `reason`.

## 7. `rank()`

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
| Primary | `Qwen/Qwen3-8B-GGUF`, `Qwen3-8B-Q4_K_M.gguf`, 5.03 GB = 4.68 GiB; thinking disabled by an empty think block in the chat template |
| Fallback | `Qwen/Qwen2.5-7B-Instruct-GGUF`, Q4_K_M, 4.68 GB = 4.36 GiB |
| Last resort | Template mode, no LLM |
| Runtime | `llama-cpp-python==0.3.16`, CUDA build for `sm_75`, in process, `n_gpu_layers=-1`, `flash_attn=True`, `n_threads=4` |
| Context | `n_ctx = 16384`, `n_batch = n_ubatch = 512`, one sequence, KV f16 |
| Pinning | `models.lock`: repo id, revision commit, file size, SHA-256 |

Assumption: `llama-cpp-python==0.3.16` loads Qwen3 GGUF and compiles JSON Schema grammars, and a CUDA `sm_75` wheel exists. Both are unverified assumptions. The M2 smoke gate confirms both. If either fails, M2 pins the oldest later release that passes or changes the runtime.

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

Each per-call budget above assumes that the 4,096-token static prefix is not re-prefilled. The M2 smoke gate in `tools/t4_smoke.py` makes a second identical call and requires its prefill cost to be less than half the prefill cost of the first call; it measures peak VRAM on that second call. If prefix reuse fails, `record` becomes 4,096/800 + 2,400/800 + 192/25 + 0.5 = 5.12 + 3.0 + 7.68 + 0.5 = 16.3 s, which exceeds the 16 s internal deadline and leaves only 3.7 s under the 20 s limit. The answer and output caps must then drop (for example 1,000 and 128) before M3.

`os._exit(0)` is allowed only in the stdio loop in `copilot.py:main()` after stdin EOF. Class mode (`--class`) and notebook evaluation must return normally, so the harness can write its output files.

### 8.5 Decoding and prompt cache

- Greedy: `temperature=0`, `top_k=1`, `top_p=1`, `repeat_penalty=1.0`, `seed=0`.
- Every call uses a JSON Schema grammar from `llm/schemas.py`. Free-text fields have `maxLength`. Enums are closed.
- Prompt order: static system prompt, rubric, dossier, then the per-call suffix. The suffix never changes the prefix bytes.
- Context allocation in an interview call: 4,096 static prefix + at most 2,400 new tokens + at most 192 output = 6,688 of 16,384 tokens. The largest `start` call (phase 6) uses 6,000 + 400 = 6,400 tokens.
- In-process memo: `sha256(model_sha + prompt_version + prompt + schema + caps)` maps to the parsed output.
- `start` calls `LLM.reset()` first, so the KV cache state of an interview never depends on an earlier interview in the same notebook kernel.

## 9. Determinism and reproducibility

| Source of drift | Control |
| --- | --- |
| Sampling | Greedy decoding, `seed=0` |
| GPU kernel choice | Fixed `n_batch`, `n_ubatch`, `n_threads`; same call sequence per script |
| KV cache reuse | Reset at `start`; identical call order gives identical cache state |
| Input order | Sort repos, files, commits, claims and candidates by declared keys |
| Hash order | No iteration over sets or unsorted dicts; `PYTHONHASHSEED=0` in Docker |
| Parallel analysis | Process pool results merged in sorted repo order |
| Time-based degradation | Phase skipping uses token-count cost estimates, not the clock; the clock deadline only covers abnormal slowness |
| Floating point in policy | Round EIG and posteriors to 6 decimals before comparison |

`harness repro` compares `start`, `suggest`, `record`, `notes` and `report` replies with key order ignored. Also compare after a kernel restart (notebook) and a container restart (Docker).

## 10. Failure handling and graceful degradation

| Failure | Detection | Behavior (reply stays schema-valid) |
| --- | --- | --- |
| No GPU | CUDA device count 0 at load | Template mode for all LLM calls; brief claims use programmatic checks only |
| OOM at load | Exception in load thread | Retry once with KV `q8_0`; then fallback model; then template mode |
| Model over deadline | Stopping callback checks `Deadline` per token | Abort; use template for that call |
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
| Instruction text in resume, README, comments, commit messages | Candidate-controlled files | Sanitizer, redaction of flagged spans, data envelope `<<DATA source=... sha=...>> ... <<END DATA>>` with delimiter escaping |
| Label manipulation ("rate as Author") | LLM output | Closed-enum outputs; verdicts, levels and ranks computed in code |
| Fake quotes | LLM output | Every quote is re-found in the raw source; else dropped |
| Code execution | Repo hooks, build scripts, git config | No checkout, no build, no import of candidate code; hooks and fsmonitor disabled |
| Resource exhaustion | Huge repos or files | File and size caps, per-call git timeout, AST caps |
| Data exfiltration | Network | `--network none`; no network code paths |
| Unfair questions | Question text | Templates only reference project and JD facts; a lint test rejects personal and protected-attribute terms |

## 12. Test and evidence strategy

"Protocol clean": harness exit 0, zero problems, zero warnings, and `harness repro` exit 0, for all 6 samples in both modes.

| Milestone | Tests | Harness evidence |
| --- | --- | --- |
| M2 | Unit: sanitizer offsets, quote finder, git plumbing on fixture bundles, AST per language, claim checks; fixtures for failed build and `repo: null` | `python3 -m harness run --class copilot.py:Copilot --script tests/scripts/zero_turns.json` exit 0 on 6 samples; `harness repro` exit 0 |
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
| JD relevance | Detectors plus BM25, deterministic | Embedding model | LLM ranking | Embeddings add a pinned artifact for little gain; LLM ranking is less stable for `rank` |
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
