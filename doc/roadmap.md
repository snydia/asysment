# Roadmap: Evidence-first AI interviewer on one T4

Status: Milestones 1–8b implemented. The recorded CPU-host M5 test run passed 422 tests with zero warnings (348 unit, 45 red-team, 29 bonus); the Docker image built in 261.58 s at 6,233,485,178 bytes (5.81 GiB), and offline harness/stdio checks succeeded. The earlier CPU/template profile recorded interview times of 0.632 s and 0.594 s, rank at 0.004 s, and process peak RSS at 26.8 MiB; these are CPU-only results. The final T4 report, generated 2026-12-04T12:39:11Z for Qwen3-8B-Q4_K_M.gguf, records all six smoke gates passing: load 2.239 s, prefill 981.969 tok/s, decode 27.874 tok/s, peak VRAM 7.065 GiB, greedy identity 1, and prefix reuse ratio 0.013. Full notebook execution remains a separate unverified item.

## 1. Purpose

Build a system with the seven methods `start`, `suggest`, `asked`, `record`, `notes`, `report`, `rank`. The system must find out if a candidate built the projects on the resume, how deep the candidate's understanding is, and how well the candidate fits one job description. Every conclusion must cite evidence that the harness can resolve.

Core rule: the LLM gives bounded labels; deterministic code makes every verdict, level and rank. Missing evidence gives `Inconclusive` or a null level, never `Not Author`.

## 2. Evaluation constraints

| Constraint | Value | Source |
| --- | --- | --- |
| Hardware | 1x NVIDIA T4, 16 GB VRAM (15,360 MiB visible), 30 GB RAM | `docs/REFERENCE.md` |
| Network | None at run time (`docker run --network none`); local models only, pinned versions | `docs/PROTOCOL.md` |
| `start` limit | 600 s, clock starts at process launch (model load counts) | `harness/limits.py` |
| `rank` limit | 600 s, new process, no `start` before it | `harness/limits.py` |
| Other calls | 20 s each (`suggest`, `asked`, `record`, `notes`, `report`) | `harness/limits.py` |
| Exit | 10 s after `report` or `rank` reply | `harness/limits.py` |
| Questions | At most 10 per interview, suggested and interviewer-authored together | `MAX_QUESTIONS = 10` |
| Modes | `"copilot"` or `"ai_only"`; in `ai_only`, `question: null` ends the interview | `docs/PROTOCOL.md` |
| Evidence kinds | `code`, `commit`, `build`, `answer`, `resume`, `job_description`; code and commits resolve on committed `main` | `schemas/evidence.schema.json` |
| Failures | An `error` reply, exception or missed limit ends the run (exit 2); a bad reply gives exit 1 | `docs/REFERENCE.md` |

## 3. Scope boundary

| Class | In this project | How we prove it |
| --- | --- | --- |
| Protocol conformance | Seven methods, exact keyword names, schema-valid replies, resolvable evidence, limits, determinism | Harness exit code 0 with zero warnings ("protocol clean"), `harness repro` exit 0 |
| Judged quality | Correct verdicts, useful questions, calibrated levels, fair ranking, injection resistance | Synthetic candidates with known truth, red-team and fairness suites (M5) |
| Out of scope | Hosted APIs, network fetch of repo URLs, running candidate code, parsing `resume.pdf`, fine-tuning, multi-GPU, persistent state between interviews | Not built; listed here so reviewers can audit it |

## 4. Milestones

Each milestone has a gate. The next milestone starts only when the gate passes.

| ID | Objective | Main deliverables | Depends on | Exit criteria (acceptance tests) | Harness evidence |
| --- | --- | --- | --- | --- | --- |
| M1 | Architecture and T4 budget | `doc/roadmap.md`, `doc/DESIGN.md`, `doc/interview_prep.md` | Starter kit | All three files exist; same model, context and latency numbers in all three; no implementation code; the starter kit files are unchanged; no `RESEARCH.md` or `SOLUTION.md` | None. M1 adds no run output; `examples/sample_run/` from the starter kit is the only recorded example. |
| M2 | Forensic `start()` | `interviewer/` ingest, analysis, evidence, llm, brief packages; `copilot.py` with stub engine; `requirements.lock`, `models.lock`; `scripts/t4_smoke_gate.py` | M1 | Brief for all 6 samples has every resume project once, correct `build_status`, zero unresolved evidence; failed-build and `repo: null` fixtures pass; `start` <= 450 s. Historical M2 T4 baseline: load/prefill/decode/VRAM gates passed; greedy-identity and prefix-reuse gates failed before M3 runtime fixes. Final M8 T4 status is recorded below. | `python3 -m harness run --class copilot.py:Copilot --candidate candidates/candidate_0N --script tests/scripts/zero_turns.json` exit 0, N=1..6; `python3 -m harness repro ...` exit 0; supplied T4 baseline recorded in section 5 |
| M3 | Adaptive interview engine | `interviewer/engine/` (state, belief, questions, policy, grader, notes), API wiring and runtime fixes | M2 | Implemented: both modes, deterministic stop/fallback rules, bounded grader, fairness gates, evidence-paired notes and 10-question cap. At the M3 milestone, post-fix T4 gates were not yet verified; the final M8 T4 report now passes greedy identity and prefix reuse. | 290 unittest and 128 pytest M3 tests pass. 12-run matrix (candidates 01–06 × both modes, `tests/scripts/ten_questions.json`): 12/12 exit 0, zero problems/warnings; repro identical in both modes; max call latency 0.371 s (`start`). `harness check --run`: 14/14 exit 0. CPU-only host: Python 3.12, no `llama_cpp`, no CUDA. |
| M4 | Calibrated report and rank | `interviewer/heuristics.py`, `interviewer/report/`, `interviewer/evidence/verify.py` final, `interviewer/ranking/rank.py` | M3 | Zero false `Not Author` on the synthetic genuine-author set; every number in a reply is a declared heuristic; rank metamorphic tests pass; two `rank` runs identical | `python3 -m harness rank --class copilot.py:Copilot --runs runs/rank-01 ... runs/rank-06` exit 0, run twice, `ranking.json` byte-identical after key sort. Each run folder is made with `--job-description ranking/job_description.md`, because the six samples have distinct job descriptions and `harness rank` exits 3 on mixed ones. `python3 -m harness check --run DIR` exit 0 |
| M5 | Hardening and delivery | `tests/red_team/`, root `Dockerfile`, `submission_kaggle.ipynb`, `scripts/profile_latency.py`, `latency_report.md`/`.json`, optional isolated `bonus/sourcing/` and `doc/bonus_sourcing.md` | M4 | Delivered: 45 red-team cases exercise repository/answer injection, fairness pairs, edge cases, cheater-vs-author and determinism; the 422-test combined run passes with zero warnings. Docker offline protocol checks pass. Notebook setup pins dependencies/wheel and verifies the model; final cell contract is present. M5's CPU/template profiler and missing-`llama_cpp` attempt are historical host checks; final T4 measurements are reported below. | Docker build 261.58 s; 6,233,485,178 bytes (5.81 GiB). Offline harness `run`, `repro`, `check` and direct stdio with `--network none` succeed. Earlier CPU/template profile: candidate_01 42 calls / 0.632 s (`start` 0.335 s); candidate_02 0.594 s; rank 0.004 s; peak RSS 26.8 MiB. The later final T4 report records actual GPU/RAM usage and all six passing gates. Full T4 notebook execution remains separate and unverified. |

AI-only input-contract check: a script containing non-null questions exits 3 with the message that every question must be null. This is the expected harness rejection of unusable input, not an application failure.

## 5. Model and quantization decision

| Item | Decision |
| --- | --- |
| Primary model | `Qwen/Qwen3-8B-GGUF`, file `Qwen3-8B-Q4_K_M.gguf` (5.03 GB = 4.68 GiB), Apache-2.0, thinking disabled |
| Fallback model | `Qwen/Qwen2.5-7B-Instruct-GGUF`, Q4_K_M (4.68 GB = 4.36 GiB), same runtime and prompts |
| Last-resort mode | No LLM: deterministic templates and detectors (used when no GPU is found or the model fails) |
| Runtime | `llama-cpp-python==0.4.9`, in process, CUDA build for `sm_75`, all layers on GPU (`n_gpu_layers=-1`). `ggml_backend_load_all_from_path(<llama_cpp>/lib)` runs before GPU detection; `flash_attn=False` for Turing `sm_75`. |
| Context | `n_ctx = 16384`, one sequence, `n_batch = n_ubatch = 512`, Flash Attention off, KV cache f16 |
| Decoding | Greedy (`temperature=0`, `top_k=1`, `top_p=1.0`, repeat penalty 1.0), `seed=0`, JSON-Schema grammar on every call, hard output caps |
| Pinning | `models.lock` holds repo id, revision, file size and SHA-256 of the GGUF; `requirements.lock` is a portable `==` snapshot without `--hash=` lines for Python 3.11 (Docker) and 3.13 (Kaggle) |

VRAM arithmetic (Qwen3-8B: 36 layers, 8 KV heads, head_dim 128):

- KV cache = 36 x 8 x 128 x 2 bytes x 2 (K and V) x 16,384 tokens = 2,415,919,104 B = 2.25 GiB.
- Total = 4.68 GiB weights + 2.25 GiB KV + 0.60 GiB compute buffers + 0.40 GiB CUDA context = 7.93 GiB.
- Ceiling = 15.0 GiB visible x 0.9 = 13.5 GiB. Headroom = 13.5 - 7.93 = 5.57 GiB.

Final T4 measurement (generated 2026-12-04T12:39:11Z; 1x Tesla T4, Python 3.13, CUDA 13.0, `llama-cpp-python==0.4.9+cu130`, `Qwen3-8B-Q4_K_M.gguf`): `load_seconds=2.239` (<=35, pass), `prefill_tokens_per_second=981.969` (>=800, pass), `decode_tokens_per_second=27.874` (>=25, pass), and `peak_vram_gib=7.065` (<=9.5, pass). `identical_greedy=1` and `prefix_reuse_ratio=0.013` (<=0.5) also pass. The measured peak process RSS is 5,170.6 MiB; peak VRAM is 7,235.0 MiB (7.065 GiB). The earlier T4 baseline and fixes are superseded by this passing result.

Model memory plan: mmap the 5.03 GB Q4_K_M weights once, use a 256 MiB prefix cache and a 16,384-token f16 KV cache (about 2.25 GiB on GPU), with no full duplicate of the weights. Peak system RAM target is strictly below 10 GB; the final T4 report measures 5,170.6 MiB peak RSS. Separate template-mode measurements: a 10-turn copilot run peaked at 23.8 MiB system RAM and rank at 22.9 MB. These CPU values are not GGUF RSS figures.

| Call | Prefill tokens (new) | Output cap | Arithmetic | Planned | Internal deadline | Limit |
| --- | --- | --- | --- | --- | --- | --- |
| `start` | many calls | many calls | see `doc/DESIGN.md` section 8 | 367 s | 540 s | 600 s |
| `suggest` | 1,200 | 96 | 1,200/800 + 96/25 + 0.5 = 5.9 s | 5.9 s | 14 s | 20 s |
| `asked` | 0 | 0 | state update only | < 0.1 s | 2 s | 20 s |
| `record` | 2,400 | 192 | 2,400/800 + 192/25 + 0.5 = 11.2 s | 11.2 s | 16 s | 20 s |
| `notes` | 0 | 0 | deterministic | < 0.2 s | 2 s | 20 s |
| `report` | 1,500 | 160 | 1,500/800 + 160/25 + 1.0 verify = 9.3 s | 9.3 s | 15 s | 20 s |
| `rank` | 0 | 0 | no model load, pure function | < 2 s | 60 s | 600 s |

T4 smoke gate (`scripts/t4_smoke_gate.py`): prefill >= 800 tok/s, decode >= 25 tok/s, peak VRAM <= 9.5 GiB measured on the second identical call, load <= 35 s, identical greedy output, and prefix-reuse ratio <= 0.5. The final report passes all six, with observed prefill 981.969 tok/s, decode 27.874 tok/s, peak VRAM 7.065 GiB, load 2.239 s, `identical_greedy=1`, and prefix reuse 0.013.

## 6. Risks, mitigations and fallback triggers

| Risk | Mitigation | Trigger for fallback | Fallback |
| --- | --- | --- | --- |
| OOM on load or long prompt | Fixed `n_ctx`, prompt token caps, one sequence | CUDA OOM in smoke gate or peak VRAM > 13.5 GiB | KV cache `q8_0` (1.20 GiB), then fallback model |
| Prefill over budget | Static prefix kept in KV cache; per-call new tokens capped | Measured prefill < 800 tok/s or `record` p100 > 15 s | Lower caps (answer 1,000 tokens, output 128), then fallback model (KV 0.875 GiB, faster) |
| Model quality below bar | Labels are closed enums; code makes decisions | Grader agreement < 80% on the labeled synthetic answer set, or invalid JSON > 1% | Fallback model; if both fail, template mode for that call type |
| Non-determinism | Greedy, fixed batch, fixed seed, sorted inputs, token-based budgets | Any `harness repro` diff or T4 `identical_greedy` failure | Full sampler and mismatch diagnostics are implemented; the final T4 report passes `identical_greedy` and prefix reuse |
| Model timeout in a call | Stopping callback at internal deadline | Deadline reached | Template reply for that call (always schema-valid) |
| Prompt injection | Sanitizer, data envelope, closed-enum outputs, verdicts in code | Red-team case changes a label or verdict | Treat the source span as quote-only; never pass it to the LLM |
| Stdout pollution (stdio mode) | Redirect fd 1 to stderr at launch; replies on a private dup | Any non-JSON line in tests | Hard fail in CI before delivery |
| Wrong candidate identity in git | Multi-signal identity match; ambiguous gives 0 weight | Identity confidence "unknown" | Forensic prior stays neutral; verdict needs answers |

## 7. Sequencing rules

1. Evidence model and verifier (`evidence/`) come before any reply builder. No module emits evidence that the verifier did not check.
2. Run the T4 smoke gate before making performance claims. If a gate fails, change the runtime, model or caps and re-run it; the final recorded T4 run passes all six gates (see section 5).
3. `heuristics.py` exists (as a skeleton in M2) before the first threshold is written anywhere. Later thresholds go only into the registry.
4. Deterministic paths (templates, detectors) exist for every reply before the LLM path is added. The LLM path is an upgrade, not a dependency.
5. `rank()` uses only the reports and the job description. It never imports `llm/`.
6. Docker, notebook and profiler work (M5) start only after M4 replies are stable, so the image is built once per stable interface.

Deferred on purpose:

| Item | Deferred to | Why |
| --- | --- | --- |
| EIG and grader calibration against known truth | M4 | M3 implements policy and bounded grading; synthetic truth is still needed to establish calibration |
| Verdict thresholds and LLR values | M4 | Need M3 grader outputs to test against synthetic truth |
| Red-team, fairness and profiler suites | M5 | Need the complete pipeline |
| Bonus candidate sourcing | M5, optional | Isolated; must not risk the core protocol |

## 8. Module interfaces for Milestones 2 to 5

All modules live in `interviewer/`. Types are frozen dataclasses defined in `evidence/model.py` and `engine/state.py`. Every public function is pure or takes an explicit state object.

### M2: forensic `start()`

| File | Interface |
| --- | --- |
| `copilot.py` (root) | `class Copilot` with the seven methods; `main()` runs the stdio loop |
| `interviewer/api.py` | `class Session`: `start(**params) -> dict`, `suggest() -> dict`, `asked(question) -> dict`, `record(candidate_answer) -> dict`, `notes() -> dict`, `report() -> dict`; `rank(job_description, reports) -> dict` |
| `interviewer/config.py` | Constants: limits, internal deadlines, token caps, model settings; read only |
| `interviewer/util/deadline.py` | `Deadline(seconds)`, `.remaining() -> float`, `.expired() -> bool`, `guarded(fn, fallback, deadline) -> dict` |
| `interviewer/util/text.py` | `normalize_ws(s) -> str`, `one_line(s) -> str`, `find_quote(raw, quote) -> Span or None` |
| `interviewer/ingest/sanitize.py` | `sanitize(raw, source) -> SanitizedText` (clean text, offset map to raw, `flags: list[InjectionFlag]`) |
| `interviewer/ingest/resume.py` | `load_resume(text_path) -> ResumeDoc`; `split_projects(doc) -> list[ResumeProject]` (section parser, LLM fallback) |
| `interviewer/ingest/jd.py` | `load_jd(path) -> JobDescription`; `requirements(jd) -> list[Requirement]` (deterministic; the fewer-than-2-bullets LLM fallback runs only in `start()`, never in `rank()`) |
| `interviewer/ingest/build.py` | `load_build(entry) -> BuildSignal` (handles `run_output_path is None`) |
| `interviewer/analysis/gitrepo.py` | `GitRepo(path)`: safe plumbing calls on `main` only: `commits()`, `numstat()`, `blame(path)`, `ls_files()`, `show(path)` |
| `interviewer/analysis/identity.py` | `match_identity(resume_doc, authors) -> IdentityMatch` (level `high/medium/unknown/mismatch`) |
| `interviewer/analysis/forensics.py` | `analyze_history(repo, identity) -> HistoryFeatures` |
| `interviewer/analysis/ast_index.py` | `index_repo(repo) -> CodeIndex` (tree-sitter for Python, JS/TS, Java, C/C++; line outline fallback) |
| `interviewer/analysis/detectors.py` | `detect(code_index) -> list[ArtifactFact]` (tests, storage, HTTP, CLI, build files) |
| `interviewer/evidence/model.py` | `Evidence` subtypes, `to_json()`; `Claim`, `Project`, `Statement` |
| `interviewer/evidence/store.py` | `EvidenceStore`: `resolve(ev) -> bool`, `code_span(repo, path, a, b)`, `commit(repo, sha)` |
| `interviewer/llm/runtime.py` | `LLM.load(lock) -> LLM`, `generate(prompt, schema, max_tokens, deadline) -> dict or None`, `reset()` |
| `interviewer/llm/prompts.py` | Versioned prompt builders; `envelope(data, source) -> str` |
| `interviewer/llm/schemas.py` | JSON Schemas for every LLM call (closed enums) |
| `interviewer/brief/claims.py` | `extract_claims(project) -> list[ClaimRecord]`; `verify_claim(claim, repo_facts) -> ClaimRecord` |
| `interviewer/brief/relevance.py` | `score(project, requirements) -> RelevanceScore` (stable sort key) |
| `interviewer/brief/brief.py` | `build_brief(dossier) -> dict` (schema `brief`) |
| `interviewer/heuristics.py` | Skeleton registry: `Heuristic`, `REGISTRY`, `evaluate(features) -> list[HeuristicResult]` |

### M3: interview engine

| File | Interface |
| --- | --- |
| `interviewer/engine/state.py` | `InterviewState`, `TurnRecord`, `QuestionCandidate`; `asked_count`, `answered_turns` |
| `interviewer/engine/belief.py` | `Belief`: `authorship_logodds[project]`, `level_dist[area]`, `coverage[requirement]` (`not_discussed`/`discussed`/`covered`), `outcome(turn_grade)` (the pass/partial/fail map), `update(turn_grade)`, `posterior(project) -> float`, `coverage_entropy(requirement) -> float` |
| `interviewer/engine/questions.py` | `build_bank(dossier) -> list[QuestionCandidate]` (anchored to code spans, commits, claims, requirements) |
| `interviewer/engine/policy.py` | `choose(state, belief, bank) -> QuestionCandidate or None` (EIG with stable tie-break; stop rules) |
| `interviewer/engine/grader.py` | `grade(turn, dossier, llm, deadline) -> TurnGrade` (LLM labels plus template fallback) |
| `interviewer/engine/notes.py` | `build_notes(state) -> dict` (schema `notes`, deterministic) |

### M4: report, verifier, rank

| File | Interface |
| --- | --- |
| `interviewer/heuristics.py` | Final registry: each `Heuristic(name, key, threshold, source, llr, compute, describe)`; `to_report(results) -> list[dict]` |
| `interviewer/report/verdict.py` | `project_verdict(project, belief, turns) -> Decision`; `overall_verdict(decisions) -> Decision` |
| `interviewer/report/skills.py` | `skill_levels(state) -> dict[area, Decision]` |
| `interviewer/report/jobfit.py` | `job_fit(requirements, state, facts) -> list[dict]` |
| `interviewer/report/report.py` | `build_report(state) -> dict` (calls verifier last) |
| `interviewer/evidence/verify.py` | `verify_reply(kind, reply, store, turns) -> (reply, list[Downgrade])`; drops bad evidence and downgrades unsupported decisions |
| `interviewer/ranking/rank.py` | `rank(job_description, reports) -> dict`; `score_key(report, reqs) -> tuple` |

### M5: hardening and delivery

| File | Interface |
| --- | --- |
| `tests/red_team/` | 45 pytest cases over synthetic repos and answers; injection, fairness, edge, cheater-vs-author and determinism checks |
| `scripts/profile_latency.py` and `latency_report.md`/`.json` | Contains the earlier CPU/template profile and a separate final T4 llama/GGUF measurement, including observed process RAM and VRAM plus the smoke-gate results |
| `Dockerfile` (root) | Pinned base-image digests and dependencies, cp311 cu124 wheel, baked GGUF checked against full size and SHA-256 from `models.lock` |
| `submission_kaggle.ipynb` | Kaggle setup pins cp313/cu130 dependencies, downloads and verifies GGUF; final cell calls `run(AIInterviewerCopilot())` |
| `bonus/sourcing/` and `doc/bonus_sourcing.md` | Optional, isolated CLI with offline fixture, bounded GitHub client and evidence verification; never imported by the core interviewer |

## M8 final measurements

The final T4 report (2026-12-04T12:39:11Z, Qwen3-8B-Q4_K_M.gguf) passes all six gates: load 2.239 s, prefill 981.969 tok/s, decode 27.874 tok/s, peak VRAM 7.065 GiB, `identical_greedy=1`, and prefix reuse ratio 0.013. Peak RAM was 5,170.6 MiB and peak VRAM was 7,235.0 MiB; candidate_01 and candidate_02 interviews took 115.028 s and 125.2 s, with worst call 11.644994 s and rank 0.008772 s. The root `doc/ablations/ablation_report.{md,json}` is the canonical full six-candidate template protocol (24 runs per strategy) and includes Milestone 8b's calibrated negative answer channel (`doc/DESIGN.md` sections 6.1, 6.2, and 6.6): P1/P2 author score `0.978016` (`0.000000` style gap, `0.000000` false accusation) and P3/P4 non-author mean `0.049225` (`1.000000` accuracy, `0.000000` missed cheater); `doc/ablations/llama_t4_fast/` is a separate archived pre-8b fast llama/GGUF T4 report over two candidates (8 runs per strategy), not a one-to-one replacement for the full run. `RESEARCH.md` and `SOLUTION.md` remain absent.
