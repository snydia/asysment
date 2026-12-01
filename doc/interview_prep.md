# Milestones 1–2 interview prep

Purpose: defend the architecture in plain English. This is a speaking aid, not an implementation report. The M1 material is historical design rationale; the M2 sections below describe the implementation at the current branch state.

## Milestone 1: initial 60-second walkthrough

> This is an offline AI interviewer with seven methods: `start`, `suggest`, `asked`, `record`, `notes`, `report`, and `rank`. It checks a candidate's project claims against committed code and history, asks questions tied to that code, then reports evidence-backed findings and job fit.
>
> The core rule is that the model gives bounded labels, but deterministic code decides verdicts, levels, and ranking. Missing or weak evidence leads to `Inconclusive`, not a guess. Every evidence reference must resolve before it leaves the process.
>
> At the M1 checkpoint, this was only an architecture and T4 resource plan with no implementation code. The roadmap planned forensic `start()` for M2, an adaptive interview for M3, calibrated reports and ranking for M4, and fairness, injection resistance, reproducibility, and delivery for M5. The throughput and memory figures were budgets, not measurements from this machine.

## Milestone 2: current 60-second walkthrough

> At M2, `start()` builds a deterministic brief from a text resume, job description, build metadata and read-only repository facts. It indexes committed code with tree-sitter, inspects Git history and blame, applies detectors and heuristic thresholds, ranks the projects, then verifies every evidence reference. It does not call LLM generation. The default lazy `llama` loader can run in a background thread, but the start result does not wait for it. Resume and JD sanitization preserve raw offsets; build logs are currently read raw. Claims are conservative: only a passed deterministic check is `verified`, only a failed check is `contradicted`, and otherwise the status is `unverifiable`. A failed build can challenge a “tests pass” claim, never candidate ownership. The model and dependencies are pinned, and a T4 smoke gate exists, but no real T4 measurement is available on this machine.

### M2 implementation questions

| Interviewer asks | Short answer and code to point to |
| --- | --- |
| Why make start deterministic? | The harness gives `start` a 450 s target, but M2 does not need that budget: `interviewer/api.py` uses deterministic ingest, Git/AST analysis, claims and templates. It schedules model loading asynchronously and never calls `generate()` from a session method. The documented range is 0.16–0.49 s; a fresh six-candidate run measured 0.182–0.304 s with zero warnings, problems or latency violations. |
| How do you verify evidence? | `interviewer/evidence/store.py` resolves code spans, commits and build/run references; `interviewer/evidence/verify.py` removes invalid references and downgrades dependent claim statuses. `evidence_verifier.py --run DIR --kind brief|report --file PATH` re-checks a saved reply against its run. |
| What makes a claim `verified`? | `interviewer/brief/claims.py` must produce a deterministic passing check and the referenced evidence must resolve. Counts use configured tolerances; supported technology claims use code/import evidence. A model label or an unsupported feature sentence is not enough. |
| Why is a failed build not ownership evidence? | `interviewer/ingest/build.py` records build status separately from Git authorship. The failed-build check can contradict a claim that tests pass; `interviewer/analysis/identity.py` and `forensics.py` handle ownership signals. The failed build never changes authorship status by itself. |
| How do the model lock and fallback work? | `requirements.lock` pins package hashes, including llama-cpp-python transitive dependencies. `models.lock["runtime"]` supplies the deterministic settings and pins Qwen3 plus a split-file Qwen2.5 fallback. `interviewer/llm/runtime.py` checks file size and a first/last 1 MiB SHA-256 before load; the full hash is stored but not checked by default. Lazy `llama` falls back to `template` with one stderr line when unavailable. |
| What is not measured yet? | No real T4 run: this machine has no CUDA tools or `llama_cpp`. `scripts/t4_smoke_gate.py` uses a long static prefix, tests prefix reuse and samples VRAM. `--backend mock` is labeled `measurement: false`; the real `llama` backend exits 3 when unavailable. |
| What do the tests cover? | `tests/unit/` has 162 passing tests for evidence, quote offsets, claims, Git/AST analysis, model fallback and gate behavior. They do not establish semantic truth, model quality or T4 performance. |

### Adapter contract to name accurately

The checked-in adapter exposes `start`, `suggest`, `asked`, `record`, `notes`, `report` and `rank`; `copilot.py:main()` reads JSON lines from stdin. It does not currently expose `ask`, `answer`, `feedback`, `suggestions`, or a `--cmd` option. This is a useful detail to clarify before describing the harness API.

## Five decisions to defend

This table records the original M1 rationale. In M2, the forensic and evidence foundations exist, but the LLM is not called by the session methods and no real T4 measurement is available.

| Decision | Why this choice | Strong challenge and answer |
| --- | --- | --- |
| Model: Qwen3-8B Q4_K_M | It is a capable 8B instruction model with 4.68 GiB weights. The budget gives 5.57 GiB headroom under the 13.5 GiB ceiling. The rejected Qwen2.5-14B Q4_K_M is 8.99 GB and is budgeted at about 15–18 tok/s, which breaks the `record` target. The Qwen2.5-Coder-7B alternative is less suited to grading prose answers. | Challenge: “Why use an unmeasured model?” Answer: “I have not measured it on this machine. I chose a testable budget, not a proven result. M2 implements `scripts/t4_smoke_gate.py`, but this machine cannot run a real T4 measurement. I need a target-GPU result before treating the budget as measured; the pinned fallback and templates are the designed degradation paths.” |
| Runtime: llama.cpp in process | `llama-cpp-python` gives one local process, full GPU offload, and a warm prompt cache for one interview at a time. vLLM plus AWQ is better for batching many requests, which this harness does not need. Transformers plus bitsandbytes is a poor fit for Turing latency. | Challenge: “Why not use vLLM or a server?” Answer: “There is one sequence, not a serving fleet. Server startup and memory reservation add cost without useful batching. llama.cpp supports the local GGUF path and schema-constrained decoding. The gate can test pinned model/runtime behavior on target hardware; this machine has not established CUDA or T4 compatibility.” |
| Verdicts: deterministic log-odds over closed-enum model labels | The model labels answers and evidence relations. Code applies named log-likelihood ratios, thresholds, and evidence gates. The model cannot directly emit `Author`, a skill level, or a rank. | Challenge: “A deterministic heuristic is not calibrated truth.” Answer: “Correct. Determinism makes a decision auditable; it does not make its weights correct. M4 tests the thresholds on synthetic truth and has a zero-false-`Not Author` gate for genuine authors. Until then, the weights are declared priors and `Inconclusive` is the safe result.” |
| Questions: expected information gain over a code-anchored bank | The code builds candidates from repository spans, commits, claims, and job requirements. EIG chooses a question expected to reduce uncertainty. A fixed script can waste a question; free LLM generation can be unanchored and hard to reproduce. | Challenge: “Your answer keys could reward memorization or punish a real author who explains differently.” Answer: “That is a real limit. The bank tests code facts and design reasoning, not exact wording. The grader matches key points and quotes the answer. M3 tests the policy and grader; M5 uses synthetic candidates to check author/non-author separation. The assumption is not yet proven.” |
| Structure: tree-sitter plus line-outline fallback | Pinned grammars give symbols, imports, tests, and branches across Python, JS/TS, Java, and C/C++. A line outline keeps partial coverage when a grammar is missing or parsing is poor. Regex-only parsing misses structure; language servers add setup, builds, and network needs. | Challenge: “A fallback outline can be wrong.” Answer: “Yes. It is a degraded index, not proof. It provides question anchors only when parsing fails. M2 tests each grammar and the fallback; evidence still resolves against committed source lines.” |

## Three tough M2 follow-ups

1. **Does `verified` mean the resume claim is true?** No. It means a narrow deterministic check passed and its evidence resolved. Count checks and supported technology checks are implemented; broad feature, performance and bug-fix claims can remain `unverifiable`. Point to `interviewer/brief/claims.py`, `interviewer/evidence/verify.py`, and `interviewer/evidence/store.py`.
2. **Can a failed build prove the candidate did not write the code?** No. It only tests build-related assertions such as “tests pass.” Ownership comes from identity and Git-history signals, not build success. Point to `interviewer/ingest/build.py`, `interviewer/analysis/identity.py`, `interviewer/analysis/forensics.py`, and `interviewer/brief/claims.py`.
3. **If the mock gate passes, has the T4 target been met?** No. The gate marks mock output `measurement: false`; a real run needs the `llama` backend and CUDA. This host lacks both, so the real gate exits 3. Point to `scripts/t4_smoke_gate.py`, `interviewer/llm/runtime.py`, and `models.lock`.

## Decision policy in one minute

The following log-odds and EIG rules are the M1/M3–M4 design target, not M2 behavior. M2 does not grade answers, update beliefs, apply these stop rules, or emit calibrated verdicts.

- Forensic authorship log-odds start in `[-1.0, +1.0]`. That maps to about `0.27–0.73` probability, so forensics alone cannot decide.
- Code derives one outcome, `pass`, `partial`, or `fail`, from the grader labels. Declared authorship likelihoods update the log-odds: `P(pass | author) = 0.80` and `P(pass | not author) = 0.34`; `partial` is `0.15` against `0.30`; `fail` is `0.05` against `0.36`. The registry records every threshold and weight.
- `Author` needs probability at least `0.85` (log-odds at least `1.735`), a consistent answer at level 2 or higher, repository evidence, and no open contradiction.
- `Not Author` needs probability at most `0.15` (log-odds at most `-1.735`) and negative signals from two channels. Otherwise use `Inconclusive`. A verified `not_author` self-disclosure is a separate explicit rule.
- Question score is `1.0 × IG_authorship + 0.7 × IG_level + 0.5 × IG_jobfit`, in bits. `IG_jobfit` is the expected entropy reduction of a per-requirement coverage state (`not_discussed`, `discussed`, `covered`). Sort by rounded score, then relevance, area order, target level, and template id.
- Stop at 10 questions; that cap is absolute in both modes. With at least 4 asked, stop if the best EIG is below `0.05` bits, or if every repository project's probability is outside `[0.15, 0.85]` and at least one area has a level probability of at least `0.8`. In `ai_only`, any stop rule returns a null question. In `copilot`, a null question comes only at 10 asked; other stop rules use the fallback question list, so a 10-turn script never ends early.

## Whiteboard: resource budget

This is the M1 generative-interview resource plan, not M2 execution telemetry. M2 `start` is deterministic and measures 0.16–0.49 s in the harness against the 450 s target.

### VRAM arithmetic

- Weights: `Qwen3-8B-Q4_K_M.gguf` is 5.03 GB, or **4.68 GiB**.
- KV cache, f16, for one sequence at 16,384 tokens:
  - `layers × KV heads × head dim × bytes × K/V × tokens`
  - `36 × 8 × 128 × 2 × 2 × 16,384 = 2,415,919,104 bytes = 2.25 GiB`.
- Compute buffers: **0.60 GiB**. This includes a 0.29 GiB logits buffer: `512 × 151,936 × 4 bytes`.
- CUDA context and cuBLAS allowance: **0.40 GiB**.
- Total: `4.68 + 2.25 + 0.60 + 0.40 = 7.93 GiB`.
- Ceiling: `15.0 GiB visible × 0.9 = 13.5 GiB`.
- Headroom: `13.5 − 7.93 = 5.57 GiB`.
- Context: 16,384 tokens; one sequence; batch and micro-batch 512; f16 KV; all layers on GPU.
- These are design estimates. The 0.40 GiB CUDA allowance is not a measurement from this machine.

### Latency arithmetic

Assumed T4 throughput budget: **800 tok/s prefill** and **25 tok/s decode**. These are targets, not this machine's results.

| Work | Arithmetic | Budget / limit |
| --- | --- | --- |
| `start` | Deterministic M2 path | **0.16–0.49 s measured**; **450 s** target; the **367 s** figure is the M1 generation-plan estimate |
| `suggest` | `1,200/800 + 96/25 + 0.5` | **5.9 s** planned; 20 s call limit |
| `record` | `2,400/800 + 192/25 + 0.5` | **11.2 s** planned; 20 s call limit |
| `report` | `1,500/800 + 160/25 + 1.0` verification | **9.3 s** planned; 20 s call limit |
| `asked`, `notes` | State update / pure function | Under 0.1 s / under 0.2 s planned; 20 s each |
| `rank` | Pure function; no model load | Under 2 s planned; 600 s limit |
| Exit after `report` or `rank` | Flush and exit | Under 1 s planned; 10 s limit |

The 35 s model-load/warm-up allowance and later generation phases are M1 estimates only. M2 starts the optional loader in a background thread and does not call model generation from `Session` methods.

The implemented gate is `scripts/t4_smoke_gate.py`. It uses a roughly 4,096-token static prefix, measures prefill and prefix reuse, and samples VRAM during the second call. It labels mock output `measurement: false`; the `llama` path exits 3 when the backend is unavailable. No real T4 result exists here. Published Llama-3.1-8B figures are a reference point, not a Qwen3 prediction.

## Falsifiability: assumptions and fallback

| Unverified assumption | Test that can falsify it | Planned fallback |
| --- | --- | --- |
| Qwen3-8B Q4_K_M reaches 800 tok/s prefill and 25 tok/s decode on the T4. | `scripts/t4_smoke_gate.py` measures both rates, but this host cannot run the real backend. | Measure on a T4 before using the budget as a performance claim; otherwise use template mode. |
| The roughly 4,096-token static prefix is reused, so later calls do not re-prefill it. | The gate makes a second identical call and requires its prefill ratio below 0.5. No local result yet. | If it fails, re-budget token caps; no automatic q8_0 KV retry is implemented. |
| Memory stays within budget at 16,384 tokens. | The gate samples peak VRAM during the second call; this host has no CUDA measurement. | Use the alternate pinned model or templates; q8_0 retry is not implemented. |
| The pinned `llama-cpp-python==0.3.16` loads Qwen3 GGUF and compiles JSON Schema grammars, and a CUDA `sm_75` wheel exists. | Unit tests cover loader fallback, but no T4 load/grammar measurement has been made here. | Use the pinned fallback model or template mode if loading fails. |
| Greedy generation and prefix reuse reproduce the same replies. | Run `harness repro`; compare after kernel and container restarts. | Disable prefix reuse for the failing call type; memoize by prompt hash. |
| Tree-sitter wheels install and parse the target languages correctly. | M2 locks wheel hashes and runs parser fixtures for each language. | Use the line-outline fallback when a grammar is absent or parse errors exceed 20% of nodes. |
| Git signals identify candidate ownership well enough to be useful. | M2 fixture bundles; M4 synthetic known-truth candidates. | Ambiguous identity contributes zero weight; require interview evidence. |
| Grader labels are useful enough for the fixed rubric. | M4 synthetic answer set: grader agreement below 80% falsifies the target; invalid JSON above 1% also fails it. | Use the fallback model; if it fails too, use templates for that call type. |
| Injection filtering catches dangerous source spans. | M5 red-team cases place instructions in every input source and check whether labels or verdicts change. | Treat a failing span as quote-only and do not pass it to the LLM. |
| Code-anchored questions distinguish an author from a README-only reader. | M5 synthetic genuine authors and bulk-copy non-authors. | Reduce the claim; retain `Inconclusive` for weak evidence and revise the bank or keys. |
| The ranking key behaves as intended. | M4 metamorphic tests: permute reports, add an evidence-free project, and lengthen text. | Fix the score key; keep free text out and use means and ratios. |

**No T4 measurement has been made on this machine.** It has no CUDA tools and no `llama_cpp`. All prefill, decode, and VRAM values are budgets or published third-party figures. The design's 0.40 GiB CUDA allowance is an estimate, not a local result.

## Honesty, evidence, and injection

### Why `Inconclusive` comes first

M2's report is always `Inconclusive`, with skill levels null. The rules below are the later verdict design, not behavior already delivered.

- A missing repository cannot support an ownership decision.
- No graded answer means there is no interview evidence for a project.
- A positive verdict needs a high posterior, a consistent answer at level 2 or higher, repository evidence, and no open contradiction.
- A negative verdict needs strong negative evidence. Without it, the system says `Inconclusive`.
- This avoids turning missing data, a failed build, or a weak answer into a claim that someone did not write the code. A failed build can challenge a build claim; it is not ownership evidence by itself.

### What the harness proves, and what it does not

- The harness checks protocol shape, schema rules, call limits, and whether evidence references resolve. It can flag missing evidence pairings.
- It does not decide whether a code span supports the claim, whether the candidate is the author, or whether the answer is insightful. Those are semantic judgements.
- So “protocol clean” means exit 0 with zero warnings and a passing `harness repro`. It does not mean the verdict is true or fair.

### Evidence licensing and verifier

| Evidence kind | What makes it valid |
| --- | --- |
| `code` | A committed regular file on `main`, with an inclusive line range inside the file. |
| `commit` | A commit reachable from `main`; the design emits the full 40-hex SHA. |
| `build` | The supplied build log or run output. Any quote is copied from the raw input. |
| `answer` | An exact quote from an already recorded, non-empty answer at turn 1 or later. Never use it in the initial brief. |
| `resume` | A quote copied from `resume.txt`. |
| `job_description` | A quote copied from the job description file. |

- The verifier runs after each reply builder. It resolves evidence with the harness rules, drops invalid objects, and logs drops to stderr.
- If a decision loses its evidence, it downgrades the verdict to `Inconclusive`, a level to null, or a claim to `unverifiable`. It removes unsupported statements.
- For a decided item, the design pairs repository evidence with answer evidence once answers exist. The harness warns when required evidence is missing.
- Quotes must match the raw source after whitespace normalization. The model cannot invent valid evidence just by returning a plausible quote.
- M2 implements reply evidence resolution and an offline verifier; semantic entailment is still outside what it can prove. See `interviewer/evidence/verify.py` and `evidence_verifier.py`.

### Prompt injection limits

- Resume text and the job description are untrusted data. The single-pass sanitizer in `interviewer/ingest/sanitize.py` strips ANSI/control characters and keeps a raw-offset map; `find_quote` handles whitespace-flexible matching.
- Current ingestion does not sanitize build logs or README/code/comment text, and the M2 session does not call LLM generation. Do not describe those sources as redacted before model use.
- Flags do not change a verdict. Code resolves quotes against raw sources, and candidate code is not imported or run. Git access is read-only plumbing on `main`; hooks and fsmonitor are disabled.
- Injection flags are notes, not negative evidence. They do not change a verdict.
- Limit: pattern matching cannot prove that all indirect or novel instructions are caught. Red-team coverage is planned for M5. A changed label or verdict is a failure, not proof that the system is secure in general.
- Candidate code is not imported or run. Git access is read-only plumbing on `main`; hooks and fsmonitor are disabled. Docker runs with `--network none`.

## Fairness and ranking

M2's `Session.rank()` is a stub that sorts candidate IDs; it does not apply the proposed score key below. The lexicographic ranking rules remain an M4 target.

- The rank key is lexicographic: ownership tier; mean must-have job-fit level; mean of the three skill levels; mean nice-to-have level; share of repository projects marked `Author`; candidate id as final tie-break.
- The key has no free-text field. Fluency and resume length cannot directly increase a score.
- Means and a share, rather than counts or sums, avoid rewarding a candidate only for listing more projects.
- `Inconclusive` is above `Not Author`. Missing evidence does not become a negative ownership score.
- The output reason is a deterministic template, not an LLM comparison.
- This is a design argument, not a demonstrated fairness result. It does not prove equal treatment across backgrounds or equal access to interview evidence. M4 needs synthetic ground truth and metamorphic tests. M5 needs fairness swaps and red-team tests.

## Likely interviewer questions

| Question | Short answer |
| --- | --- |
| What does the harness validate? | Reply format, protocol behavior, limits, and resolvable evidence. It does not validate truth or semantic support. |
| What does “protocol clean” mean? | Exit 0, zero warnings, and `harness repro` exit 0. It is not a quality or fairness certificate. |
| Why not have the LLM write `Author` or `Not Author`? | Model labels can be injected and are not calibrated. Code applies declared rules and evidence gates. |
| Why allow `Inconclusive` instead of forcing a decision? | Missing or mixed evidence cannot justify a forced verdict. The report can state what remains unknown. |
| How do you fit the 20-second limit? | The 5.9 s, 11.2 s, and 9.3 s model-call estimates are M1 budgets, not M2 measurements. M2 session methods are deterministic and do not call generation; the T4 throughput is still unmeasured. |
| How do you prove determinism? | M2 sorts inputs and uses deterministic analysis/templates. The runtime is pinned to temperature 0, top-k 1 and seed 0, but no M2 session method calls it for generation. `harness repro` checks repeated replies. |
| What exactly does `harness repro` compare? | It runs the same script twice and compares `start`, `suggest`, `record`, `notes`, and `report` replies, ignoring key order. |
| Does determinism mean the answer is correct? | No. It means the same inputs and environment should produce the same output. Calibration is a separate M4 test. |
| Why does code evidence have to be on `main`? | That is what the harness can resolve. It prevents citing an uncommitted local edit as repository proof. |
| Which evidence types can support a report? | `code`, `commit`, `build`, `answer`, `resume`, and `job_description`, each against its defined source. |
| Can the initial brief cite an answer? | No. An `answer` quote is valid only after a non-empty answer has been recorded. |
| Does the model's quote count as evidence by itself? | No. The verifier re-finds it in the raw source and drops it if it does not match. |
| Can the system fetch a repository URL or call a hosted model? | No. It reads local bundles, uses a pinned local model, and the Docker run has `--network none`. |
| Why stop at 10 questions? | Ten is the later interview design's harness limit. M2 does not implement EIG stop rules or the M3 state machine. |
| What does `question: null` mean in `ai_only` mode? | That is the later M3 design behavior; M2 does not implement `ai_only` interview policy. |
| How do you avoid treating a failed build as proof of non-authorship? | It can contradict a claim that the code builds or passes tests. It does not change ownership by itself. |
| Why is ranking not a weighted average? | The proposed M4 key is lexicographic to make priority order explicit. Current M2 `rank()` is only a candidate-ID sort stub. |
| What is still unknown about fairness? | Whether the evidence and grading pipeline treats comparable candidates equally. Synthetic truth and fairness swaps are still required. |
| What is the biggest performance uncertainty? | Actual Qwen3 prefill, decode, and peak VRAM on the target T4. None has been measured on this machine. |

## Known weak points and planned mitigation

| Weak point | Planned mitigation |
| --- | --- |
| M2 implementation exists, but there is no local T4 result. | Run `scripts/t4_smoke_gate.py` on a T4; mock output is not a measurement. |
| Throughput assumptions use a different published model as a reference (32 layers, `pp512` empty-KV). | Measure Qwen3 (36 layers) on a real T4 before treating the throughput budget as verified. |
| Log-odds weights are initial design priors, not calibrated probabilities. | M3 produces grader outputs; M4 tests and tunes declared heuristics on synthetic truth. |
| Programmatic checks cannot establish every feature claim. | Keep unsupported claims `unverifiable`; require code-grounded interview evidence; test synthetic cases in M4. |
| Injection patterns can miss new or indirect attacks. | M5 red-team each source; do not let model labels directly set verdicts. |
| Tree-sitter grammar fixtures and locks are covered, but target-GPU wheel behavior is not measured. | Keep the line-outline fallback; separately verify CUDA wheel/model compatibility on T4. |
| Fairness is argued from the rank key but not proven end to end. | M4 metamorphic ranking tests; M5 swaps names, colleges, and gender terms and checks verdicts and levels. |
| EIG depends on declared likelihoods and answer keys. | M3 tests EIG, tie-breaks, stop rules, and grading; M5 validates against known-truth candidates. |
| The harness cannot judge semantic truth. | Report the distinction plainly; use human review and synthetic known-truth tests, not a clean harness run as a truth claim. |

## Milestone 2 delivery summary

1. The deterministic `start` and evidence verifier are implemented; evidence failures downgrade claims rather than upgrading them.
2. Resume/JD sanitization, deterministic claim checks, Git/AST forensics, relevance and brief assembly are implemented. Build logs are ingested but are not passed through the sanitizer.
3. The LLM runtime and T4 gate are implemented, with locked dependencies and model metadata. The local `llama` gate exits 3 here because `llama_cpp` is missing; no T4 measurement exists. The 162 unit tests pass, but they do not prove semantic truth or GPU performance.

## One-screen cheat sheet

| Item | Number or rule |
| --- | --- |
| Primary model | `Qwen/Qwen3-8B-GGUF`, `Qwen3-8B-Q4_K_M.gguf` |
| Quantization / weights | Q4_K_M / 4.68 GiB |
| Context / KV | 16,384 tokens / 2.25 GiB at f16 |
| Estimated total / ceiling / headroom | 7.93 GiB / 13.5 GiB / 5.57 GiB |
| Throughput budget | 800 tok/s prefill; 25 tok/s decode; not measured here |
| `start` | 0.16–0.49 s measured / 450 s target; 367 s was the M1 generation-plan estimate |
| `suggest` / `record` / `report` | 5.9 s / 11.2 s / 9.3 s planned |
| Per-call limit | 20 s |
| Question cap | 10 total |
| Prefix reuse gate | Second identical call costs less than half the first call's prefill; if it fails, `record` is 16.3 s and the caps must drop |
| `rank` | M2 stub sorts candidate IDs; M4 scoring is not implemented |
| Exit after `report` or `rank` | 10 s limit |
| Safe default | Missing evidence means `Inconclusive` or null, not a forced verdict |
