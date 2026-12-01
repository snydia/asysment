# Milestone 1 interview prep

Purpose: defend the architecture in plain English. This is a speaking aid, not an implementation report.

## 60-second walkthrough

> This is an offline AI interviewer with seven methods: `start`, `suggest`, `asked`, `record`, `notes`, `report`, and `rank`. It checks a candidate's project claims against committed code and history, asks questions tied to that code, then reports evidence-backed findings and job fit.
>
> The core rule is that the model gives bounded labels, but deterministic code decides verdicts, levels, and ranking. Missing or weak evidence leads to `Inconclusive`, not a guess. Every evidence reference must resolve before it leaves the process.
>
> Milestone 1 is architecture and a T4 resource plan. It has no implementation code. M2 will build forensic `start()` and the evidence foundations. M3 will add the adaptive interview. M4 will calibrate reports and ranking. M5 will test fairness, injection resistance, reproducibility, and delivery. The throughput and memory figures are budgets, not measurements from this machine.

## Five decisions to defend

| Decision | Why this choice | Strong challenge and answer |
| --- | --- | --- |
| Model: Qwen3-8B Q4_K_M | It is a capable 8B instruction model with 4.68 GiB weights. The budget gives 5.57 GiB headroom under the 13.5 GiB ceiling. The rejected Qwen2.5-14B Q4_K_M is 8.99 GB and is budgeted at about 15–18 tok/s, which breaks the `record` target. The Qwen2.5-Coder-7B alternative is less suited to grading prose answers. | Challenge: “Why use an unmeasured model?” Answer: “I have not measured it on this machine. I chose a testable budget, not a proven result. M2 starts with a T4 smoke gate. If the gate fails, I lower token caps, use the smaller fallback model, or use templates.” |
| Runtime: llama.cpp in process | `llama-cpp-python` gives one local process, full GPU offload, and a warm prompt cache for one interview at a time. vLLM plus AWQ is better for batching many requests, which this harness does not need. Transformers plus bitsandbytes is a poor fit for Turing latency. | Challenge: “Why not use vLLM or a server?” Answer: “There is one sequence, not a serving fleet. Server startup and memory reservation add cost without useful batching. llama.cpp supports the local GGUF path and schema-constrained decoding. M2 must prove that the pinned build loads Qwen3 and its JSON Schema grammar.” |
| Verdicts: deterministic log-odds over closed-enum model labels | The model labels answers and evidence relations. Code applies named log-likelihood ratios, thresholds, and evidence gates. The model cannot directly emit `Author`, a skill level, or a rank. | Challenge: “A deterministic heuristic is not calibrated truth.” Answer: “Correct. Determinism makes a decision auditable; it does not make its weights correct. M4 tests the thresholds on synthetic truth and has a zero-false-`Not Author` gate for genuine authors. Until then, the weights are declared priors and `Inconclusive` is the safe result.” |
| Questions: expected information gain over a code-anchored bank | The code builds candidates from repository spans, commits, claims, and job requirements. EIG chooses a question expected to reduce uncertainty. A fixed script can waste a question; free LLM generation can be unanchored and hard to reproduce. | Challenge: “Your answer keys could reward memorization or punish a real author who explains differently.” Answer: “That is a real limit. The bank tests code facts and design reasoning, not exact wording. The grader matches key points and quotes the answer. M3 tests the policy and grader; M5 uses synthetic candidates to check author/non-author separation. The assumption is not yet proven.” |
| Structure: tree-sitter plus line-outline fallback | Pinned grammars give symbols, imports, tests, and branches across Python, JS/TS, Java, and C/C++. A line outline keeps partial coverage when a grammar is missing or parsing is poor. Regex-only parsing misses structure; language servers add setup, builds, and network needs. | Challenge: “A fallback outline can be wrong.” Answer: “Yes. It is a degraded index, not proof. It provides question anchors only when parsing fails. M2 tests each grammar and the fallback; evidence still resolves against committed source lines.” |

## Decision policy in one minute

- Forensic authorship log-odds start in `[-1.0, +1.0]`. That maps to about `0.27–0.73` probability, so forensics alone cannot decide.
- Code derives one outcome, `pass`, `partial`, or `fail`, from the grader labels. Declared authorship likelihoods update the log-odds: `P(pass | author) = 0.80` and `P(pass | not author) = 0.34`; `partial` is `0.15` against `0.30`; `fail` is `0.05` against `0.36`. The registry records every threshold and weight.
- `Author` needs probability at least `0.85` (log-odds at least `1.735`), a consistent answer at level 2 or higher, repository evidence, and no open contradiction.
- `Not Author` needs probability at most `0.15` (log-odds at most `-1.735`) and negative signals from two channels. Otherwise use `Inconclusive`. A verified `not_author` self-disclosure is a separate explicit rule.
- Question score is `1.0 × IG_authorship + 0.7 × IG_level + 0.5 × IG_jobfit`, in bits. `IG_jobfit` is the expected entropy reduction of a per-requirement coverage state (`not_discussed`, `discussed`, `covered`). Sort by rounded score, then relevance, area order, target level, and template id.
- Stop at 10 questions; that cap is absolute in both modes. With at least 4 asked, stop if the best EIG is below `0.05` bits, or if every repository project's probability is outside `[0.15, 0.85]` and at least one area has a level probability of at least `0.8`. In `ai_only`, any stop rule returns a null question. In `copilot`, a null question comes only at 10 asked or when no candidate with EIG above `0.02` bits remains, so a 10-turn script never ends early.

## Whiteboard: resource budget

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
| `start` | `5 + max(35, 92) + 14 + 32 + 71 + 60 + 84 + 6 + 3` seconds | **367 s** planned; **600 s** harness limit; **540 s** internal deadline |
| `suggest` | `1,200/800 + 96/25 + 0.5` | **5.9 s** planned; 20 s call limit |
| `record` | `2,400/800 + 192/25 + 0.5` | **11.2 s** planned; 20 s call limit |
| `report` | `1,500/800 + 160/25 + 1.0` verification | **9.3 s** planned; 20 s call limit |
| `asked`, `notes` | State update / pure function | Under 0.1 s / under 0.2 s planned; 20 s each |
| `rank` | Pure function; no model load | Under 2 s planned; 600 s limit |
| Exit after `report` or `rank` | Flush and exit | Under 1 s planned; 10 s limit |

For `start`, model load and warm-up take a budgeted 35 s and run alongside the 92 s ingest, git, and AST phase. The later model phases budget 14 s for JD fallback, 32 s for claim extraction, 71 s for claim verification, 60 s for brief text, 84 s for the question bank, 6 s for dossier prefill, and 3 s for verification and emit.

The first T4 checks are prefill throughput, decode throughput, and peak VRAM. The smoke gate also checks load time at or below 35 s, identical tokens across two greedy runs, and prefix reuse: a second identical call must cost less than half the prefill of the first call, and peak VRAM is measured on that second call. If prefix reuse fails, `record` rises to `4,096/800 + 2,400/800 + 192/25 + 0.5 = 16.3 s`, and the token caps must drop. Community `llama-bench` figures for Llama-3.1-8B Q4_K_M on a T4 are 1,093 tok/s `pp512` and 34.4 tok/s `tg128`. `pp512` uses an empty KV cache; Llama-3.1-8B has 32 layers and Qwen3-8B has 36, so these are a reference point, not a Qwen3 prediction.

## Falsifiability: assumptions and fallback

| Unverified assumption | Test that can falsify it | Planned fallback |
| --- | --- | --- |
| Qwen3-8B Q4_K_M reaches 800 tok/s prefill and 25 tok/s decode on the T4. | M2 `tools/t4_smoke.py` measures both rates on the target T4. | Lower prompt and answer caps; try the Qwen2.5-7B Q4_K_M fallback; use templates if needed. |
| The 4,096-token static prefix is reused, so later calls do not re-prefill it. | The same smoke tool makes a second identical call and requires its prefill cost below half the first call's prefill cost. | If it fails, `record` becomes 16.3 s; lower the answer and output caps, or disable prefix reuse and re-budget. |
| Memory stays within budget at 16,384 tokens. | Measure peak VRAM in the same smoke run. The gate target is at most 9.5 GiB; the hard design ceiling is 13.5 GiB. | Retry with q8_0 KV, budgeted at 1.20 GiB; then use the fallback model or templates. |
| The pinned `llama-cpp-python==0.3.16` loads Qwen3 GGUF and compiles JSON Schema grammars, and a CUDA `sm_75` wheel exists. | M2 load, grammar, and constrained-output smoke tests, and a wheel check for `sm_75`. | Pin the oldest later release that passes; then fallback model or templates. |
| Greedy generation and prefix reuse reproduce the same replies. | Run `harness repro`; compare after kernel and container restarts. | Disable prefix reuse for the failing call type; memoize by prompt hash. |
| Tree-sitter wheels install and parse the target languages correctly. | M2 locks wheel hashes and runs parser fixtures for each language. | Use the line-outline fallback when a grammar is absent or parse errors exceed 20% of nodes. |
| Git signals identify candidate ownership well enough to be useful. | M2 fixture bundles; M4 synthetic known-truth candidates. | Ambiguous identity contributes zero weight; require interview evidence. |
| Grader labels are useful enough for the fixed rubric. | M4 synthetic answer set: grader agreement below 80% falsifies the target; invalid JSON above 1% also fails it. | Use the fallback model; if it fails too, use templates for that call type. |
| Injection filtering catches dangerous source spans. | M5 red-team cases place instructions in every input source and check whether labels or verdicts change. | Treat a failing span as quote-only and do not pass it to the LLM. |
| Code-anchored questions distinguish an author from a README-only reader. | M5 synthetic genuine authors and bulk-copy non-authors. | Reduce the claim; retain `Inconclusive` for weak evidence and revise the bank or keys. |
| The ranking key behaves as intended. | M4 metamorphic tests: permute reports, add an evidence-free project, and lengthen text. | Fix the score key; keep free text out and use means and ratios. |

**No T4 measurement has been made on this machine.** All prefill, decode, VRAM, and call-time values above are budgets or published third-party figures. The design's 0.40 GiB CUDA allowance is an estimate, not a local result.

## Honesty, evidence, and injection

### Why `Inconclusive` comes first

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
- The verifier is planned, not implemented in M1. The design puts its foundation in M2 and final reply verification in M4.

### Prompt injection limits

- Resume text, the job description, README files, comments, string literals, commit messages, and build output are untrusted data.
- The sanitizer applies Unicode NFKC, removes zero-width and bidi controls and ANSI escapes, keeps an offset map, and replaces flagged instruction-like spans with `[REDACTED-INSTRUCTION-LIKE TEXT]` before LLM use.
- Data is enclosed in source-labelled envelopes with escaped delimiters. Closed enums constrain model output. Code computes verdicts, levels, and ranks. Quotes are checked against raw inputs.
- Injection flags are notes, not negative evidence. They do not change a verdict.
- Limit: pattern matching cannot prove that all indirect or novel instructions are caught. Red-team coverage is planned for M5. A changed label or verdict is a failure, not proof that the system is secure in general.
- Candidate code is not imported or run. Git access is read-only plumbing on `main`; hooks and fsmonitor are disabled. Docker runs with `--network none`.

## Fairness and ranking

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
| How do you fit the 20-second limit? | The planned `suggest`, `record`, and `report` calls are 5.9 s, 11.2 s, and 9.3 s against 20 s each. These are estimates pending T4 measurement. |
| How do you prove determinism? | Greedy decoding, fixed seeds and batches, sorted inputs, rounded policy values, and `harness repro` across repeated runs. |
| What exactly does `harness repro` compare? | It runs the same script twice and compares `start`, `suggest`, `record`, `notes`, and `report` replies, ignoring key order. |
| Does determinism mean the answer is correct? | No. It means the same inputs and environment should produce the same output. Calibration is a separate M4 test. |
| Why does code evidence have to be on `main`? | That is what the harness can resolve. It prevents citing an uncommitted local edit as repository proof. |
| Which evidence types can support a report? | `code`, `commit`, `build`, `answer`, `resume`, and `job_description`, each against its defined source. |
| Can the initial brief cite an answer? | No. An `answer` quote is valid only after a non-empty answer has been recorded. |
| Does the model's quote count as evidence by itself? | No. The verifier re-finds it in the raw source and drops it if it does not match. |
| Can the system fetch a repository URL or call a hosted model? | No. It reads local bundles, uses a pinned local model, and the Docker run has `--network none`. |
| Why stop at 10 questions? | The harness cap is 10 suggested and interviewer-authored questions combined. `ai_only` returns null on any stop rule; `copilot` returns null at the cap or when no candidate with EIG above `0.02` bits remains, so a scripted 10-turn run never ends early. |
| What does `question: null` mean in `ai_only` mode? | It ends the interview; the harness proceeds to `report`. In `copilot`, an interviewer may still ask an authored question. |
| How do you avoid treating a failed build as proof of non-authorship? | It can contradict a claim that the code builds or passes tests. It does not change ownership by itself. |
| Why is ranking not a weighted average? | A lexicographic key makes priority order explicit: ownership first, then job evidence. A weighted sum can hide trade-offs in opaque weights. |
| What is still unknown about fairness? | Whether the evidence and grading pipeline treats comparable candidates equally. Synthetic truth and fairness swaps are still required. |
| What is the biggest performance uncertainty? | Actual Qwen3 prefill, decode, and peak VRAM on the target T4. None has been measured on this machine. |

## Known weak points and planned mitigation

| Weak point | Planned mitigation |
| --- | --- |
| No implementation and no local T4 result yet. | M2 builds the smoke tool and forensic `start`; M5 profiles the full sample set on T4. |
| Throughput assumptions use a different published model as a reference (32 layers, `pp512` empty-KV). | M2 measures Qwen3 (36 layers) directly; reduce caps or fall back if it misses the gate. |
| Log-odds weights are initial design priors, not calibrated probabilities. | M3 produces grader outputs; M4 tests and tunes declared heuristics on synthetic truth. |
| Programmatic checks cannot establish every feature claim. | Keep unsupported claims `unverifiable`; require code-grounded interview evidence; test synthetic cases in M4. |
| Injection patterns can miss new or indirect attacks. | M5 red-team each source; do not let model labels directly set verdicts. |
| AST coverage and wheel availability are not confirmed. | M2 pins wheels and tests each grammar; retain the line-outline fallback. |
| Fairness is argued from the rank key but not proven end to end. | M4 metamorphic ranking tests; M5 swaps names, colleges, and gender terms and checks verdicts and levels. |
| EIG depends on declared likelihoods and answer keys. | M3 tests EIG, tie-breaks, stop rules, and grading; M5 validates against known-truth candidates. |
| The harness cannot judge semantic truth. | Report the distinction plainly; use human review and synthetic known-truth tests, not a clean harness run as a truth claim. |

## What I would do next: first three M2 tasks

1. **Run the T4 smoke gate first.** Build `tools/t4_smoke.py`; measure prefill, decode, peak VRAM, load time, and repeat tokens with the pinned model and runtime. This prevents prompt work on a model that cannot meet the budget. Do not call a budget a benchmark.
2. **Build the evidence contract and protocol shell.** Add evidence types, resolution, quote checks, deadline handling, and the seven-method API skeleton. Make deterministic, schema-valid fallbacks work before adding model calls. No reply builder should bypass evidence resolution.
3. **Implement deterministic forensic inputs.** Add sanitization with raw-text offsets, build and JD ingestion, safe git plumbing, tree-sitter indexing plus outline fallback, and artifact detectors. Test failed builds, `repo: null`, evidence ranges, and all six samples before claim-generation prompts.

Then add the pinned LLM path and brief generation behind those tested foundations. The smoke gate must pass before prompt engineering. Keep the heuristic registry as the only home for thresholds.

## One-screen cheat sheet

| Item | Number or rule |
| --- | --- |
| Primary model | `Qwen/Qwen3-8B-GGUF`, `Qwen3-8B-Q4_K_M.gguf` |
| Quantization / weights | Q4_K_M / 4.68 GiB |
| Context / KV | 16,384 tokens / 2.25 GiB at f16 |
| Estimated total / ceiling / headroom | 7.93 GiB / 13.5 GiB / 5.57 GiB |
| Throughput budget | 800 tok/s prefill; 25 tok/s decode; not measured here |
| `start` | 367 s planned / 600 s limit |
| `suggest` / `record` / `report` | 5.9 s / 11.2 s / 9.3 s planned |
| Per-call limit | 20 s |
| Question cap | 10 total |
| Prefix reuse gate | Second identical call costs less than half the first call's prefill; if it fails, `record` is 16.3 s and the caps must drop |
| `rank` | 600 s limit; separate process |
| Exit after `report` or `rank` | 10 s limit |
| Safe default | Missing evidence means `Inconclusive` or null, not a forced verdict |
