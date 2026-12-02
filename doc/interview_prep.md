# Milestones 1–4 interview prep

Purpose: defend the architecture in plain English. This is a speaking aid, not an implementation report. M1–M3 sections are historical; the M4 section below describes the current report, ranking and verification state.

## Milestone 4: current 60-second walkthrough

> M4 completes the evidence-backed report and deterministic ranking. For each project, the report applies the strict Inconclusive-first ladder: no repository or no graded answer stays Inconclusive; a verified whole-project denial can be Not Author; Author needs P >= 0.85, a consistent answer at level 2 or higher, resolving code or commit evidence plus a verbatim answer quote, and no open contradiction; Not Author otherwise needs P <= 0.15 plus both forensic and interview negatives. Overall Not Author wins if any project is Not Author; otherwise one Author project is enough for overall Author, and the rest are Inconclusive.
>
> Skills use the highest evidenced level per area, capped at target level plus one and 4. Job fit has one row per JD requirement in JD order and keeps the JD quote even at null; neither gets a level without a resolving repository anchor and answer quote. Manipulation flags are diagnostic only. The normal report path verifies evidence last, and `Session.report()` has a schema-valid Inconclusive fallback. `rank(job_description, reports)` is pure and stateless: ownership tier, must-have mean, three-skill mean, nice-to-have mean, repo-author share, then candidate ID; means and ratios round to four decimals. Job-fit text matches by normalized equality or token Jaccard >= 0.5. Inconclusive ranks above Not Author, and missing or duplicate job-fit entries cannot inflate a mean.
>
> The LLRs remain declared priors, not values tuned on six samples. On the CPU/template path, candidates 01–06 in both modes had no false Not Author: candidate_03 was Author and the rest Inconclusive. The 348 unit tests, 12/12 matrix runs, 12/12 repro runs and 34/34 harness checks are template-mode evidence only. A 10-turn interview used about 24 MiB and rank about 22 MiB. None of these figures is a GGUF/T4 result. The supplied T4 greedy-identity and prefix-reuse gates remain un-remeasured after the M3 runtime changes.

### Likely M4 follow-ups

| Interviewer asks | Short answer |
| --- | --- |
| Why put `Inconclusive` first? | A missing repo, no graded answer or weak evidence cannot justify either authorship claim. The ordered ladder makes absence of evidence stay uncertainty, not a negative verdict. |
| Why does `Not Author` need two channels? | A low posterior alone can reflect incomplete forensic signals. It must coincide with an interview negative, with resolving repository and answer evidence; explicit whole-project denial is a separately verified rule. |
| Why does `Author` need a consistent level-2 answer and code evidence? | A favorable prior is not proof. The candidate must explain at least one code-level fact consistently, with an answer quote and code/commit anchor, and have no open contradiction. |
| How does the rank key and its tie-break work? | Compare lexicographically: ownership tier (2/1/0), must-have mean, mean of three skills, nice-to-have mean, repo-project Author share; round means and ratios to four decimals, then sort candidate ID ascending. The earlier component always decides before a later one. |
| Why rank `Inconclusive` above `Not Author`? | Uncertainty is not an accusation. The registered tiers are Author 2, Inconclusive 1, Not Author 0, so missing evidence does not become a negative ownership score. |
| What happens to duplicate or omitted `job_fit` rows? | The first matched row fixes that JD requirement's level; later duplicates are ignored. Omitted requirements stay in the denominator as null/zero, as do levels without evidence. |
| Do the CPU measurements prove T4 gains? | No. The report/rank measurements and 24/22 MiB memory figures are template-mode only. The supplied T4 greedy-identity and prefix-reuse gates have not been re-measured after the M3 changes. |

## Milestone 3: historical 60-second walkthrough

> M3 turned the interview loop into an adaptive engine. `interviewer/engine/` now owns explicit state, Bayesian authorship and skill beliefs, a code-anchored question bank, EIG policy, bounded grading, and evidence-paired notes. `interviewer/api.py` wires it into both `copilot` and `ai_only`. The policy asks questions that reduce uncertainty; fairness gates prevent empty, short, or unsupported answers from unfairly lowering authorship. The grader can label an answer, but deterministic code caps those labels and decides the outcome. The trade-off is that conservative rules can miss valid explanations that use different wording; they are easier to audit and test than free-form model decisions.
>
> On a user-supplied Kaggle T4 run with Qwen3-8B Q4_K_M, load was 2.066 s, prefill 938.9 tok/s, decode 34.07 tok/s, and peak VRAM 7.065 GiB; all four pass their gates. Greedy identity failed at 0/1 and prefix reuse failed at 1.009 against a 0.5 maximum. M3 adds the full greedy sampler/reseeding with `flash_attn=False` on `sm_75`, plus a shared 256 MiB `LlamaRAMCache`, model reuse and reset discipline to target those failures, but neither has been re-measured on T4.
>
> On the CPU-only Python 3.12 host, 290 unittest tests and 128 pytest M3 tests passed; the 12-run template matrix passed 12/12 with zero problems/warnings, both repro checks were identical, and `harness check --run` passed 14/14. Maximum call latency was 0.371 s (`start`). A 10-turn copilot run used 23.8 MiB system RAM and rank used 22.9 MB in template mode only; `llama_cpp` did not load, so these are not GGUF RSS. A non-null-question script in `ai_only` exits 3 with the expected message that every question must be null; that is an input-contract rejection, not a failure.

### Three likely M3 follow-ups

| Interviewer asks | Short answer |
| --- | --- |
| Why use EIG and Bayesian beliefs instead of asking the model what to ask? | EIG makes each next question explainable from authorship, level and job-fit uncertainty. The model cannot choose the project or final outcome; deterministic tie-breaks keep selection reproducible. |
| How do you avoid punishing a nervous or partial answer? | Empty answers change nothing. Substantive partial/fail evidence needs at least 12 words and a code/commit anchor; fail needs a deterministic contradiction or explicit whole-project disclosure. A sentence like “I did not write the README” is not a whole-project denial. |
| Is the T4 runtime now proven deterministic and cache-efficient? | No. The supplied run failed `identical_greedy` and `prefix_reuse_ratio`. Full greedy settings/reseeding with `flash_attn=False`, plus cache/model reuse, target those failures; neither gate has been re-measured on T4. |

## Milestone 1: initial 60-second walkthrough

> This is an offline AI interviewer with seven methods: `start`, `suggest`, `asked`, `record`, `notes`, `report`, and `rank`. It checks a candidate's project claims against committed code and history, asks questions tied to that code, then reports evidence-backed findings and job fit.
>
> The core rule is that the model gives bounded labels, but deterministic code decides verdicts, levels, and ranking. Missing or weak evidence leads to `Inconclusive`, not a guess. Every evidence reference must resolve before it leaves the process.
>
> At the M1 checkpoint, this was only an architecture and T4 resource plan with no implementation code. The roadmap planned forensic `start()` for M2, an adaptive interview for M3, calibrated reports and ranking for M4, and fairness, injection resistance, reproducibility, and delivery for M5. The throughput and memory figures were budgets, not measurements from this machine.

## Milestone 2: historical 60-second walkthrough

> At M2, `start()` built a deterministic brief from a text resume, job description, build metadata and read-only repository facts. It indexed committed code with tree-sitter, inspected Git history and blame, applied detectors and heuristic thresholds, ranked the projects, then verified every evidence reference. It did not call LLM generation. The default lazy `llama` loader could run in a background thread, but the start result did not wait for it. Resume and JD sanitization preserved raw offsets; build logs were read raw at that checkpoint. Claims were conservative: only a passed deterministic check was `verified`, only a failed check was `contradicted`, and otherwise the status was `unverifiable`. A failed build could challenge a “tests pass” claim, never candidate ownership. No T4 result was available at that M2 checkpoint; the later supplied Kaggle run is summarized in the M3 section above.

### M2 implementation questions

| Interviewer asks | Short answer and code to point to |
| --- | --- |
| Why make start deterministic? | The harness gives `start` a 450 s target, but M2 does not need that budget: `interviewer/api.py` uses deterministic ingest, Git/AST analysis, claims and templates. It schedules model loading asynchronously; `start()` does not generate text. M3 `record()` may call the bounded grader. The documented start range is 0.16–0.49 s; a fresh six-candidate run measured 0.182–0.304 s with zero warnings, problems or latency violations. |
| How do you verify evidence? | `interviewer/evidence/store.py` resolves code spans, commits and build/run references; `interviewer/evidence/verify.py` removes invalid references and downgrades dependent claim statuses. `evidence_verifier.py --run DIR --kind brief|report --file PATH` re-checks a saved reply against its run. |
| What makes a claim `verified`? | `interviewer/brief/claims.py` must produce a deterministic passing check and the referenced evidence must resolve. Counts use configured tolerances; supported technology claims use code/import evidence. A model label or an unsupported feature sentence is not enough. |
| Why is a failed build not ownership evidence? | `interviewer/ingest/build.py` records build status separately from Git authorship. The failed-build check can contradict a claim that tests pass; `interviewer/analysis/identity.py` and `forensics.py` handle ownership signals. The failed build never changes authorship status by itself. |
| How do the model lock and fallback work? | `requirements.lock` is a portable `==` snapshot with no `--hash=` lines; it works on Python 3.11 (Docker) and 3.13 (Kaggle). `models.lock["runtime"]` supplies deterministic settings and pins Qwen3 plus a split-file Qwen2.5 fallback. `interviewer/llm/runtime.py` checks file size and first/last 1 MiB SHA-256 before load. Lazy `llama` falls back to `template` when unavailable. |
| What is still unmeasured? | The supplied Kaggle T4 run passed load/prefill/decode/VRAM but failed `identical_greedy` and `prefix_reuse_ratio`. The M3 sampler/reseed and RAM-cache/model-reuse changes have not been re-measured on T4. This CPU-only host has no `llama_cpp` or CUDA. |
| What do the tests cover? | 290 `unittest` tests and 128 pytest `tests/unit/test_m3_*.py` tests pass, including M3 policy, grader/fairness gates, question bank and notes. They do not establish semantic truth, model quality, or the two un-remeasured T4 gates. |

### Adapter contract to name accurately

The checked-in adapter exposes `start`, `suggest`, `asked`, `record`, `notes`, `report` and `rank`; `copilot.py:main()` reads JSON lines from stdin. It does not currently expose `ask`, `answer`, `feedback`, `suggestions`, or a `--cmd` option. This is a useful detail to clarify before describing the harness API.

## Five decisions to defend

This table records the original M1 rationale. M2 implemented forensic and evidence foundations; M3 adds the adaptive engine. The CPU-only host still cannot run the llama/CUDA path, while the supplied Kaggle T4 measurements and their two failures are recorded above.

| Decision | Why this choice | Strong challenge and answer |
| --- | --- | --- |
| Model: Qwen3-8B Q4_K_M | It is a capable 8B instruction model with 4.68 GiB weights. The planned VRAM arithmetic leaves 5.57 GiB under the 13.5 GiB ceiling. The rejected Qwen2.5-14B Q4_K_M is 8.99 GB and is budgeted at about 15–18 tok/s, which breaks the `record` target. The Qwen2.5-Coder-7B alternative is less suited to grading prose answers. | Challenge: “Is the model performance fully proven?” Answer: “No. The supplied T4 run measured 938.9 tok/s prefill, 34.07 tok/s decode and 7.065 GiB peak VRAM, all within target. Greedy identity and prefix reuse failed, and those two gates have not been re-measured after the runtime changes.” |
| Runtime: llama.cpp in process | `llama-cpp-python==0.4.9` gives one local process, full GPU offload, and a warm prompt cache for one interview at a time. vLLM plus AWQ is better for batching many requests, which this harness does not need. Transformers plus bitsandbytes is a poor fit for Turing latency. | Challenge: “Why not use vLLM or a server?” Answer: “There is one sequence, not a serving fleet. Server startup and memory reservation add cost without useful batching. llama.cpp supports the local GGUF path and schema-constrained decoding. The supplied Kaggle run measured this build, but its greedy identity and prefix reuse gates still need a new T4 run.” |
| Verdicts: deterministic log-odds over closed-enum model labels | The model labels answers and evidence relations. Code applies named log-likelihood ratios, thresholds, and evidence gates. The model cannot directly emit `Author`, a skill level, or a rank. | Challenge: “A deterministic heuristic is not calibrated truth.” Answer: “Correct. Determinism makes a decision auditable; it does not make its weights correct. M4 tests the thresholds on synthetic truth and has a zero-false-`Not Author` gate for genuine authors. Until then, the weights are declared priors and `Inconclusive` is the safe result.” |
| Questions: expected information gain over a code-anchored bank | The M3 bank builds candidates from repository spans, commits and job requirements. EIG chooses a question expected to reduce uncertainty. A fixed script can waste a question; free LLM generation can be unanchored and hard to reproduce. | Challenge: “Your answer keys could reward memorization or punish a real author who explains differently.” Answer: “That remains a quality risk. The grader uses deterministic matched keys and bounded labels, not exact prose equality. M3 unit tests cover policy and grader behavior; M4/M5 still need known-truth and fairness evaluation.” |
| Structure: tree-sitter plus line-outline fallback | Pinned grammars give symbols, imports, tests, and branches across Python, JS/TS, Java, and C/C++. A line outline keeps partial coverage when a grammar is missing or parsing is poor. Regex-only parsing misses structure; language servers add setup, builds, and network needs. | Challenge: “A fallback outline can be wrong.” Answer: “Yes. It is a degraded index, not proof. It provides question anchors only when parsing fails. M2 tests each grammar and the fallback; evidence still resolves against committed source lines.” |

## Three tough M2 follow-ups

1. **Does `verified` mean the resume claim is true?** No. It means a narrow deterministic check passed and its evidence resolved. Count checks and supported technology checks are implemented; broad feature, performance and bug-fix claims can remain `unverifiable`. Point to `interviewer/brief/claims.py`, `interviewer/evidence/verify.py`, and `interviewer/evidence/store.py`.
2. **Can a failed build prove the candidate did not write the code?** No. It only tests build-related assertions such as “tests pass.” Ownership comes from identity and Git-history signals, not build success. Point to `interviewer/ingest/build.py`, `interviewer/analysis/identity.py`, `interviewer/analysis/forensics.py`, and `interviewer/brief/claims.py`.
3. **If the T4 throughput gates pass, is the runtime fully proven?** No. The supplied Kaggle run passed load, prefill, decode and VRAM but failed greedy identity (0/1) and prefix reuse (1.009 vs <=0.5). The fixes have not been re-measured on T4. Point to `scripts/t4_smoke_gate.py` and `interviewer/llm/runtime.py`.

## Decision policy in one minute (M3 historical)

M3 implemented the following log-odds and EIG rules. M4 now applies the report thresholds and lexicographic ranking described above.

- Forensic authorship log-odds start in `[-1.0, +1.0]`. That maps to about `0.27–0.73` probability, so forensics alone cannot decide.
- Code derives one outcome, `pass`, `partial`, or `fail`, from the grader labels; fail-wins when labels conflict. Declared authorship likelihoods update the log-odds: `P(pass | author) = 0.80` and `P(pass | not author) = 0.34`; `partial` is `0.15` against `0.30`; `fail` is `0.05` against `0.36`. The registry records every threshold and weight.
- Empty answers change nothing. Level beliefs update only on a matched key, deterministic contradiction or explicit non-author disclosure. Substantive partial/fail authorship evidence requires at least 12 words and a code/commit anchor; a fail also needs contradiction or explicit whole-project disclosure.
- `Author` needs probability at least `0.85` (log-odds at least `1.735`), a consistent answer at level 2 or higher, repository evidence, and no open contradiction.
- `Not Author` needs probability at most `0.15` (log-odds at most `-1.735`) and negative signals from two channels. Otherwise use `Inconclusive`. A verified `not_author` self-disclosure is a separate explicit rule.
- Question score is `1.0 × IG_authorship + 0.7 × IG_level + 0.5 × IG_jobfit`, in bits. `IG_jobfit` is the expected entropy reduction of per-requirement coverage (`not_discussed`, `discussed`, `covered`). Sort by `(-EIG, relevance_rank, area_order, target_level, template_id, id)` after rounding EIG to 6 decimals.
- Stop at 10 questions; that cap is absolute in both modes. In `ai_only`, explicit non-author disclosure stops immediately; after at least 4 questions, also stop on the EIG/decided-belief rules or when no informative question remains. `copilot` falls back to `overview`, then `requirements_link`, and returns null only at the cap.

## Whiteboard: resource budget

This is the M1 generative-interview resource plan, not M3 T4 telemetry. The M2 `start` path measured 0.16–0.49 s against the 450 s harness target; the latest M3 CPU/template matrix peaked at 0.371 s on `start`.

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
- Memory plan: mmap the 5.03 GB Q4_K_M weights once; 256 MiB prefix cache; about 2.25 GiB f16 KV on GPU; no full duplicate weights; peak system RAM target strictly below 10 GB. T4 RSS is not measured.
- These are design estimates. The 0.40 GiB CUDA allowance is not a measurement from this machine.

### Latency arithmetic

The T4 gate targets **800 tok/s prefill** and **25 tok/s decode**. The supplied Kaggle run measured 938.9 tok/s and 34.07 tok/s respectively; this CPU-only host did not run that path. Per-call T4 latency remains a budget, not a measured result.

| Work | Arithmetic | Budget / limit |
| --- | --- | --- |
| `start` | Deterministic M2 path | **0.16–0.49 s measured**; **450 s** target; the **367 s** figure is the M1 generation-plan estimate |
| `suggest` | `1,200/800 + 96/25 + 0.5` | **5.9 s** planned; 20 s call limit |
| `record` | `2,400/800 + 192/25 + 0.5` | **11.2 s** planned; 20 s call limit |
| `report` | `1,500/800 + 160/25 + 1.0` verification | **9.3 s** planned; 20 s call limit |
| `asked`, `notes` | State update / pure function | Under 0.1 s / under 0.2 s planned; 20 s each |
| `rank` | Pure function; no model load | Under 2 s planned; 600 s limit |
| Exit after `report` or `rank` | Flush and exit | Under 1 s planned; 10 s limit |

The 35 s model-load/warm-up allowance and later generation phases are M1 estimates only. M2 `start()` loads asynchronously and does not generate; M3 `record()` can call the bounded grader, but per-call T4 latency remains unmeasured.

The implemented gate is `scripts/t4_smoke_gate.py`. It uses a roughly 4,096-token static prefix, measures prefill and prefix reuse, and samples VRAM during the second call. It labels mock output `measurement: false`; the `llama` path exits 3 when the backend is unavailable. The CPU-only host has no T4 result; the supplied Kaggle T4 run is described in the M3 walkthrough above. The 0.40 GiB CUDA allowance remains an estimate, not measured RSS.

## Falsifiability: assumptions and fallback

| Unverified assumption | Test that can falsify it | Planned fallback |
| --- | --- | --- |
| Qwen3-8B Q4_K_M meets the T4 throughput targets. | Supplied run measured 938.9 tok/s prefill and 34.07 tok/s decode; both pass. | Keep template fallback available; rerun after runtime changes before broader claims. |
| The roughly 4,096-token static prefix is reused, so later calls do not re-prefill it. | Supplied run measured ratio 1.009 against a <=0.5 target (fail); not re-measured after cache/model reuse changes. | Verify the shared 256 MiB RAM cache and reset discipline on a T4. |
| Memory stays within budget at 16,384 tokens. | Supplied run measured 7.065 GiB peak VRAM (pass); system RSS is not measured. | Use the alternate pinned model or templates if a later run exceeds target. |
| `llama-cpp-python==0.4.9` loads Qwen3 GGUF on the target. | Supplied run measured 2.066 s load on Python 3.13/CUDA 13.0; schema-grammar quality is not established by that smoke gate. | Use the pinned fallback model or template mode if loading or generation fails. |
| Greedy generation reproduces identical output. | Supplied run measured `identical_greedy=0/1` (fail); not re-measured after sampler/reseed and `flash_attn=False` changes. | Rerun the gate and inspect token ID/text-fragment diagnostics. |
| Tree-sitter wheels install and parse the target languages correctly. | Unit fixtures cover target languages; Python 3.11/3.13 install portability is separate from target-GPU behavior. | Use the line-outline fallback when a grammar is absent or parse errors exceed 20% of nodes. |
| Git signals identify candidate ownership well enough to be useful. | M2 fixture bundles; M4 synthetic known-truth candidates. | Ambiguous identity contributes zero weight; require interview evidence. |
| Grader labels are useful enough for the fixed rubric. | M4 synthetic answer set: grader agreement below 80% falsifies the target; invalid JSON above 1% also fails it. | Use the fallback model; if it fails too, use templates for that call type. |
| Injection filtering catches dangerous source spans. | M5 red-team cases place instructions in every input source and check whether labels or verdicts change. | Treat a failing span as quote-only and do not pass it to the LLM. |
| Code-anchored questions distinguish an author from a README-only reader. | M5 synthetic genuine authors and bulk-copy non-authors. | Reduce the claim; retain `Inconclusive` for weak evidence and revise the bank or keys. |
| The ranking key behaves as intended. | M4 tests permute reports, add evidence-free projects, lengthen prose, and duplicate job-fit entries; none can improve rank. | Fix the score key; keep free text out and use means and ratios. |

**No T4 measurement has been made on this CPU-only machine.** It has no CUDA tools and no `llama_cpp`. The user supplied a separate Kaggle T4 result: load, prefill, decode and VRAM gates pass; greedy identity and prefix reuse fail and have not been re-measured. The design's 0.40 GiB CUDA allowance and actual T4 RSS remain unmeasured.

## Honesty, evidence, and injection

### Why `Inconclusive` comes first

M3 updates interview beliefs; M4 now assembles evidence-gated verdicts, skills and job fit. Missing or weak evidence still yields `Inconclusive` or null rather than a forced claim.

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
- M3 scans candidate answers, resume, build logs, repository files (including README/comments), and commit messages (subject and body) for manipulation signals. JD text is employer-controlled and is not flagged as candidate manipulation.
- Flagged content remains quoted evidence, never model instruction. Notes surface manipulation text verbatim with resolvable `answer`/`resume`/`build`/`code`/`commit` evidence. A shared 40-item cap applies, and manipulation notes are not sliced off by the unclear-note cap.
- Flags do not change authorship by themselves. Candidate code is not imported or run. Git access is read-only plumbing on `main`; hooks and fsmonitor are disabled.
- Limit: pattern matching cannot prove that all indirect or novel instructions are caught. Red-team coverage is planned for M5. A changed label or verdict is a failure, not proof that the system is secure in general.
- Docker runs with `--network none`.

## Fairness and ranking

`interviewer/ranking/rank.py` now applies the M4 lexicographic score key without free text or an LLM. The key puts ownership first, then JD fit and evidenced skills; the final candidate-ID tie-break is ascending.

- The rank key is lexicographic: ownership tier; mean must-have job-fit level; mean of the three skill levels; mean nice-to-have level; share of repository projects marked `Author`; candidate id as final tie-break.
- The key has no free-text field. Fluency and resume length cannot directly increase a score.
- Means and a share, rather than counts or sums, avoid rewarding a candidate only for listing more projects.
- `Inconclusive` is above `Not Author`. Missing evidence does not become a negative ownership score.
- The output reason is a deterministic template, not an LLM comparison.
- This is a design argument, not a demonstrated fairness result. It does not prove equal treatment across backgrounds or equal access to interview evidence. M4 adds synthetic-truth and ranking metamorphic checks; those do not establish equal treatment across backgrounds or equal access to interview evidence. M5 still needs fairness swaps and red-team tests.

## Likely interviewer questions

| Question | Short answer |
| --- | --- |
| What does the harness validate? | Reply format, protocol behavior, limits, and resolvable evidence. It does not validate truth or semantic support. |
| What does “protocol clean” mean? | Exit 0, zero warnings, and `harness repro` exit 0. It is not a quality or fairness certificate. |
| Why not have the LLM write `Author` or `Not Author`? | Model labels can be injected and are not calibrated. Code applies declared rules and evidence gates. |
| Why allow `Inconclusive` instead of forcing a decision? | Missing or mixed evidence cannot justify a forced verdict. The report can state what remains unknown. |
| How do you fit the 20-second limit? | M1's 5.9 s, 11.2 s, and 9.3 s are still budgets, not measured T4 call latencies. The supplied T4 run passes prefill/decode throughput; the CPU/template matrix peaked at 0.371 s on `start`. No llama/GPU path ran on the CPU host. |
| How do you prove determinism? | The CPU/template harness repro was identical in both modes. The supplied T4 run failed greedy identity (0/1); M3 applies the full greedy sampler and reseed, but that gate has not been re-measured on T4. |
| What exactly does `harness repro` compare? | It runs the same script twice and compares `start`, `suggest`, `record`, `notes`, and `report` replies, ignoring key order. |
| Does determinism mean the answer is correct? | No. It means the same inputs and environment should produce the same output. M4’s six-candidate template sample had no false `Not Author`, but that is a narrow test result, not general truth or fairness proof. |
| Why does code evidence have to be on `main`? | That is what the harness can resolve. It prevents citing an uncommitted local edit as repository proof. |
| Which evidence types can support a report? | `code`, `commit`, `build`, `answer`, `resume`, and `job_description`, each against its defined source. |
| Can the initial brief cite an answer? | No. An `answer` quote is valid only after a non-empty answer has been recorded. |
| Does the model's quote count as evidence by itself? | No. The verifier re-finds it in the raw source and drops it if it does not match. |
| Can the system fetch a repository URL or call a hosted model? | No. It reads local bundles, uses a pinned local model, and the Docker run has `--network none`. |
| Why stop at 10 questions? | It is the implemented cap in both modes. `ai_only` also stops after its four-question minimum when the EIG/decision rules apply, and stops immediately on explicit non-author disclosure. |
| What does `question: null` mean in `ai_only` mode? | The engine has no suitable next question or a stop rule applies. `copilot` instead falls back to `overview`, then `requirements_link`, and returns null at the cap. |
| How do you avoid treating a failed build as proof of non-authorship? | It can contradict a claim that the code builds or passes tests. It does not change ownership by itself. |
| Why is ranking not a weighted average? | The implemented M4 key is lexicographic to make priority order explicit: ownership, must-have fit, skills, nice-to-have fit, author share, then candidate ID. |
| What is still unknown about fairness? | Whether the evidence and grading pipeline treats comparable candidates equally. Synthetic truth and fairness swaps are still required. |
| What is the biggest performance uncertainty? | The supplied T4 run measured prefill, decode and VRAM within target, but greedy identity and prefix reuse failed. Neither has been re-measured after the M3 runtime changes; T4 system RSS is also unmeasured. |

## Known weak points and planned mitigation

| Weak point | Planned mitigation |
| --- | --- |
| Two T4 gates still fail after the supplied run. | Rerun `scripts/t4_smoke_gate.py` after sampler/reseed and cache/model reuse changes; mock output is not a measurement. |
| The T4 measurement is one run/environment, not general performance evidence. | The supplied Kaggle run measured Qwen3 (36 layers) at 938.9 tok/s prefill, 34.07 decode, and 7.065 GiB VRAM; repeat on target hardware after changes. |
| Log-odds weights are declared heuristics, not calibrated probabilities. | M3 implements bounded grader outputs; M4 exercises the ladder against synthetic truth but retains the LLRs as declared priors rather than tuning them on the six sample candidates. |
| Programmatic checks cannot establish every feature claim. | Keep unsupported claims `unverifiable`; require code-grounded interview evidence; test synthetic cases in M4. |
| Injection patterns can miss new or indirect attacks. | M5 red-team each source; do not let model labels directly set verdicts. |
| Tree-sitter grammar fixtures and locks are covered, but target-GPU wheel behavior is not measured. | Keep the line-outline fallback; separately verify CUDA wheel/model compatibility on T4. |
| Fairness is argued from the rank key but not proven end to end. | M4 metamorphic ranking tests; M5 swaps names, colleges, and gender terms and checks verdicts and levels. |
| EIG depends on declared likelihoods and answer keys. | M3 tests EIG, tie-breaks, stop rules, and grading; M4/M5 still need known-truth and fairness evaluation. |
| The harness cannot judge semantic truth. | Report the distinction plainly; use human review and synthetic known-truth tests, not a clean harness run as a truth claim. |

## Milestone 2 delivery summary (historical)

1. The deterministic `start` and evidence verifier were implemented; evidence failures downgrade claims rather than upgrading them.
2. Resume/JD sanitization, deterministic claim checks, Git/AST forensics, relevance and brief assembly were implemented. M3 later added injection-source scanning and BM25 relevance.
3. At the M2/M3 checkpoints, the LLM runtime and T4 gate existed, but this host could not run llama. The historical M3 CPU-only suites passed 290 unittest tests and 128 pytest M3 tests; M4 now passes the 348-test unit suite. These tests do not prove semantic truth or GPU behavior. The separate user-supplied Kaggle T4 result is summarized in the historical M3 walkthrough.

## One-screen cheat sheet

| Item | Number or rule |
| --- | --- |
| Primary model | `Qwen/Qwen3-8B-GGUF`, `Qwen3-8B-Q4_K_M.gguf` |
| Runtime | `llama-cpp-python==0.4.9`; `flash_attn=False` on `sm_75`; greedy `temperature=0`, `top_k=1`, `top_p=1.0`, repeat penalty 1.0, seed 0 |
| Dependency lock | Portable `==` snapshot, no `--hash=` lines; Python 3.11 Docker and Python 3.13 Kaggle |
| Quantization / weights | Q4_K_M / 4.68 GiB |
| Context / KV | 16,384 tokens / 2.25 GiB at f16 |
| Estimated total / ceiling / headroom | 7.93 GiB / 13.5 GiB / 5.57 GiB |
| Supplied T4 metrics | Load 2.066 s; prefill 938.9 tok/s; decode 34.07 tok/s; peak VRAM 7.065 GiB (all pass) |
| T4 failures | `identical_greedy` 0/1; `prefix_reuse_ratio` 1.009 (target <=0.5); not re-measured after M3 fixes |
| `start` | 0.16–0.49 s measured / 450 s target; 367 s was the M1 generation-plan estimate |
| CPU/template verification | 348 unit tests pass; 12/12 matrix and 12/12 repro exit 0 with zero warnings; 34/34 harness checks exit 0; rank twice byte-identical |
| Template-mode memory | 10-turn interview: about 24 MiB; rank: about 22 MiB. No `llama_cpp` loaded; not GGUF RSS |
| AI-only input contract | Non-null-question script exits 3 with “every question must be null”; expected harness rejection, not a failure |
| `suggest` / `record` / `report` | 5.9 s / 11.2 s / 9.3 s planned |
| Per-call limit | 20 s |
| Question cap | 10 total |
| Prefix reuse gate | Supplied run 1.009 (fails <=0.5); M3 shared 256 MiB RAM cache and model reuse target the failure |
| `rank` | M4 pure stateless report scorer; ownership-first lexicographic key, evidence-defensive levels/verdicts, and deterministic reason |
| Exit after `report` or `rank` | 10 s limit |
| Safe default | Missing evidence means `Inconclusive` or null, not a forced verdict |
