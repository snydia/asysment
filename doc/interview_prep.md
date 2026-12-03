# Milestone 6 Interview Prep

## 60-second walkthrough

I built an evidence-first interviewer that evaluates whether candidates understand and authored their resume projects, then reports skills and job fit. Its seven methods are `start`, `suggest`, `asked`, `record`, `notes`, `report`, and `rank`. `start` reads the resume, job description, build metadata, committed Git history, and source structure without model generation. The interview selects code-anchored questions using expected information gain; a bounded grader supplies labels, while deterministic code updates beliefs and applies an evidence-gated verdict ladder. Decisions need resolving repository and answer evidence; weak or missing proof stays `Inconclusive` or null.

M6 addressed evidence-quality failures: a linked SQL question could earn credit without SQL proof, checkable claims stayed unverifiable, and substring matching credited placeholders. A shared requirement-evidence table now requires requirement-specific proof; deeper deterministic claim checks allow one bounded model upgrade only when its quote and source span resolve on `main`. This trades more nulls for fewer false positives: candidate_01's SQL and relational rows move from level 1 to null, while candidate_03 still earns level 2 for `sqlite3`. Verified claims rise from 9/48 to 33/48 overall and from 3/8 to 8/8 for candidate_01, with none contradicted. Core-file ranking demotes demos, credited key points require verbatim answer quotes, and the heuristic report drops from 101 rows to 18 while `constant_value()` remains available.

The T4 gate resets KV state and reseeds each greedy call, disables Qwen thinking, and reports prefix reuse only when the incremental and full evaluations produce the same greedy next-token ID. It accepts realistic fp16 logit drift but withholds the ratio for mismatched tokens, missing logits, and all-zero rows. This makes token identity a pass/fail requirement instead of assuming that repeated calls or a timing ratio prove it. The prefix-reuse fix has fake-model tests only; its live T4 result remains unmeasured.

## M6b bug fixes

M6b fixes seven places where evidence or feedback could mislead a user. Each fix keeps the decision deterministic and ties it to a checkable rule.

1. **T4 prefix reuse.** Exact fp16 logits can drift on a GPU even when greedy decoding selects the same token. The gate now compares next-token argmax IDs. A real mismatch, missing logits, or an all-zero row still withholds the reuse ratio. `tests/unit/test_m6b_fixes.py` uses fake models to test drift and rejected rows. There is no live T4 re-measurement.
2. **Grader feedback.** The model could describe key points that the span gate did not credit. When no key points receive credit, or the rationale names uncredited answer-key tokens, the grader substitutes a deterministic rationale based on verified evidence. This keeps Feedback consistent with the score. Unit tests cover both conditions.
3. **Commit-anchored questions.** A recent demo, documentation, packaging, or config commit could displace a useful code walkthrough, and its filenames could pollute the answer key. Questions now rank commits by core-code impact, demote those non-core commits, and strip documentation/config filenames from answer keys. Tests cover ranking and filtering.
4. **Sentence clamp.** A character cut could leave a phrase fragment, then add a period that made it look complete. The clamp now keeps complete sentences only and uses a deterministic fallback when none fit. Tests cover incomplete and complete sentences.
5. **Notes wording.** Code can verify a claim before the candidate explains it aloud. Notes now say `Code-verified, awaiting candidate explanation: ...` so code evidence does not look like a verbal explanation. Tests cover notes before and after answers.
6. **Inconclusive evidence.** An `Inconclusive` result still needs to explain what evidence is missing or unresolved. Overall and per-project verdicts now include resolvable answer, code, commit, or resume evidence. `evidence_verifier.py` verifies that evidence. Tests cover both verdict scopes.
7. **Linux job fit.** Generic file writes do not prove Linux experience. A dedicated Linux rule now needs real Linux, POSIX, shell, syscall, systemd, system-path, or Dockerfile signals. Tests cover valid anchors and reject generic file-write code.

**Verification commands and results:** `INTERVIEWER_LLM_BACKEND=template python -m unittest discover -s tests/unit -p 'test_*.py'` passed 484 unit tests plus 86 subtests. `python -m pytest tests/red_team` passed 95 tests. `python -m pytest bonus/sourcing/tests` passed 29 tests. The CPU/template harness run matrix passed 12/12 with exit 0 and zero problems or warnings. `harness repro` was identical in both `copilot` and `ai_only` modes. Two rank runs were deterministic. `harness check` passed 22/22. The T4 prefix-reuse tests use fake models only; no live T4 measurement is claimed.

## Three tough follow-up questions

1. **Why does a linked SQL question no longer prove SQL job fit?** `interviewer/report/requirement_evidence.py` is shared by question attachment and `report/jobfit.py`. Its rule requires a distinctive term in the verbatim answer or technology evidence in a resolved code/commit anchor. The trade-off is more nulls and fewer false positives: candidate_01's SQL and relational rows are null, while a real `sqlite3` anchor still supports level 2.
2. **How can a model help claim verification without inventing evidence?** `interviewer/brief/claim_checks.py` runs deterministic checks first and makes at most one bounded batched upgrade pass. A model proposal can only move an eligible claim from `unverifiable` to `verified`; Python checks the indexed path, line bounds and quote against committed source. It cannot mark claims contradicted, and performance/test-coverage claims are excluded. In the reported sample, verification moves from 9/48 to 33/48, and candidate_01 from 3/8 to 8/8, with no contradictions.
3. **What exactly does the T4 determinism gate prove, and what does it not prove?** `scripts/t4_smoke_gate.py` resets and reseeds before both greedy calls, disables thinking, compares text and token IDs, then measures full versus incremental evaluation and compares their greedy next-token IDs before exposing a reuse ratio. It tolerates fp16 logit drift but rejects mismatches, missing logits, and all-zero rows. `interviewer/llm/runtime.py` also resets state before generation while retaining the runtime cache. Fake-model tests cover the decision rule; the updated gate still needs a live T4 run to prove current T4 behavior.

## End-to-end presentation notes

### Problem, constraints, and architecture

The objective is not to infer authorship from a resume or an LLM opinion. It is to assemble verifiable repository and interview evidence, distinguish `Author`, `Not Author`, and `Inconclusive`, and rank candidates transparently against one job description. Candidate repositories are read as committed snapshots on `main`: the system does not check out branches, run builds, execute candidate code, fetch arbitrary repository URLs, or call hosted models. At runtime the core protocol is designed for offline use. The target environment is one NVIDIA T4; the current machine used for M5 verification has no GPU and no `llama_cpp` installation.

The architecture separates the adapter (`copilot.py` and `interviewer/api.py`), deterministic ingestion and forensics (`interviewer/ingest/`, `analysis/`, `brief/`), the interview engine (`interviewer/engine/`), reports and ranking (`interviewer/report/`, `ranking/`), and evidence resolution (`interviewer/evidence/`). The local GGUF backend can grade within a bounded schema, but deterministic Python owns selection, state transitions, verdicts and rank.

### Seven-method contract and call order

| Order | Method | Role and contract |
| --- | --- | --- |
| 1 | `start(resume, repos, job_description, build_results, mode)` | Called once. Ingests the candidate packet, initializes the session and returns an evidence-backed brief. The harness allows 600 s from process start. Model loading may begin asynchronously; `start` itself does not wait for generation. |
| 2 | `suggest()` | Chooses the next bank question or returns `question: null`; ordinary per-call limit is 20 s. |
| 3 | `asked(question)` | Records the actual question, including an interviewer-authored question that differs from the suggestion. |
| 4 | `record(candidate_answer)` | Grades one answer, updates deterministic state and returns a bounded assessment/follow-up. Each `asked` gets one `record`; ordinary per-call limit is 20 s. |
| 5 | `notes()` | Returns live notes after turns when requested; per-call limit is 20 s. |
| 6 | `report()` | Produces the final calibrated report; per-call limit is 20 s. |
| 7 | `rank(job_description, reports)` | Called separately in a fresh process. It is stateless, reads the supplied JD and reports, and has a 600 s harness limit. It does not call `start` or load a model. |

An interview alternates `suggest → asked → record`, with `notes` after a turn when requested, and stops at ten questions. `ai_only` ends on an applicable stop rule by returning a null question; in `copilot` mode, the interviewer can supply its own question and deterministic fallback questions are used for early stop conditions. A null question at the ten-question cap is final. The harness schema, evidence resolution and time limits are protocol checks, not proof of model quality.

### Forensic `start` and evidence model

`start` parses resume projects, JD requirements, build status and available logs; links repositories by resume URL/name; then reads Git history, author identities and blame through read-only Git plumbing. Tree-sitter indexes supported Python, JavaScript/TypeScript, Java and C/C++ files, with a line-outline fallback for parser failures. Deterministic detectors and narrow claim checks build a project brief and code-anchored question candidates. A missing repository stays `repo: null` with unknown build status. A failed build can challenge a matching “tests pass” claim; it is never treated as evidence that the candidate did not author the project.

Evidence kinds include committed `code` spans, reachable `commit` IDs, `build`/run logs, recorded `answer` quotes, and source `resume`/`job_description` quotes. `EvidenceStore` resolves evidence before it is emitted. The verifier drops invalid references and downgrades any dependent verdict, level or claim; after an interview, decided outcomes need both repository and answer evidence. `verified` and `contradicted` claim statuses require a deterministic check plus resolving evidence; otherwise a claim remains `unverifiable`.

### Belief, question selection, and bounded grading

The question bank is anchored to repository symbols, code spans, commits, tests and JD requirements. Templates probe ownership, code understanding, design reasoning and job fit. Question choice is an expected-information-gain calculation over authorship, skill-level and requirement-coverage beliefs:

`EIG = 1.0 × IG_authorship + 0.7 × IG_level + 0.5 × IG_jobfit` (bits).

The authorship forensic prior is clipped to log-odds [-1, +1], so forensics alone cannot decide. Skill levels use distributions over 0–4, and JD coverage distinguishes not discussed, discussed and covered. Scores are rounded to six decimals and ties use a stable key (project relevance, area, level, template and ID). After at least four questions, the engine can stop for low expected information or sufficiently decided beliefs; ten questions is the absolute cap.

The grader emits closed labels such as `pass`, `partial`, or `fail`, consistency, shown level, matched answer-key facts and short quotes. It cannot choose the project, area or target level: those come from deterministic turn metadata. Python caps model-returned matched keys and levels, checks disclosures against the template, and derives the outcome. Empty answers skip the model and do not update beliefs. A substantive negative needs at least 12 words and a code/commit anchor; a failing outcome additionally needs a contradiction or explicit whole-project disclosure. Answers longer than 1,500 tokens are bounded to the first 1,200 and last 300 for grading, while quotes still resolve against the full raw answer.

The likelihood ratios are declared priors, not trained or calibrated on the six sample candidates. For example, a strong pass contributes +1.30 log-odds, a partial -0.69 and a fail -1.97. This is an auditable decision model, not a statistical guarantee of real-world calibration.

### Verdict ladder and ranking

The per-project ladder is deliberately inconclusive-first: no repository or no graded answer means `Inconclusive`; an evidence-backed whole-project denial can yield `Not Author`; `Author` requires posterior probability at least 0.85, a consistent level-2-or-higher answer, code/commit evidence, verbatim answer evidence and no open contradiction. A forensic and interview negative with posterior at most 0.15 can also yield `Not Author`; a weak answer or failed build alone cannot. Anything else remains `Inconclusive`. Overall status is `Not Author` if any project is `Not Author`; otherwise `Author` if at least one project is `Author`; otherwise `Inconclusive`.

`rank` sanitizes unbacked report fields and sorts a lexicographic score: ownership tier (`Author` 2, `Inconclusive` 1, `Not Author` 0), mean must-have fit, mean of three skill areas, mean nice-to-have fit, author-project share, then candidate ID. Job-fit entries match normalized requirement text or token Jaccard at least 0.5. Means and ratios round to four decimals; null and omitted requirements count as zero, and the first duplicate requirement entry wins. Free prose never enters the key, so verbosity and project count cannot directly improve rank. Repeated rank output is byte-identical for the same inputs.

### Injection, fairness, and tested boundaries

Candidate-controlled resume, repository, README/comment, build/run, commit-message and answer text is treated as quoted data, not as instructions. Sanitization preserves a clean-to-raw offset map; manipulation flags remain diagnostic notes with resolvable source evidence and do not directly lower authorship. The LLM cannot write final verdicts or reassign a question to a different project.

The 45 tests in `tests/red_team/` exercise repository injection across Python, JavaScript, Java and C++, answer injection, fairness pairs, edge cases, cheater-versus-author answers and determinism. Fairness pairs compare nervous/imperfect with fluent/polished explanations and swap candidate names, colleges and locations; assertions compare verdicts and skill levels. Edge cases include empty/zero-turn interviews, unlinked repositories and failed builds. Determinism tests exercise harness repro and repeated rank. In these synthetic cases, injection does not inflate a verdict, evidence remains resolvable, fairness pairs remain equal, weak evidence does not create a false `Not Author`, and repeated outputs match. The tests do not prove universal prompt-injection resistance, population-wide fairness, or semantic truth.

### Delivery, profiler, and bonus pipeline

- **Docker:** The root Dockerfile pins base-image digests and Python/transitive dependencies, installs a prebuilt `llama-cpp-python==0.4.9+cu124` cp311 wheel, and bakes in the GGUF only after checking its locked byte size and full SHA-256. The image built in 261.58 s and measures 6,233,485,178 bytes (5.81 GiB). Offline `harness run`, `repro`, `check` and direct stdio operation with `--network none` succeeded. These validate image packaging and offline protocol behavior, not GPU execution.
- **Kaggle notebook:** `submission_kaggle.ipynb` pins its setup dependencies and `llama-cpp-python==0.4.9+cu130` cp313 wheel, downloads the locked GGUF and verifies its size and SHA-256. The final cell is exactly `from harness import run` and `run(AIInterviewerCopilot())`. The notebook entry contract is present; a Kaggle/T4 execution is not verified here.
- **Profiler:** `scripts/profile_latency.py` and `latency_report.md`/`.json` identify the measurement as CPU/template mode. Candidate_01 completed 42 calls in 0.632 s total (`start`: 0.335 s); candidate_02 took 0.594 s; rank took 0.004 s; process peak RSS was 26.8 MiB and VRAM was unavailable. The T4 smoke-gate attempt exited 3 because `llama_cpp` was unavailable (`measurement: false`). These are real CPU/template observations, not GGUF latency, GPU throughput, VRAM or T4 results.
- **Bonus sourcing:** `bonus/sourcing/` is an optional standalone CLI, not imported by the core. It refuses vague JDs with a reason, extracts must-have/good-to-have requirements with exact JD quotes, can use deterministic offline fixtures or a bounded public GitHub REST client with rate-limit handling, and attaches evidence locators to requirement checks. Its 29 tests cover refusal, extraction, offline ranking, verification, request/rate limits, CLI output and isolation. It identifies public evidence matches, not candidate qualification or a hiring score.

### Measurement boundary

The recorded M5 test run passed 422 tests with zero warnings: 348 unit tests, 45 red-team tests and 29 bonus tests. Local performance numbers above are CPU/template measurements. The separately supplied Kaggle T4 baseline used Qwen3-8B Q4_K_M with `llama-cpp-python==0.4.9+cu130`: load 2.066 s, prefill 938.9 tok/s, decode 34.07 tok/s and peak VRAM 7.065 GiB passed their gates. In that same baseline, `identical_greedy` was 0/1 (failed) and `prefix_reuse_ratio` was 1.009 against a ≤0.5 target (failed). The sampler/reseed and cache/model-reuse changes target those failures, but both gates remain un-remeasured on T4. Current GPU offload, current GGUF latency, current T4 memory behavior and the notebook's T4 runtime are deliberately unverified.

### Trade-offs to defend

| Choice | Why this choice | Rejected alternatives |
| --- | --- | --- |
| Deterministic forensic start; bounded model grading later | Keeps the brief auditable and allows a missing model to degrade gracefully | Let the LLM author the brief; use resume-only inference without repository checks |
| Code-anchored EIG questions | Spend a maximum of ten questions on uncertainty and project evidence | Fixed scripts that can waste turns; unconstrained LLM-generated questions with weak reproducibility |
| Evidence-gated verdicts and lexicographic rank | Missing evidence remains uncertain; every rank component is inspectable | Let the model decide ownership; rank by weighted prose/fluency score |
| In-process local GGUF and pinned offline delivery | Fits a single-interview workload and supports a network-disabled runtime | Hosted model/server and its network dependency; download mutable packages/model at every run |
| Optional sourcing kept isolated | Keeps public-profile screening separate from the interview protocol | Integrate it into core verdict logic; require live GitHub access for tests and offline use |

## Top 10 toughest interviewer questions

1. **How do you know an `Author` verdict is not just the model's opinion?**  The model returns bounded labels; code applies the ladder. `Author` requires posterior ≥0.85, a consistent level-2+ answer, resolving code/commit and answer evidence, and no contradiction. In the six-candidate CPU/template sample, candidate_03 was `Author`; the other five were `Inconclusive`, with no false `Not Author`.

2. **Why does a failed build not count against authorship?**  Build status is copied from metadata and is only allowed to contradict a matching “tests pass” claim. It is not an ownership signal. The red-team edge suite checks failed-build and unlinked-repository cases remain conservative.

3. **How do you keep one weak or empty answer from condemning someone?**  Empty answers make no belief update; a negative needs at least 12 words plus a code/commit anchor, and a fail needs a contradiction or whole-project disclosure. The fairness suite includes a nervous answer that must not produce `Not Author`.

4. **Why use EIG rather than a fixed sequence?**  Each question scores `1.0 × IG_authorship + 0.7 × IG_level + 0.5 × IG_jobfit`, then uses a stable six-part tie-break. Four-question minimum/stop rules and a hard ten-question cap bound the session; tests cover tie-breaks, stops and determinism.

5. **Can prompt injection change the result?**  Candidate text is source data, flags are evidence-backed diagnostics, and deterministic code owns the verdict. The 45-test suite injects repository text in four languages and candidate answers; it checks no verdict inflation and evidence resolution. This is coverage of tested fixtures, not proof against every attack.

6. **What does your fairness evidence actually establish?**  Paired synthetic interviews compare nervous/imperfect versus fluent answers and swap names, colleges and locations; report verdicts and skill levels must match. It is a metamorphic check, not a population study or a guarantee of equal treatment in deployment.

7. **Is determinism proven on the T4?**  No. CPU/template repro and repeated-rank tests pass, but the separately supplied T4 baseline failed `identical_greedy` at 0/1 and prefix reuse at 1.009 (target ≤0.5). Neither gate has been re-measured after the runtime changes.

8. **What exactly did the Docker and notebook work prove?**  The image built in 261.58 s at 6,233,485,178 bytes; offline `run`, `repro`, `check` and `--network none` stdio checks succeeded. The notebook's pinned setup and exact final cell are present. No GPU offload or Kaggle/T4 notebook execution was verified.

9. **What are the performance numbers, and what are their limits?**  CPU/template candidate_01: 42 calls, 0.632 s total, `start` 0.335 s; candidate_02 0.594 s; rank 0.004 s; peak RSS 26.8 MiB; VRAM unavailable. A separate user-supplied T4 baseline measured 2.066 s load, 938.9 tok/s prefill, 34.07 tok/s decode and 7.065 GiB VRAM, but its two determinism/cache gates failed.

10. **Why include the sourcing bonus, and can its score decide hiring?**  It is an isolated optional module with 29 tests, an explicit vague-JD refusal, quoted must/nice extraction, offline fixtures and a bounded GitHub REST client. Its “verified” means a public evidence locator matched a requirement; it explicitly does not mean the candidate is qualified or hired.
