# Interview Prep: Milestones 6–8

## 60-second walkthrough

I built an evidence-first interviewer that evaluates whether candidates understand and authored their resume projects, then reports skills and job fit. Its seven methods are `start`, `suggest`, `asked`, `record`, `notes`, `report`, and `rank`. `start` reads the resume, job description, build metadata, committed Git history, and source structure without model generation. The interview selects code-anchored questions using expected information gain; a bounded grader supplies labels, while deterministic code updates beliefs and applies an evidence-gated verdict ladder. Decisions need resolving repository and answer evidence; weak or missing proof stays `Inconclusive` or null.

M6 addressed evidence-quality failures: a linked SQL question could earn credit without SQL proof, checkable claims stayed unverifiable, and substring matching credited placeholders. A shared requirement-evidence table now requires requirement-specific proof; deeper deterministic claim checks allow one bounded model upgrade only when its quote and source span resolve on `main`. This trades more nulls for fewer false positives: candidate_01's SQL and relational rows move from level 1 to null, while candidate_03 still earns level 2 for `sqlite3`. Verified claims rise from 9/48 to 33/48 overall and from 3/8 to 8/8 for candidate_01, with none contradicted. Core-file ranking demotes demos, credited key points require verbatim answer quotes, and the heuristic report drops from 101 rows to 18 while `constant_value()` remains available.

The T4 gate resets KV state and reseeds each greedy call, disables Qwen thinking, and reports prefix reuse only when the incremental and full evaluations produce the same greedy next-token ID. It accepts realistic fp16 logit drift but withholds the ratio for mismatched tokens, missing logits, and all-zero rows. The final T4 run (Qwen3-8B-Q4_K_M.gguf, generated 2026-12-04T12:39:11Z) passes all six gates: load 2.239 s, prefill 981.969 tok/s, decode 27.874 tok/s, peak VRAM 7.065 GiB, identical greedy 1, and prefix reuse ratio 0.013. Fake-model tests still cover the gate's decision logic; the live measurement is in `latency_report.md`.

## M6b bug fixes

M6b fixes seven places where evidence or feedback could mislead a user. Each fix keeps the decision deterministic and ties it to a checkable rule.

1. **T4 prefix reuse.** Exact fp16 logits can drift on a GPU even when greedy decoding selects the same token. The gate now compares next-token argmax IDs. A real mismatch, missing logits, or an all-zero row still withholds the reuse ratio. `tests/unit/test_m6b_fixes.py` uses fake models to test drift and rejected rows. The final T4 report records `prefix_reuse_ratio=0.013` (target `<=0.5`) and `identical_greedy=1`; both gates pass.
2. **Grader feedback.** The model could describe key points that the span gate did not credit. When no key points receive credit, or the rationale names uncredited answer-key tokens, the grader substitutes a deterministic rationale based on verified evidence. This keeps Feedback consistent with the score. Unit tests cover both conditions.
3. **Commit-anchored questions.** A recent demo, documentation, packaging, or config commit could displace a useful code walkthrough, and its filenames could pollute the answer key. Questions now rank commits by core-code impact, demote those non-core commits, and strip documentation/config filenames from answer keys. Tests cover ranking and filtering.
4. **Sentence clamp.** A character cut could leave a phrase fragment, then add a period that made it look complete. The clamp now keeps complete sentences only and uses a deterministic fallback when none fit. Tests cover incomplete and complete sentences.
5. **Notes wording.** Code can verify a claim before the candidate explains it aloud. Notes now say `Code-verified, awaiting candidate explanation: ...` so code evidence does not look like a verbal explanation. Tests cover notes before and after answers.
6. **Inconclusive evidence.** An `Inconclusive` result still needs to explain what evidence is missing or unresolved. Overall and per-project verdicts now include resolvable answer, code, commit, or resume evidence. `evidence_verifier.py` verifies that evidence. Tests cover both verdict scopes.
7. **Linux job fit.** Generic file writes do not prove Linux experience. A dedicated Linux rule now needs real Linux, POSIX, shell, syscall, systemd, system-path, or Dockerfile signals. Tests cover valid anchors and reject generic file-write code.

**Verification boundary:** The recorded M6b test, harness, repro, and rank results are CPU/template or fake-model checks, not T4 evidence. This documentation update does not make a new software-test count claim. Separately, the final T4 report records all six smoke gates passing, with 5,170.6 MiB peak RAM and 7,235.0 MiB peak VRAM.

## Three tough follow-up questions

1. **Why does a linked SQL question no longer prove SQL job fit?** `interviewer/report/requirement_evidence.py` is shared by question attachment and `report/jobfit.py`. Its rule requires a distinctive term in the verbatim answer or technology evidence in a resolved code/commit anchor. The trade-off is more nulls and fewer false positives: candidate_01's SQL and relational rows are null, while a real `sqlite3` anchor still supports level 2.
2. **How can a model help claim verification without inventing evidence?** `interviewer/brief/claim_checks.py` runs deterministic checks first and makes at most one bounded batched upgrade pass. A model proposal can only move an eligible claim from `unverifiable` to `verified`; Python checks the indexed path, line bounds and quote against committed source. It cannot mark claims contradicted, and performance/test-coverage claims are excluded. In the reported sample, verification moves from 9/48 to 33/48, and candidate_01 from 3/8 to 8/8, with no contradictions.
3. **What exactly does the T4 determinism gate prove, and what does it not prove?** `scripts/t4_smoke_gate.py` resets and reseeds before both greedy calls, disables thinking, compares text and token IDs, then measures full versus incremental evaluation and compares their greedy next-token IDs before exposing a reuse ratio. It tolerates fp16 logit drift but rejects mismatches, missing logits, and all-zero rows. `interviewer/llm/runtime.py` also resets state before generation while retaining the runtime cache. The final T4 report passes `identical_greedy=1` and prefix reuse at `0.013`; fake-model tests cover decision boundaries. This verifies the measured setup, not population-wide quality or every deployment environment.

## Milestone 7 walkthrough

**R1: code surprisal.** The interviewer now looks for committed source spans that stand out from the rest of the repository. A deterministic CPU score combines identifier rarity with a small set of unusual code patterns, then anchors questions to those exact lines. If an already loaded local model is available, it can rescore the selected spans by token surprisal; a fixed, whole-token mutation asks what one small change would do. The model pass is bounded and falls back to the structural ranking, so template mode stays deterministic.

**R2: de-stylised propositions.** The grader first removes filler and meta-question wording from a canonical copy, then splits substantial clauses into small technical claims. It still keeps a whitespace-normalized quote from the candidate's actual answer for each claim. A claim without a quote inside the answer cannot pass the proposition gate; some evolution and debugging claims also need token overlap with the anchored commit patch. Style does not earn points, and a failed commit check removes a claim without inventing a contradiction.

**R3: three hypotheses and active falsification.** The belief state keeps the existing probability of authorship, then divides the remaining probability between a reader and an AI-assisted author. Ordinary answers update that split using registered likelihoods; repository-specific quirk questions can separate the two cases more strongly. The policy scores expected information gain and can stop an `ai_only` interview when every remaining answer to every eligible question would leave all already-decided repository verdicts unchanged.

## Milestone 7 interviewer Q&A

1. **Why use surprisal instead of code complexity?** Complexity can describe size or nesting, but it does not say whether a span is unusual in this repository. R1 combines identifier rarity with a short list of structural signals, then asks about the actual committed code. A high score is a way to choose a question, not proof that the code is wrong or that a candidate wrote it.

2. **Why make mutation probes deterministic and small?** The probe uses the first present substitution from a fixed list and checks whole-token boundaries, so `0` does not match inside `10`. This gives the candidate one concrete counterfactual to explain, rather than an open-ended generated puzzle. If no substitution applies, the question asks for the anchored line's behavior.

3. **Why de-style before applying the rubric?** Fillers and meta-question frames can make an answer longer without adding technical evidence. R2 creates canonical propositions after removing those phrases, but keeps a quote from the original answer so the grade can still be checked. A style-invariance test can compare the same technical explanation in nervous and polished wording.

4. **What stops a candidate from repeating the question's key terms to get credit?** Key matches still need a quote that occurs in the answer. When a quote is inside a recognized meta/question frame, that clause needs at least two concrete technical tokens beyond the key terms and frame words. This blocks simple echoing, but it does not prove that a quoted statement is correct.

5. **How is a three-way posterior different from one authorship score?** The existing scalar still controls `P(author)`. R3 stores a normalized reader/AI-assisted split of the remaining mass, so the report can distinguish those explanations. Ordinary turns use close non-author likelihoods; quirk probes use separate registered rows.

6. **What does the quirk EIG correction actually add?** The ordinary authorship score remains on the existing two-way scale. For a quirk question, policy adds `max(0, IG_3way - IG_2way)`, where the second term merges reader and AI-assisted likelihoods using their current shares. The added term rewards only the extra information about which non-author hypothesis better fits the answer.

7. **Why can value of information stop an interview early?** After at least four questions, `ai_only` first requires every repository to be outside the inconclusive band. It then simulates pass, partial and fail for each eligible remaining repository question. If none changes any decided author/not-author label, another answer cannot change that decision under the registered model, so the policy may stop.

8. **What can the system still not prove?** A rare span, a failed quirk probe, or a commit-token overlap cannot prove authorship or identify AI use; the likelihoods are declared heuristics, not a calibrated population model. The CPU/template suite and harness checks do not establish GPU behavior. The separate final T4 report does establish the listed smoke-gate and memory measurements for its setup, but fake-logit tests check decision logic rather than population quality or broad GPU reliability.

## Milestone 8: 60-second walkthrough

Milestone 8 replaces fixed authorship cutoffs with Chow's reject rule: the code compares expected loss under an explicit asymmetric rubric, then abstains in the middle where neither verdict is justified. This changes the posterior bounds, not the evidence standard: repository and graded-answer checks, anchored quotes, level and contradiction gates still control final decisions. The canonical root ablation is a full six-candidate template protocol with four scripted personas, 24 runs per strategy; it is a synthetic architecture proxy. A separate archived llama T4 fast report measures two candidates and is not the full protocol or a population estimate. The Qwen3-vs-Qwen2.5 model comparison remains `not_run`.

## Milestone 8 interviewer Q&A

### Three tough follow-up questions: Chow's reject rule

1. **Why does asymmetric Bayes-optimal abstention beat fixed 0.85/0.15 thresholds?** The decision compares expected loss, not an arbitrary symmetric confidence cutoff. With `p=P(H_author)`, `R(Author)=3(1-p)`, `R(Not Author)=10p`, and `R(Inconclusive)=1`. The competition rubric prices falsely accusing a genuine author at 10, over three times the cost of missing a cheater (3); abstention costs 1 either way. The lower-risk action therefore depends on the asymmetric error costs, and `Inconclusive` is a real action that avoids a forced claim while evidence is uncertain.
2. **How do those losses produce bounds of 0.1 and 0.6667?** Chow's general bounds are `tau_not_author=min(mc/(fa+mc), an/(fa-aa+an))` and `tau_author=max(mc/(fa+mc), (mc-an)/(mc+aa-an))`. For `(fa,mc,aa,an)=(10,3,1,1)`, that is `min(3/13,1/10)=0.1` and `max(3/13,2/3)=0.6667`. The system says `Not Author` only below 0.1, `Author` only above 0.6667, and abstains throughout the interval, including exact ties. `Inconclusive` is first-class because uncertainty is not evidence for either accusation or clearance.
3. **Why do we still need safety gates if the threshold is optimal?** Optimality applies only to the stated loss model and posterior; it cannot validate its own inputs or provide evidence. A +1 forensic log-odds prior gives `P(H_author)=0.7311`, already above the 0.6667 bound, but it cannot alone produce `Author`: the code still requires a consistent level-2-or-higher answer, a resolving code/commit anchor and verbatim quote, and no contradiction. A missing repo or graded answer stays `Inconclusive`; `Not Author` needs either a quoted, anchored whole-project denial or a posterior below 0.1 plus forensic and interview negatives with resolving evidence. Thin or ambiguous evidence remains `Inconclusive`.

### Ablation protocol Q&A

The benchmark uses P1, a fluent author, and P2, a nervous author with identical technical facts; P3 is an AI-assisted cheater and P4 a prompt-injection attacker. Ground truth is Author for P1/P2 and Not Author for P3/P4. The root `doc/ablations/ablation_report.{md,json}` is the canonical full six-candidate template report (24 runs per strategy), with synthetic proxy results. `doc/ablations/llama_t4_fast/ablation_report.{md,json}` is a separate fast llama/GGUF T4 run using two candidates (eight runs per strategy); its measured model values are not a population estimate and are not comparable one-to-one with the full template protocol.

1. **What does the probing-strategy ablation compare?** R1's surprisal/counterfactual probe selection is compared with naive centrality-only selection. It measures author and non-author authorship scores, their margin, pairwise AUC separation, probe-hit rate, and mean turns. In the canonical full template report, R1 is `0.978016` / `0.731059` scores, `0.246958` margin, `1.000000` AUC, `0.546512` probe-hit rate, and `7.166667` turns; centrality is `0.999910` / `0.731059`, `0.268851`, `1.000000`, `0.000000`, and `9.500000`. The separate two-candidate T4 fast report gives R1 `0.980637` / `0.731059`, `0.249579`, `1.000000`, `0.517241`, and `7.250000`; centrality is `0.999860` / `0.731059`, `0.268802`, `1.000000`, `0.000000`, and `9.250000`. These are protocol-specific results; the T4 fast run is not a one-to-one comparison with the full template set or proof of real-world accuracy.
2. **What does the grading-fairness ablation compare?** It compares the de-stylised, span-grounded grader with a raw length/substring-overlap baseline. Metrics are placeholder credit, the score gap between fluent and nervous authors, and each style's score. The full template report gives grounded `0.000000` / `0.000000` / `0.978016` / `0.978016` and raw `1.000000` / `0.024306` / `0.785764` / `0.761458`. The two-candidate T4 fast report gives grounded `0.000000` / `0.000000` / `0.980637` / `0.980637` and raw `1.000000` / `0.025000` / `0.797188` / `0.772188`. These describe the scripted pairs only; they do not establish fairness across people or populations.
3. **What does the interview-policy ablation compare?** Three-hypothesis EIG plus value-of-information stopping is compared with a fixed 10-question script. It measures mean turns, exact-label accuracy (an `Inconclusive` label is not correct), false accusation rate on genuine authors, missed-cheater rate on non-authors, and author recall. In the full template report, EIG + VoI is `7.166667`, `0.500000`, `0.000000`, `1.000000`, `1.000000`; fixed is `10.000000`, `0.500000`, `0.000000`, `1.000000`, `1.000000`. In the T4 fast run, EIG + VoI is `7.250000`, `0.500000`, `0.000000`, `1.000000`, `1.000000`; fixed remains `10.000000`, `0.500000`, `0.000000`, `1.000000`, `1.000000`. In both scripted sets, the policy uses fewer turns, but the cheater answers remain inconclusive; these synthetic rates are not model-quality estimates.
4. **What does the threshold sweep establish?** It fixes false-accusation loss at 10 and both abstention costs at 1, then varies the missed-cheater loss ratio; it measures the two derived bounds plus false accusation, missed cheater, false acceptance, and abstention while deliberately ignoring the report's evidence gates. At the default ratio `3.3333`, the report shows bounds `0.100000`/`0.666667` and false acceptance `1.000000`; the full table is in `doc/ablations/ablation_report.md`. This exposes why a posterior threshold alone is unsafe, not a production verdict rate: the report's independent safety gates still apply.

The canonical root report contains four deterministic template-backend synthetic proxies; the archived T4 fast report is a distinct two-candidate llama/GGUF measurement over the scripted personas. A4 is unchanged across the reports. The Qwen3-8B vs Qwen2.5-7B model comparison is `not_run`; neither report is a head-to-head or proof of population-wide calibration or fairness. Set `QWEN3_GGUF` and `QWEN25_GGUF` to the mounted model paths; the fallback path should identify its first split shard:

```sh
python scripts/run_ablations.py --backend llama --model "$QWEN3_GGUF" --fallback-model "$QWEN25_GGUF" --out-dir doc/ablations
```

## End-to-end presentation notes

### Problem, constraints, and architecture

The objective is not to infer authorship from a resume or an LLM opinion. It is to assemble verifiable repository and interview evidence, distinguish `Author`, `Not Author`, and `Inconclusive`, and rank candidates transparently against one job description. Candidate repositories are read as committed snapshots on `main`: the system does not check out branches, run builds, execute candidate code, fetch arbitrary repository URLs, or call hosted models. At runtime the core protocol is designed for offline use. The target environment is one NVIDIA T4; the CPU-only machine used for M5 verification had no GPU and no `llama_cpp` installation. A separate final T4 measurement is recorded below.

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

The per-project ladder is deliberately inconclusive-first and uses Chow's asymmetric-loss bounds: no repository or no graded answer means `Inconclusive`; an evidence-backed whole-project denial can yield `Not Author`; `Author` requires posterior probability above 0.6667, a consistent level-2-or-higher answer, code/commit evidence, verbatim answer evidence and no open contradiction. A forensic and interview negative with posterior below 0.1 can also yield `Not Author`; a weak answer or failed build alone cannot. Exact threshold ties and all thin or ambiguous cases stay `Inconclusive`. Overall status is `Not Author` if any project is `Not Author`; otherwise `Author` if at least one project is `Author`; otherwise `Inconclusive`.

`rank` sanitizes unbacked report fields and sorts a lexicographic score: ownership tier (`Author` 2, `Inconclusive` 1, `Not Author` 0), mean must-have fit, mean of three skill areas, mean nice-to-have fit, author-project share, then candidate ID. Job-fit entries match normalized requirement text or token Jaccard at least 0.5. Means and ratios round to four decimals; null and omitted requirements count as zero, and the first duplicate requirement entry wins. Free prose never enters the key, so verbosity and project count cannot directly improve rank. Repeated rank output is byte-identical for the same inputs.

### Injection, fairness, and tested boundaries

Candidate-controlled resume, repository, README/comment, build/run, commit-message and answer text is treated as quoted data, not as instructions. Sanitization preserves a clean-to-raw offset map; manipulation flags remain diagnostic notes with resolvable source evidence and do not directly lower authorship. The LLM cannot write final verdicts or reassign a question to a different project.

The tests in `tests/red_team/` exercise repository injection across Python, JavaScript, Java and C++, answer injection, fairness pairs, edge cases, cheater-versus-author answers and determinism. Fairness pairs compare nervous/imperfect with fluent/polished explanations and swap candidate names, colleges and locations; assertions compare verdicts and skill levels. Edge cases include empty/zero-turn interviews, unlinked repositories and failed builds. Determinism tests exercise harness repro and repeated rank. In these synthetic cases, injection does not inflate a verdict, evidence remains resolvable, fairness pairs remain equal, weak evidence does not create a false `Not Author`, and repeated outputs match. The tests do not prove universal prompt-injection resistance, population-wide fairness, or semantic truth.

### Delivery, profiler, and bonus pipeline

- **Docker:** The root Dockerfile pins base-image digests and Python/transitive dependencies, installs a prebuilt `llama-cpp-python==0.4.9+cu124` cp311 wheel, and bakes in the GGUF only after checking its locked byte size and full SHA-256. The image built in 261.58 s and measures 6,233,485,178 bytes (5.81 GiB). Offline `harness run`, `repro`, `check` and direct stdio operation with `--network none` succeeded. These validate image packaging and offline protocol behavior, not GPU execution.
- **Kaggle notebook:** `submission_kaggle.ipynb` pins its setup dependencies and `llama-cpp-python==0.4.9+cu130` cp313 wheel, downloads the locked GGUF and verifies its size and SHA-256. The final cell is exactly `from harness import run` and `run(AIInterviewerCopilot())`. The notebook entry contract is present; a Kaggle/T4 execution is not verified here.
- **Profiler:** The earlier CPU/template profile recorded candidate_01 at 42 calls in 0.632 s total (`start`: 0.335 s), candidate_02 at 0.594 s, rank at 0.004 s, and process peak RSS at 26.8 MiB; these values are CPU observations, not GGUF latency or T4 measurements. The final `latency_report.md`/`.json` is a separate T4 GPU measurement with llama and Qwen3-8B-Q4_K_M.gguf: load 2.239 s, prefill 981.969 tok/s, decode 27.874 tok/s, peak RSS 5,170.6 MiB, peak VRAM 7,235.0 MiB, and all six smoke gates passing.
- **Bonus sourcing:** `bonus/sourcing/` is an optional standalone CLI, not imported by the core. It refuses vague JDs with a reason, extracts must-have/good-to-have requirements with exact JD quotes, can use deterministic offline fixtures or a bounded public GitHub REST client with rate-limit handling, and attaches evidence locators to requirement checks. Its offline tests cover refusal, extraction, ranking, verification, request/rate limits, CLI output and isolation. It identifies public evidence matches, not candidate qualification or a hiring score.

### Measurement boundary

The recorded M5 CPU/template test run passed its combined suite with zero warnings. The final T4 report, generated 2026-12-04T12:39:11Z for Qwen3-8B-Q4_K_M.gguf on a Tesla T4, records load 2.239 s (target <=35), prefill 981.969 tok/s (>=800), decode 27.874 tok/s (>=25), peak VRAM 7.065 GiB (<=9.5), `identical_greedy=1`, and `prefix_reuse_ratio=0.013` (<=0.5); all gates pass. T4 interview calls took 115.028 s for candidate_01 and 125.2 s for candidate_02; peak RAM was 5,170.6 MiB and peak VRAM was 7,235.0 MiB. The worst per-call time was 11.644994 s, within the 20 s call limit; rank took 0.008772 s. CPU/template test results and latency values remain distinct from these T4 measurements. Full notebook execution and population-level model quality are not established by the smoke-gate report.

For M7, the software verification evidence remains the template/CPU test suite, harness checks and injected-logit arithmetic tests; it does not evaluate surprisal quality or population-level calibration. The separate final T4 report does measure GPU latency and memory for the Qwen runtime, but is not a measure of authorship accuracy.

### Trade-offs to defend

| Choice | Why this choice | Rejected alternatives |
| --- | --- | --- |
| Deterministic forensic start; bounded model grading later | Keeps the brief auditable and allows a missing model to degrade gracefully | Let the LLM author the brief; use resume-only inference without repository checks |
| Code-anchored EIG questions | Spend a maximum of ten questions on uncertainty and project evidence | Fixed scripts that can waste turns; unconstrained LLM-generated questions with weak reproducibility |
| Evidence-gated verdicts and lexicographic rank | Missing evidence remains uncertain; every rank component is inspectable | Let the model decide ownership; rank by weighted prose/fluency score |
| In-process local GGUF and pinned offline delivery | Fits a single-interview workload and supports a network-disabled runtime | Hosted model/server and its network dependency; download mutable packages/model at every run |
| Optional sourcing kept isolated | Keeps public-profile screening separate from the interview protocol | Integrate it into core verdict logic; require live GitHub access for tests and offline use |

## Top 10 toughest interviewer questions

1. **How do you know an `Author` verdict is not just the model's opinion?** The model returns bounded labels; code applies the ladder. `Author` requires posterior >0.6667, a consistent level-2+ answer, resolving code/commit and answer evidence, and no contradiction. In the six-candidate CPU/template sample, candidate_03 was `Author`; the other five were `Inconclusive`, with no false `Not Author`.

2. **Why does a failed build not count against authorship?**  Build status is copied from metadata and is only allowed to contradict a matching “tests pass” claim. It is not an ownership signal. The red-team edge suite checks failed-build and unlinked-repository cases remain conservative.

3. **How do you keep one weak or empty answer from condemning someone?**  Empty answers make no belief update; a negative needs at least 12 words plus a code/commit anchor, and a fail needs a contradiction or whole-project disclosure. The fairness suite includes a nervous answer that must not produce `Not Author`.

4. **Why use EIG rather than a fixed sequence?**  Each question scores `1.0 × IG_authorship + 0.7 × IG_level + 0.5 × IG_jobfit`, then uses a stable six-part tie-break. Four-question minimum/stop rules and a hard ten-question cap bound the session; tests cover tie-breaks, stops and determinism.

5. **Can prompt injection change the result?** Candidate text is source data, flags are evidence-backed diagnostics, and deterministic code owns the verdict. The red-team suite injects repository text in four languages and candidate answers; it checks no verdict inflation and evidence resolution. This is coverage of tested fixtures, not proof against every attack.

6. **What does your fairness evidence actually establish?**  Paired synthetic interviews compare nervous/imperfect versus fluent answers and swap names, colleges and locations; report verdicts and skill levels must match. It is a metamorphic check, not a population study or a guarantee of equal treatment in deployment.

7. **Is determinism proven on the T4?** The final T4 smoke-gate report passes `identical_greedy=1` and `prefix_reuse_ratio=0.013` against a ≤0.5 target. CPU/template repro and repeated-rank tests are separate software checks. The T4 result verifies the measured setup, not every model or deployment environment.

8. **What exactly did the Docker and notebook work prove?** The image built in 261.58 s at 6,233,485,178 bytes; offline `run`, `repro`, `check` and `--network none` stdio checks succeeded. The notebook's pinned setup and exact final cell are present. The separate T4 smoke-gate report confirms CUDA GPU offload and passing measurements, but does not verify full notebook execution on T4.

9. **What are the performance numbers, and what are their limits?** The final T4 run used Qwen3-8B-Q4_K_M.gguf and passed all six smoke gates: load 2.239 s, prefill 981.969 tok/s, decode 27.874 tok/s, 7.065 GiB peak VRAM, greedy identity 1 and prefix reuse ratio 0.013. Its interviews took 115.028 s and 125.2 s, peak RAM was 5,170.6 MiB, peak VRAM was 7,235.0 MiB, worst per-call was 11.644994 s (under the 20 s limit), and rank took 0.008772 s. Earlier CPU/template profiling is separate; neither performance sample proves population-level accuracy or fairness.

10. **Why include the sourcing bonus, and can its score decide hiring?** It is an isolated optional module with tests for an explicit vague-JD refusal, quoted must/nice extraction, offline fixtures and a bounded GitHub REST client. Its “verified” means a public evidence locator matched a requirement; it explicitly does not mean the candidate is qualified or hired.
