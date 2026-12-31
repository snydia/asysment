# Research Notes

## 1. Problem & core idea
Automated assessments can fail in two ways – either accepting fluent answers which are not supported (the candidate has not written code for these answers) or penalising a candidate (who has written code) due to their nervousness. `asysment` addresses this issue by controlling what decisions the local LLM can make.

The local LLM is only permitted to return bounded labels (constrained using JSON-Schema grammars) and all other functionality (including checking claims, updating Bayesian beliefs, making decisions about authorship, determining skill levels and calculating both job suitability and candidate rankings) is implemented in deterministic Python. All non-`Inconclusive` decisions and non-`null` skill levels must be supported by both a reference to evidence (from the committed `main` branch of a repository) and a verbatim quotation from the raw answers (once they are available). If these supports are not provided then `Inconclusive` and/or `null` will be used. Separating out these functions allows for decisions to be audited. However, further work is required – for example, I need to evaluate the appropriateness of decision thresholds using real transcriptions of candidates’ answers (rather than using artificial personas).

## 2. Key Design Decisions

### Authorship analysis
Three hypotheses (`H_author`, `H_reader` and `H_ai_assist`) are analysed by the system – rather than classifying authors and cheaters. Asymmetric Chow loss functions are used (`L(Not Author | Author) = 10`, `L(Author | Not Author) = 3`, `L(Inconclusive | *) = 1`), and `Author` is returned only if `p > 0.6667` whilst `Not Author` is returned only if `p < 0.1`. Genuine authors are thus well protected from being incorrectly labelled as cheaters.

### Negative channel
Previously, long unsupported technical responses remained within the `Inconclusive` region. M8b introduces a restricted negative function to update responses (and failed answer-injection probes) – allowing non-authors (mean `0.049225` in the M8b template-backend ablation) to be distinguished from real authors (`0.978016`) without adversely affecting style invariance.

### Prompt injection
Candidate CVs, build information, code and commits, together with responses, are regarded as untrusted information. The `interviewer/ingest/sanitize.py` script re-associates `.clean` offsets with original text using `span_to_raw`. PR #16 introduced `SanitizedText.raw_flag_text` to allow responses, which have been masked using zero-width characters (`\u200b`) or ANSI codes, to re-associate with their original raw quoted text in `EvidenceStore` and to successfully de-duplicate commit titles.

### Code-based assessment
Responses are assessed based on code-related statements (rather than an author’s writing style) in order to achieve zero difference in assessment results between fluent (P1) and nervous (P2) authors.

## 3. T4 GPU Trade-offs

### GGUF model
The GGUF model `Qwen3-8B-Q4_K_M.gguf` (`4.68 GiB`) fits comfortably onto a 16 GB T4 GPU (peak VRAM usage `7.065 GiB`). FP16 would leave very limited space for holding model context.

### Static KV cache
As only one request is processed at a time, a static f16 KV cache (`n_ctx=16384`) and `256 MiB` `LlamaRAMCache` avoid paged-KV overhead and give a prefix reuse ratio of `0.013`.

### Deterministic results
Setting `flash_attn=False` and resetting the KV cache prior to every generation call allows for deterministic (`identical_greedy=1`) results using greedy decoding on a T4 (`sm_75`) GPU.

## 4. Limits and next steps

### Ablations and LLMs
The M8b ablation (`doc/ablations/ablation_report.md`) uses a deterministic `template` (synthetic) backend rather than an actual GPU-based LLM. `doc/ablations/llama_t4_fast/` contains an older (pre-8b) 2-candidate T4 ablation report.

### Unverified scope
End-to-end Kaggle notebook execution and multi-persona GPU ablations with the LLM still need to be measured.

### Next steps
I plan to run the 4-persona × 6-candidate ablation on T4 using `Qwen3-8B-Q4_K_M.gguf`, calibrate thresholds using real human transcripts, and test `INTERVIEWER_FLASH_ATTN=1` while checking that `identical_greedy=1` still holds.
