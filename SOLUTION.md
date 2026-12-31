# Solution Overview

## 1. Interviewing
`asysment` executes a 7-step process (`start`, `suggest`, `asked`, `record`, `notes`, `report` and `rank`):

1. `start()`
Processes a `resume.txt` file, job description (JD), build data, and candidate repos (`interviewer/ingest/`). Read-only `git` commands run on `main`. Author details are matched and ASTs (for Python, JS/TS, Java, C/C++ - with line structure as an alternative) are indexed. Centrality and code-surprisal analysis are performed (`interviewer/analysis/`) and a checked brief plus question set are generated (`interviewer/brief/`).

2. Interviewing (up to 10 questions — `copilot` or `ai_only`)
`suggest()` determines the next question (based on weighted EIG and VoI, with early termination). `asked()` saves the question. `record()` checks de-stylised propositions, hides flagged sections, and ignores denials; 3-way Bayesian updating runs too. `notes()` returns confirmed, contradicted, or unclear notes plus any manipulation flags.

3. Reporting and ranking
`report()` determines both skill and JD suitability using an ‘Inconclusive’-first (Chow) hierarchy and then performs a final verification. `rank()` creates a stateless lexicographical ordered n-tuple based on JD and report information (LLM is not used).

## 2. Reproducibility

The model `Qwen/Qwen3-8B-GGUF` (`Qwen3-8B-Q4_K_M.gguf`) is locked in `models.lock`. If this model cannot be found, `Qwen/Qwen2.5-7B-Instruct-GGUF` will be used, with a deterministic CPU `template` backend as the last-resort fallback.

In Docker, Python 3.11.18 and CUDA 12.4.1 are used with `llama-cpp-python==0.4.9+cu124`. Requirements are locked and an offline mode (`--network none`) is adopted.

For Kaggle, Python 3.13 and Kaggle’s Tesla T4 (with CUDA 13.0) are used. `llama-cpp-python==0.4.9+cu130` is adopted and execution ends with `run(AIInterviewerCopilot())`.

All 6 candidate runs, as well as `harness check`, `harness repro` and `harness rank` (using `template` backend on Linux) exit with code 0 and without any warnings.

## 3. Results

T4 smoke gates (6/6 passed, see `latency_report.md`) achieved 2.239s loading time, 981.969 tokens per second (tok/s) prefilling and 27.874 tok/s decoding. Peak VRAM was 7.065 GiB. `identical_greedy=1` and prefix reuse ratio was 0.013.

10-turn interviews (see `latency_report.md`) took 115.028s (candidate 01) and 125.185s (candidate 02). The worst turn time was 11.645s (<20s), and `rank` was 0.009s. Peak RSS was 5,170.6 MiB.

M8b ablation study (see `doc/ablations/ablation_report.md`, `--backend template`) achieved accuracy of 1.000000. False accusation rate, missed cheater rate and style invariance gap were all 0.000000. Author’s score was 0.978016 whilst the mean score of non-authors was 0.049225. Mean number of turns was 5.333333 vs. 10.000000.

## 4. Execution

Please refer to `README.md` for Docker, Kaggle, `pytest` and `harness` execution instructions.
