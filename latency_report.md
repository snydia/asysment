# Latency and memory profile

- **Measurement kind:** T4 GPU measurement
- **Backend actually used:** llama (configured: `llama`)
- **Model:** Qwen3-8B-Q4_K_M.gguf (present on this host: yes)
- **Not a T4 measurement:** no
- **Generated (UTC):** 2026-12-04T12:39:11Z
- **Command:** `python3 scripts/profile_latency.py`

## Host and backend

| Field | Value |
| --- | --- |
| host | 11e95a8e0b77 |
| platform | Linux-6.18.55+-x86_64-with-glibc2.39 |
| python | 3.13.16 |
| cpu count | 4 |
| configured backend | llama |
| effective LLM backend | llama |
| llama_cpp importable | yes |
| CUDA GPU offload | yes |
| GPU memory readable | yes |

## Model

| Field | Value |
| --- | --- |
| repo | Qwen/Qwen3-8B-GGUF |
| revision | 7c41481f57cb95916b40956ab2f0b139b296d974 |
| file | Qwen3-8B-Q4_K_M.gguf |
| expected size | 5027783488 bytes |
| expected sha256 | d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785 |
| local path | /tmp/Qwen3-8B-Q4_K_M.gguf |
| file present | yes |
| actual size | 5027783488 bytes |

## T4 smoke gate (`scripts/t4_smoke_gate.py`)

Exit code: 0. Measurement: true.

| Gate | Target | Observed | Result |
| --- | --- | --- | --- |
| `load_seconds` | 35.0 | 2.239 | pass |
| `prefill_tokens_per_second` | 800.0 | 981.969 | pass |
| `decode_tokens_per_second` | 25.0 | 27.874 | pass |
| `peak_vram_gib` | 9.5 | 7.065 GiB | pass |
| `identical_greedy` | 1 | 1 | pass |
| `prefix_reuse_ratio` | 0.5 | 0.013 | pass |

## Interview calls

The `Peak RAM MiB` and `Peak VRAM MiB` columns are process/host high-water marks observed by the end of each call, not per-call allocations. `Pass/fail` compares the call's wall-clock time with the harness limit.

### candidate_01 (exit code 0, 0 problem(s), total 115.028 s)

| Call | Wall-clock s | Limit s | Peak RAM MiB | Peak VRAM MiB | Pass/fail |
| --- | ---: | ---: | ---: | ---: | --- |
| start | 26.720 | 600.000 | 5170.600 | 7235.000 | pass |
| suggest | 0.062 | 20.000 | 5170.600 | 7235.000 | pass |
| asked | 0.000 | 20.000 | 5170.600 | 7235.000 | pass |
| record | 11.298 | 20.000 | 5170.600 | 7235.000 | pass |
| notes | 0.025 | 20.000 | 5170.600 | 7235.000 | pass |
| suggest | 0.067 | 20.000 | 5170.600 | 7235.000 | pass |
| asked | 0.000 | 20.000 | 5170.600 | 7235.000 | pass |
| record | 8.248 | 20.000 | 5170.600 | 7235.000 | pass |
| notes | 0.029 | 20.000 | 5170.600 | 7235.000 | pass |
| suggest | 0.068 | 20.000 | 5170.600 | 7235.000 | pass |
| asked | 0.000 | 20.000 | 5170.600 | 7235.000 | pass |
| record | 11.645 | 20.000 | 5170.600 | 7235.000 | pass |
| notes | 0.059 | 20.000 | 5170.600 | 7235.000 | pass |
| suggest | 0.074 | 20.000 | 5170.600 | 7235.000 | pass |
| asked | 0.000 | 20.000 | 5170.600 | 7235.000 | pass |
| record | 7.973 | 20.000 | 5170.600 | 7235.000 | pass |
| notes | 0.043 | 20.000 | 5170.600 | 7235.000 | pass |
| suggest | 0.061 | 20.000 | 5170.600 | 7235.000 | pass |
| asked | 0.000 | 20.000 | 5170.600 | 7235.000 | pass |
| record | 7.044 | 20.000 | 5170.600 | 7235.000 | pass |
| notes | 0.047 | 20.000 | 5170.600 | 7235.000 | pass |
| suggest | 0.059 | 20.000 | 5170.600 | 7235.000 | pass |
| asked | 0.000 | 20.000 | 5170.600 | 7235.000 | pass |
| record | 9.420 | 20.000 | 5170.600 | 7235.000 | pass |
| notes | 0.047 | 20.000 | 5170.600 | 7235.000 | pass |
| suggest | 0.064 | 20.000 | 5170.600 | 7235.000 | pass |
| asked | 0.000 | 20.000 | 5170.600 | 7235.000 | pass |
| record | 9.412 | 20.000 | 5170.600 | 7235.000 | pass |
| notes | 0.049 | 20.000 | 5170.600 | 7235.000 | pass |
| suggest | 0.064 | 20.000 | 5170.600 | 7235.000 | pass |
| asked | 0.000 | 20.000 | 5170.600 | 7235.000 | pass |
| record | 8.315 | 20.000 | 5170.600 | 7235.000 | pass |
| notes | 0.053 | 20.000 | 5170.600 | 7235.000 | pass |
| suggest | 0.064 | 20.000 | 5170.600 | 7235.000 | pass |
| asked | 0.000 | 20.000 | 5170.600 | 7235.000 | pass |
| record | 6.938 | 20.000 | 5170.600 | 7235.000 | pass |
| notes | 0.051 | 20.000 | 5170.600 | 7235.000 | pass |
| suggest | 0.064 | 20.000 | 5170.600 | 7235.000 | pass |
| asked | 0.000 | 20.000 | 5170.600 | 7235.000 | pass |
| record | 6.575 | 20.000 | 5170.600 | 7235.000 | pass |
| notes | 0.059 | 20.000 | 5170.600 | 7235.000 | pass |
| report | 0.036 | 20.000 | 5170.600 | 7235.000 | pass |

### candidate_02 (exit code 0, 0 problem(s), total 125.185 s)

| Call | Wall-clock s | Limit s | Peak RAM MiB | Peak VRAM MiB | Pass/fail |
| --- | ---: | ---: | ---: | ---: | --- |
| start | 45.036 | 600.000 | 5170.600 | 7235.000 | pass |
| suggest | 0.067 | 20.000 | 5170.600 | 7235.000 | pass |
| asked | 0.000 | 20.000 | 5170.600 | 7235.000 | pass |
| record | 6.938 | 20.000 | 5170.600 | 7235.000 | pass |
| notes | 0.023 | 20.000 | 5170.600 | 7235.000 | pass |
| suggest | 0.069 | 20.000 | 5170.600 | 7235.000 | pass |
| asked | 0.000 | 20.000 | 5170.600 | 7235.000 | pass |
| record | 7.589 | 20.000 | 5170.600 | 7235.000 | pass |
| notes | 0.026 | 20.000 | 5170.600 | 7235.000 | pass |
| suggest | 0.067 | 20.000 | 5170.600 | 7235.000 | pass |
| asked | 0.000 | 20.000 | 5170.600 | 7235.000 | pass |
| record | 6.417 | 20.000 | 5170.600 | 7235.000 | pass |
| notes | 0.028 | 20.000 | 5170.600 | 7235.000 | pass |
| suggest | 0.069 | 20.000 | 5170.600 | 7235.000 | pass |
| asked | 0.000 | 20.000 | 5170.600 | 7235.000 | pass |
| record | 8.348 | 20.000 | 5170.600 | 7235.000 | pass |
| notes | 0.027 | 20.000 | 5170.600 | 7235.000 | pass |
| suggest | 0.079 | 20.000 | 5170.600 | 7235.000 | pass |
| asked | 0.000 | 20.000 | 5170.600 | 7235.000 | pass |
| record | 8.658 | 20.000 | 5170.600 | 7235.000 | pass |
| notes | 0.041 | 20.000 | 5170.600 | 7235.000 | pass |
| suggest | 0.088 | 20.000 | 5170.600 | 7235.000 | pass |
| asked | 0.000 | 20.000 | 5170.600 | 7235.000 | pass |
| record | 6.261 | 20.000 | 5170.600 | 7235.000 | pass |
| notes | 0.037 | 20.000 | 5170.600 | 7235.000 | pass |
| suggest | 0.071 | 20.000 | 5170.600 | 7235.000 | pass |
| asked | 0.000 | 20.000 | 5170.600 | 7235.000 | pass |
| record | 7.922 | 20.000 | 5170.600 | 7235.000 | pass |
| notes | 0.043 | 20.000 | 5170.600 | 7235.000 | pass |
| suggest | 0.074 | 20.000 | 5170.600 | 7235.000 | pass |
| asked | 0.000 | 20.000 | 5170.600 | 7235.000 | pass |
| record | 8.375 | 20.000 | 5170.600 | 7235.000 | pass |
| notes | 0.043 | 20.000 | 5170.600 | 7235.000 | pass |
| suggest | 0.075 | 20.000 | 5170.600 | 7235.000 | pass |
| asked | 0.000 | 20.000 | 5170.600 | 7235.000 | pass |
| record | 10.318 | 20.000 | 5170.600 | 7235.000 | pass |
| notes | 0.044 | 20.000 | 5170.600 | 7235.000 | pass |
| suggest | 0.073 | 20.000 | 5170.600 | 7235.000 | pass |
| asked | 0.000 | 20.000 | 5170.600 | 7235.000 | pass |
| record | 7.921 | 20.000 | 5170.600 | 7235.000 | pass |
| notes | 0.049 | 20.000 | 5170.600 | 7235.000 | pass |
| report | 0.020 | 20.000 | 5170.600 | 7235.000 | pass |

## Ranking

Rank over 2 finished reports (exit code 0). Total time: 0.009 s.

| Call | Wall-clock s | Limit s | Peak RAM MiB | Peak VRAM MiB | Pass/fail |
| --- | ---: | ---: | ---: | ---: | --- |
| rank | 0.005 | 600.000 | 5170.600 | 7235.000 | pass |

## Totals

| Item | Value |
| --- | ---: |
| Interview 1 total | 115.028 s |
| Interview 2 total | 125.185 s |
| Rank total | 0.009 s |
| Process peak RAM | 5170.600 MiB |
| Peak VRAM observed | 7235.000 MiB |

## User-supplied T4 measurement (not measured by this profiler)

These values were recorded by the user on a Kaggle T4 host and are copied from `doc/DESIGN.md` section 8.3. They are shown for reference only. They are **not** output of this host or this script.

| Gate | Target | Observed | Result |
| --- | --- | --- | --- |
| `load_seconds` | <= 35 s | 2.066 s | pass |
| `prefill_tokens_per_second` | >= 800 tok/s | 938.9 tok/s | pass |
| `decode_tokens_per_second` | >= 25 tok/s | 34.07 tok/s | pass |
| `peak_vram_gib` | <= 9.5 GiB | 7.065 GiB | pass |
| `identical_greedy` | 1/1 | 0/1 | fail |
| `prefix_reuse_ratio` | <= 0.5 | 1.009 | fail |

## What could not be measured here

- Nothing in this list: a GPU backend was used.
