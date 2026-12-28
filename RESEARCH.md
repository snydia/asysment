# Research Notes

## 1. Problem & Core Idea
(2–4 sentences: what you tried to solve and why you separated LLM labels from deterministic scoring)

## 2. Key Design Decisions & Why
- (3-way authorship belief + Chow bounds)
- (Calibrated negative updates in M8b)
- (Prompt-injection defense / raw_flag_text fix / style invariance)

## 3. T4 GPU & Inference Trade-offs
- (Quantized GGUF via llama.cpp vs. FP16 PyTorch)
- (Static KV cache + prefix reuse vs. paged KV)
- (Why flash_attn=False on T4)

## 4. What Didn't Work / Limitations
- (Anything that broke or surprised you while building)
- (Honest scope: template-backend ablation vs. full GPU ablation)

## 5. What I'd Try Next
- (2–3 concrete ideas if you had more time)
