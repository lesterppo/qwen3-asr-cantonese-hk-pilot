# Pilot v3 tail rerun (step 1400→1973) — 2026-12-20/21

**Verdict: GREEN — final weights pulled local, sha256-verified, load-checked;
eval reproduced v3 banked CER within drift.**

## Final checkpoint
- `ckpt/final/thinker_bf16.safetensors`, 1,876,086,808 B,
  sha256 `79b43504e3f82b0c39a937526de5cd91b150e4e0813bccdfcce5675babf8e95e`
  (28/28 64 MB chunks sha-verified during pull, whole-file sha re-verified
  locally after reassembly).
- Local header parse: 612 BF16 tensors, incl. tied `lm_head.weight` and
  `model.embed_tokens.weight` ([151936, 1024] each). Config, preprocessor
  config, tokenizer config, manifest, resume.json alongside in `ckpt/final/`.
- Step-1700 intermediate also pulled+verified (`ckpt/step1700/`); step-1400
  retained (`ckpt/step1400/`).

## Save-fix smoke test (before training, exact final-save code path)
- Small dict save_file/load_file round-trip OK.
- Full-size save of the resumed step-1400 weights via
  `safetensors.torch.save_file` (+ shared-tensor clone for tied lm_head,
  64 MB hashed chunks): 612 tensors, reload key-set == state_dict key-set,
  shapes spot-checked, sample tensor byte-equal — and the re-saved file's
  sha256 was **identical to the original step-1400 checkpoint**
  (`031f6a62…b66b983`), proving save path + resume load are exact.
  Smoke wall 467 s, dir deleted after verification. Training started only
  after this passed.

## Run
- Account a spare Colab account (a spare Colab account + a spare Colab account gpu-unavailable at provision;
  a spare Colab account session provisioned but chunk upload failed on a host-side
  quoting bug — mkdir exec never ran — then stopped; a spare Colab account provision
  attempt killed mid-flight, stop reported success but its sessions endpoint
  times out, so empty-server verification for a spare Colab account is unconfirmed).
  Tesla T4 15.64 GB sm_75, 13.6 GB RAM verified on-box. Stack as v3
  (torch 2.14.1+cu130, transformers 4.57.6, qwen-asr 0.0.6, bnb 0.51.0).
- Upload: 28 chunks, ~19 min, on-box reassembled sha == local step-1400 sha.
  Manifest hash `07c47c84…` identical to v3; masking unit-check passed.
- Train 1400→1973, fresh AdamW8bit, LR schedule continued (2.07e-6 at
  step 1410 → ~0), eff. BS8, peak VRAM 10.48 GB, 0 OOM skips,
  loss 0.269 → 0.204 (matches v3 session-3 endpoints), train wall 2,086 s
  incl. step-1700 save (~11 min). Final save 553 s, pulled during eval
  (~19 min, 28 chunks). Driver total elapsed 3,592 s.
- Host-side bugs fixed en route: exec_file needs `-f`; single quotes inside
  `--code` break the wrapper's shell quoting (heartbeat/mkdir); sessions
  list shows endpoint not session name (reuse detection).

## CER (greedy, Cantonese forced, same normalization as v3)
| set | n | v3 baseline | v3 banked post | tail post |
|---|---|---|---|---|
| Colloquial | 160 | 9.65% | 8.65% | **8.71%** |
| Code-switch subset | 20 | 18.44% | 18.99% | **18.99%** |
| FLEURS validation | 32 | 5.09% | 7.53% | **7.95%** |

Simplified-marker clips 0/160 colloquial, 0/32 FLEURS. Drift vs banked
(+0.06pp colloquial, +0.42pp FLEURS) despite identical loss endpoints —
kernel nondeterminism; exact reproduction was not guaranteed.

## Teardown
a spare Colab account + a spare Colab account: stop OK, "No active sessions found on server"
verified. a spare Colab account: stop reported success, sessions check timed out twice
(unverified). Active account restored to a spare Colab account (pre-task).
No GitHub push, no HF upload, no publishing. Evidence in `tail/`
(driver_tail.py, host_poller_tail.py, launch logs, status.json, cer jsons).
