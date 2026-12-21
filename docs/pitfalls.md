# Pitfalls — training Qwen3-ASR-0.6B on a free Colab T4

Hard-won lessons from the v1→v3 pilot runs (full reports in this
directory). Each of these cost a session or a silently wrong result.

## Dtype / optimizer (the headline)

Full-parameter training fits a 15 GB T4 **only as FP32 weights +
8-bit AdamW** (peak ~10.5–11.9 GB, ~2.5–3.6 s/step at effective
batch 8):

- **FP16 autocast:** grad norm goes Inf (overflow) — scaler skips steps.
- **BF16:** emulated on sm_75, ~2× slower; BF16 + standard AdamW OOMs.
- **FP32 + standard AdamW:** OOM (weights+grads+optimizer ≈ 12.5 GB
  before full-vocab logits/activations).
- FP32 + `bitsandbytes` AdamW8bit is the fastest stable route.

## Loss masking (silent corruption)

The qwen-asr 0.0.6 / transformers 4.57.6 processor **left-pads**
multimodal batches. Upstream label masking assumed the prompt prefix
starts at index 0, leaving prompt/`audio_pad` tokens as loss targets
on shorter rows and possibly masking EOS. Fix: find the first real
token via `attention_mask`, mask `labels[:start+prefix_len] = -100`
and `labels[attention_mask == 0] = -100`, so supervision is only
`language Cantonese<asr_text>{transcript}<eos>`. Unit-check by
decoding labels for a short clip in a mixed-length batch **before**
training. (Koelony documented this bug; we verified it independently.)

## Model API traps

- Train `model.thinker` — the wrapper's forward is unimplemented.
- Generation needs explicit `eos_token_id=[151645, 151643]` or
  transcripts loop to the token limit.
- Packaging for `from_pretrained`: checkpoint keys are thinker-internal
  (`audio_tower.*`, `model.*`, `lm_head.*`); the HF layout expects a
  `thinker.` prefix on all 612 tensors. Rewrite the safetensors header,
  tensor bytes untouched (`packaging/package_hf.py`).
- Tied `lm_head.weight` is absent from `named_parameters`;
  non-persistent buffers are absent from `state_dict`. Clone shared
  tensors before `save_file`.

## Checkpoint save / transfer

- Use `safetensors.torch.save_file`, **not**
  `safetensors.torch.serialize(plain_dict)` — the latter rejects a
  plain tensor dict in this version and cost us the v3 final
  checkpoint. Smoke-test save+reload round-trip (byte-identical hash)
  before training.
- Eval **before** final save: banked CER numbers survive a save crash.
- Single-file ~1.9 GB transfers OOM/timeout; move checkpoints in
  **64 MB hashed chunks** (~1.6 MB/s pull observed; ~19 min per
  checkpoint each way). Create the remote directory before uploading
  chunks. Stream resume-load tensors GPU-side (`safe_open`); a full
  FP32 CPU state-dict conversion OOM-kills the driver on-box.
- Checkpoint save itself took ~543–553 s (slow disk, double-write);
  save+pull overhead dominates session time. Budget for it or cut
  checkpoint frequency.

## Free-tier session deaths

Sessions died mid-training with no error (~step 110–120 in v2,
~1730/1740 in v3, during uploads). What worked: deterministic
manifest (hash identical across sessions), checkpoint every ~200
steps with incremental chunk pull during training, heartbeat exec
every ~90–100 s during long phases (correlation with survival, not
proven), resume with fresh optimizer + continuing cosine LR.
Koelony-scale estimate: 100 h × 2 epochs ≈ 14.5 T4-hours pure
training, but 6–10 free sessions at the observed death rate unless
checkpoint overhead is cut. Data curation is the bigger lever.

## Data lessons

- v1 trained on formal, space-separated FLEURS transcripts: CER
  5.94% → 22.16% (style shift + forgetting). Unspaced colloquial
  transcripts fixed it (v2/v3).
- 3.75 h at LR 5e-6 was within noise; 18.93 h at LR 1e-5 gave
  −1.00pp colloquial CER. Code-switching did not improve at either
  scale — read speech lacks it; targeted data required.
- MDCC needs a signed licence; official Common Voice on HF is gated.
  The ungated CC0 CV16.1 mirror used here exhausts at ~19 h.

## GGUF conversion

llama.cpp **main** supports Qwen3-ASR: `Qwen3ASRForConditionalGeneration`
is registered in `conversion/qwen3vl.py` (searching for `qwen3_asr`
misses it). No pinned commit or fork needed (converted at commit
`336d459`). Layout follows Koelony's: main GGUF (Q8_0/Q6_K/Q4_K_M) +
separate `mmproj-Q8_0` audio projector. Verify by transcribing
held-out clips with `llama-server --mmproj` and comparing against
BF16 transcripts — conversion success alone proves nothing.
