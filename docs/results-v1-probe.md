# Koelony-style 0.6B Cantonese ASR training probe + tiny fine-tune — 2026-12-20

**Verdict: YELLOW.** Full-parameter training of Qwen3-ASR-0.6B fits free Colab T4
with 8-bit Adam (standard AdamW OOMs; FP16 autocast grad-overflow; FP32 is the
fastest stable dtype on sm_75). Loss fell 0.75 → 0.16 over 80 steps, but held-out
CER got much worse (5.94% → 22.16%, n=32): tiny-data full-param SFT at LR 1e-5 for
2 epochs overfits/catastrophically forgets. Mechanism and fixes below.

## Setup
- Account a spare Colab account (spare; a spare Colab account was active/in use by another leg, restored after).
  First session idle-died while queued ~18 min behind another agent's 900s exec_file
  holding the shared account lock; re-provisioned holding the lock across
  new+upload+detach.
- GPU verified on-box: Tesla T4 15360 MiB, compute cap 7.5, 12 GB RAM, 113 GB disk.
- Stack: torch 2.14.1+cu130, transformers 4.57.6, qwen-asr 0.0.6, datasets 5.0.1,
  accelerate 1.12.0, bitsandbytes 0.51.0 (same qwen-asr/transformers as koelony).
- Model Qwen/Qwen3-ASR-0.6B rev 5eb144179a02acc5e5ba31e748d22b0cf3e303b0,
  model.safetensors 1,876,091,704 B, 0.782B params. Wrapper forward is
  unimplemented — train `model.thinker`.
- Masking unit-check passed on mixed-length batch (4.1/11.9/28.6 s clips): labels
  decode exactly to `language Cantonese<asr_text>{ref}<|im_end|>` using the
  attention_mask-start fix. (In this version pad=151643 ≠ eos=151645, and labels
  were correct with the fix; upstream collator not used.)
- EOS trap: thinker generation_config inherits eos=151643 only; without explicit
  eos_token_id=[151645,151643] transcripts loop to max_new_tokens (first baseline
  CER read 1808% — discarded, rerun fixed). save_pretrained also fails until
  generation_config.temperature=None.

## Probe (2 longest clips, 28.3+28.6 s, seq 535, grad checkpointing)
| config | loss | grad norm | step | peak VRAM |
|---|---|---|---|---|
| FP16 autocast + AdamW | 0.987 | **Inf** (scaler skips step) | 4.65 s | 7.31 GB |
| BF16 autocast + AdamW | — | OOM 14.15 GiB alloc | — | >14.56 GiB |
| FP32 + AdamW | — | OOM 14.15 GiB alloc | — | >14.56 GiB |
| BF16 autocast + AdamW8bit | 0.988 | 48.8 finite | 6.90 s | 8.26 GB |
| **FP32 + AdamW8bit (chosen)** | 0.380* | 28.6 finite | **3.14–3.61 s** | **8.59 GB** |

*after the BF16 probe step. Pure-FP16 weights break GradScaler ("unscale FP16
gradients") — FP32 master weights required. Standard AdamW states (fp32 w+g+m+v
= 12.5 GB) + full-vocab logits/activations exceed T4 at worst-case batch; 8-bit
Adam is the fit. BF16 on T4 is emulated, ~2× slower than FP32 here.

## Data
google/fleurs yue_hant_hk streaming: train 320 clips / 68.1 min, validation
32 clips / 5.5 min held out. Filter ≤30 s, ≥0.5 s, no ASCII digits.
NOTE: training on FLEURS train contaminates comparison vs koelony's FLEURS
benchmark; dev split was held out from our training. FLEURS transcripts are
space-separated characters and formal written Cantonese — not HK colloquial.

## Tiny fine-tune
Full-parameter, FP32 + AdamW8bit, LR 1e-5 cosine (5% warmup), BS2×accum4=8,
2 epochs = 80 steps, 526 s wall, peak VRAM 11.45 GB, clip_grad_norm 1.0
(grad norms 10–26 throughout — clipping every step).
Loss: 0.753 (s1) → 0.443 (s40, epoch1 end) → 0.161 (s80).

## CER (greedy, language forced Cantonese, NFKC + strip space/punct, no OpenCC, pooled)
- Baseline stock: **5.94%** (n=32)
- Post fine-tune: **22.16%** (n=32)
Samples (ref / base / post):
1. 此報告開頭先請求美國針對中東政策進行公開辯論並形成共識 / exact / 此 報 告 開 頭 首 請 求…公 開 變 論 並 形 成 公 布 式 (18.5%)
2. 如果你在冬季造訪北極或南極地區… / exact / 如 果 你 在 冬 季 造 航 北 极 或 南 极…氧 也… (14.7%, simplified chars appear)
3. 獵遊可說是非洲最吸引人的觀光元素… / 列酋可說是… (7.1%) / 列 邸 可 說 是…觀 光 元 數…仿 客… (14.3%)

Degeneration: spaced-character output style learned from FLEURS targets,
homophone errors up, occasional simplified characters. No loops/parroting.

## Why worse, and what a real run needs (estimate)
Stock 0.6B is already strong on FLEURS-style read speech (koelony stock FLEURS
CER 6.10%); 68 min of formal spaced transcripts cannot teach HK colloquial —
it mainly shifts style and forgets. Koelony's gains came from multi-corpus
colloquial data (Common Voice yue/zh-HK, MDCC, LegCo, zoengjyutgaai capped
40 h, MCE code-switching, conversational upsampling) — plausibly 100+ hours
after dedup/caps (their total undisclosed; estimate from corpus sizes/caps).
At measured throughput (640 clip-passes = 2.27 audio-hours in 526 s ≈
15.5× realtime), 100 h × 2 epochs ≈ 13 T4 wall-hours ≈ 2 free sessions,
checkpointing to Drive/HF between sessions and resuming optimizer state.
Compute is not the barrier; colloquial data curation is. Fixes for next pilot: unspace transcripts, LR 2e-6–5e-6
or freeze audio tower, 1 epoch, colloquial data (MDCC/Common Voice) not FLEURS,
eval on MDCC/MCE-style held-out, larger dev n.

## Artifacts / teardown
- Checkpoint saved on-box (fp32 3.15 GB; bf16 conversion 1.56 GB) but download
  502'd — weights died with session, not pulled. Logs/JSONs banked here.
- Session stopped (bare stop reported success but session persisted IDLE;
  stop with --registry-file actually killed it), verified "No active sessions
  found on server" on a spare Colab account, active account restored to a spare Colab account.
- Total wall ~06:48–08:02 UTC incl. queue loss + 3 driver iterations;
  final clean driver run 849 s.
