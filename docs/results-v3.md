# Koelony-style 0.6B Cantonese ASR pilot v3 — 2026-12-20

**Verdict: PARTIAL (CER gate GREEN, final-checkpoint gate failed).**
Full 1-epoch training completed and post-eval banked: colloquial CER
**9.65% → 8.65% (−1.00pp, n=160)**, FLEURS forgetting 5.09% → 7.53%
(1.48×, inside the <2× gate). But the final checkpoint save crashed
(`safetensors.torch.serialize` API misuse in the resume-session driver
patch) and the weights died with the driver process; a same-session rerun
from the pulled step-1400 checkpoint then lost the session at ~step 1740.
Session cap (3) reached, so per instructions: PARTIAL with banked numbers.
Latest usable local checkpoint is **step 1400** (sha256-verified, loadable).

## Setup
- Sessions: (1) a spare Colab account `koelony-asr-v3`, T4 15,637 MiB sm_75, 13.6 GB RAM
  verified on-box; died ~step 1730/1974. (2) a spare Colab account `koelony-asr-v3b`
  resume attempt; died during checkpoint chunk upload (~35 min, c13 network
  failures). (3) a spare Colab account `koelony-asr-v3c` resume from step 1400 completed
  training + eval; rerun for final checkpoint died ~step 1740.
  a spare Colab account gpu-unavailable, a spare Colab account capacity at provision time.
- Stack pinned v1/v2: torch 2.14.1+cu130, transformers 4.57.6, qwen-asr
  0.0.6, datasets 5.0.1, accelerate 1.12.0, bitsandbytes 0.51.0.
  Model Qwen/Qwen3-ASR-0.6B rev 5eb14417, 0.782B params, train
  `model.thinker`, FP32 + AdamW8bit, grad checkpointing, masking
  unit-check passed every driver start.
- Resume engineering that worked: checkpoint every 200 steps (bf16,
  64 MB hashed chunks, rotating dirs), host poller heartbeat ~90 s +
  incremental chunk pull during training (steps 400/600/800/1000/1400 all
  pulled and sha256-verified before session 1 died), deterministic manifest
  (hash 07c47c84…, identical across all sessions), resume with fresh
  optimizer + continuing cosine LR (warm restart).
- Resume pitfalls found: single-file 1.876 GB upload OOM-kills the host
  process (chunked upload mandatory, ~40 s/64 MB chunk + heartbeat between
  chunks); upload to non-existent remote dir = HTTP 500 (mkdir first);
  `colab.py exec --code` drops multi-line code (use exec_file);
  full fp32 CPU state-dict conversion OOM-kills the driver on-box (stream
  tensors GPU-side via safe_open); tied `lm_head.weight` absent from
  named_parameters; non-persistent buffers (positional_embedding, inv_freq)
  absent from state_dict; checkpoint save wall 543 s in session 1
  (safetensors + chunk double-write on slow disk), optimizer state 1.59 GB /
  129 s saved on-box once, not pulled (would double pull time).
- The fatal bug was mine: session-3 driver patch replaced save_file with
  `safetensors.torch.serialize(sd)` to halve disk writes; that API rejects a
  plain tensor dict in this version, so step-1800 and final saves both
  failed silently into the checkpoint error bank. Eval-before-final-save
  ordering saved the CER numbers. Fix (revert to save_file) was applied for
  the rerun, which then lost the session.

## Data
- Mirror is bigger than v2 estimated: 16,182 manifest entries, **19.19 h**
  kept after filtering, 648 speakers (not ~14.5 h).
- Train: **15,787 clips / 18.93 h / 649 speakers** — 15,290 CV16.1 yue
  (hon9kon9ize/commonvoice_16_1_bert_vits2, CC0 underlying) + 497 clips /
  0.75 h CanCLID/zoengjyutgaai capped (4% of hours, does not dominate).
  Repeat cap 3 / speaker cap 120 already yielded 18.18 h CV, so no cap
  relaxation was needed.
- Filtering as v2: 0.5–20 s, no ASCII digits, unspaced CJK, sentence-
  disjoint from ALL eval. Manifest of train ids saved (manifest.json).
- Eval: colloquial held-out 160 CV clips / 11.7 min (20 code-switched,
  reported separately); FLEURS yue_hant_hk validation 32 (forgetting check).
- MDCC signed-licence and gated official Common Voice remained off-limits;
  no credentials used, no terms accepted.

## Training
Full-param FP32 + AdamW8bit, LR 1e-5 cosine (5% warmup), BS4×accum2=8,
1 epoch = 1,974 planned steps (1,973 executed; last partial accum dropped).
Session 1: steps 0–1730, loss 0.89 (s10) → 0.31 (mid) → 0.27 (s1730).
Resume (fresh optimizer, LR by schedule ~2.1e-6 → ~0): loss 0.269 → 0.204,
peak VRAM 10.48 GB, 0 OOM skips. Grad norms 11–35, clipping at 1.0
throughout, as v1/v2.

## CER (greedy, Cantonese forced, NFKC + strip space/punct, no OpenCC, pooled)
| set | n | baseline | post | Δ |
|---|---|---|---|---|
| Colloquial (CV held-out) | 160 | 9.65% | **8.65%** | **−1.00pp** |
| Code-switch subset | 20 | 18.44% | 18.99% | +0.55pp |
| FLEURS validation | 32 | 5.09% | 7.53% | +2.44pp (1.48×) |

Simplified-marker clips: colloquial 2/160 → 0/160; FLEURS 0/32 → 0/32.
Post output unspaced, half-width punctuation, no spaced degeneration.

Samples (ref / base / post):
1. 行得未啊?等我打埋呢個email先啦 / 行得未呀？等我打埋呢個email先啦～ (5.9%) / 行得未呀?等我打埋呢個email先啦 (5.9%, code-switch kept)
2. 聽講渾水最鍾意J葉太,同埋post佢啲J圖 / 聽講，混水最中意Jay葉太同埋pose佢啲J圖。 (25.0%) / 聽講雲水最鍾意J炎太同埋pose佢啲J圖 (15.0%)
3. 喺GitHub上提交網站問題 / 喺結合上提交網站問題。 (42.9%) / 喺結合上提交網站問題 (42.9%, GitHub still transliterated)
4. 我鍾意你吖 / 我中意你呀～ (40.0%) / 我鍾意你吖 (0.0%)
5. 不帶走一片雲彩 / 北大就一片雲彩。 (42.9%) / 不帶走一片雲彩 (0.0%)
Regression example: 風雨不會沒了期 / exact (0.0%) / 風雨不會抹了旗 (28.6%).

## Checkpoint
- Final (step 1973) weights: **lost** (save crash above).
- Latest local: `ckpt/step1400/thinker_bf16.safetensors`, 1,876,086,808 B,
  sha256 `031f6a62eeb9fe136399294f0c75ebbf05232a04bc2d3347760bcf998b66b983`,
  reassembled from 28 sha-verified 64 MB chunks; safetensors header parsed
  locally (612 BF16 tensors, shapes sane, incl. tied lm_head).
  Config + preprocessor config alongside. Tokenizer files were not pulled
  (stock Qwen3-ASR-0.6B tokenizer applies).
- Intermediate pulled checkpoints 400/600/800/1000 (sha256 in host_state /
  poller log) and partial 1600 were deleted locally to save ~14 GB;
  step-1400 chunks retained.

## Teardown
All three accounts verified "No active sessions found on server"
(a spare Colab account, a spare Colab account, a spare Colab account); active account restored to a spare Colab account
(pre-task). No GitHub push, no HF upload.
Wall: 09:24–14:38 UTC including two session deaths, chunk upload/download
(~19 min each way per checkpoint), and three driver bug-fix relaunches in
session 3.

## Koelony-scale estimate update (labelled estimate)
Measured: ~2.5 s/step at eff. BS8 short clips; 18.93 h epoch ≈ 1,974 steps
≈ 82 min pure training, but checkpoint save (543 s) + pull (~19 min at
~1.6 MB/s) dominate session overhead, and free sessions died at ~35 min
(idle-ish upload), ~2.4 h and ~2.2 h today. 100 h × 2 epochs ≈ 20,800 steps
≈ 14.5 T4-hours pure training; with checkpoint/pull overhead and observed
death rate, budget 6–10 free sessions with resume — or cut checkpoint
frequency/size (save_file direct-to-chunks, pull only final per session).
Data lever remains bigger than compute: CV mirror exhausted at 19 h;
koelony-scale needs MDCC licence decision / LegCo / MCE / conversational
corpora. Code-switch CER did not improve (18.4→19.0%, n=20) — CV read
speech has too little code-switching; that needs targeted data, as koelony's
MCE/hotword curriculum shows. Options for the maintainer (not actions): (a) one more
session to rerun 1400→1973 with fixed save and pull final weights (~1 h);
(b) scale data first (licence/corpora decisions) then train; (c) 1.7B with
8-bit Adam (tight, unproven); (d) publish step-1400 or final weights.
