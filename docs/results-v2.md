# Koelony-style 0.6B Cantonese ASR pilot v2 — 2026-12-20

**Verdict: YELLOW (marginal GREEN by the preregistered gate).** Colloquial
held-out CER improved slightly (9.94% → 9.83%, n=80) and FLEURS forgetting was
contained (5.09% → 6.57%, 1.29×, vs v1's 5.94% → 22.16% blow-up), so the v1
failure mode is fixed — but the colloquial gain is only 0.11pp at pilot scale,
well within noise. Data/LR fixes work directionally; 3.75 h at LR 5e-6 is not
enough to move CER materially.

## Setup
- Final run account a spare Colab account, Tesla T4 15,637 MiB sm_75 verified on-box,
  13.6 GB RAM, 120 GB disk. Stack pinned to v1-proven: torch 2.14.1+cu130,
  transformers 4.57.6, qwen-asr 0.0.6, datasets 5.0.1, accelerate 1.12.0,
  bitsandbytes 0.51.0. Model Qwen/Qwen3-ASR-0.6B, 0.782B params, train
  `model.thinker`, FP32 + AdamW8bit, grad checkpointing.
- Masking unit-check passed (labels decode exactly to
  `language Cantonese<asr_text>{ref}<|im_end|>` on mixed-length batch).
- Session deaths: first two sessions (a spare Colab account, a spare Colab account) vanished
  mid-training at ~step 110–120 with no error ("No active sessions found on
  server" on next poll). Third session (a spare Colab account) completed with a kernel
  heartbeat exec every ~100 s during polling — correlation, not proven cause.
  Deterministic seed/data, so reruns were identical up to death point.

## Data
- Train: 3,030 clips / 3.75 h, 582 speakers.
  - 2,533 clips Common Voice 16.1 Cantonese via ungated mirror
    `hon9kon9ize/commonvoice_16_1_bert_vits2` (CC0 underlying; 16,182-entry
    manifest, all YUE; raw.zip 4.21 GB downloaded directly — datasets
    streaming gives zip:// paths with no bytes / AudioDecoder objects).
    Pool 5,465 clips / 6.50 h / 638 speakers sampled before selection.
  - 497 clips / 0.75 h `CanCLID/zoengjyutgaai` saamgwokjinji (CC0,
    single-speaker storytelling, capped).
- Dead ends: MDCC original requires signed licence (sign + email) — not
  circumvented via the HF mirror. Official mozilla-foundation Common Voice
  on HF is gated/removed — CC0 mirror used instead. No credentials used, no
  terms accepted for the maintainer.
- Filtering: 0.5–20 s, no ASCII digits, unspaced CJK transcripts (English
  kept spaced), sentence-disjoint from ALL eval sentences, repeat cap 3,
  speaker cap 120 clips.
- Eval: colloquial held-out 80 CV clips / 5.8 min (10 code-switched,
  sentence-disjoint); FLEURS yue_hant_hk validation 32 clips (forgetting
  check; baseline 5.09% here vs 5.94% in v1 — same selection method,
  streaming order/decode path differs slightly).

## Training
Full-param FP32 + AdamW8bit, LR 5e-6 cosine (5% warmup), BS4×accum2=8,
1 epoch = 379 steps, 1,173 s wall, peak VRAM 11.89 GB, 0 OOM skips,
throughput 11.5× realtime (v1: 15.5× on longer FLEURS clips).
Loss 1.29 (s1) → 0.49 (s10) → ~0.22–0.27 plateau (s370: 0.265).
Grad norms 10–31 throughout — clipping at 1.0 every step, same as v1.

## CER (greedy, Cantonese forced, NFKC + strip space/punct, no OpenCC, pooled)
| set | n | baseline | post | Δ |
|---|---|---|---|---|
| Colloquial (CV held-out) | 80 | 9.94% | **9.83%** | −0.11pp |
| FLEURS validation | 32 | 5.09% | 6.57% | +1.48pp (1.29×) |

Samples (ref / base / post):
1. 派口罩係啱,但錯在timing錯 / 屁口罩係啱，但錯在太聰錯。 / 派口就係啱,但錯在太明錯 (both 46.7% — "timing" still transliterated)
2. 行得未啊?等我打埋呢個email先啦 / 行得未呀？等我打埋呢個email先啦～ / 行得未呀?等我打埋呢個email先啦 (5.9% both, code-switch kept)
3. 好唔捨得bb大得咁快呀 / 好唔捨得，BB大得咁快啊～ / 好唔捨得B B大得咁快呀 (27.3% → 18.2%)
4. 我哋亦喺度製作緊一套稱為Deep Speech嘅開放源碼語音識別引擎 / exact-ish (0.0%) / exact (0.0%)
5. 聽講上帝會註銷Carrie喺天堂嘅位置 / …注销Carrie… (10.5%) / …注销Kerry… (31.6%, simplified 注销 in both)

Style: post output drops full-width punctuation/spacing (matches unspaced
training targets), no spaced-character degeneration, simplified-marker clips
1/80 both before and after. English code-switch words mostly kept in English
(email, DeepSpeech, OK); names/hard loans still transliterated (timing, gag,
tag, high).

## Checkpoint
BF16 thinker safetensors saved on-box (1,876,086,808 B, sha256
146b9ca5ece401f03b819ee96d2e485da93dcf607e15d579b47f2f5d966f1172), split into
hashed chunks. Pull: 256 MB chunks mostly timed out in the wrapper; re-split
to 64 MB and pulled c04–c20 (17/28 chunks, all sha256-verified) plus
chunk_00 (= c00–c03, verified) before the session died during c21. **Final
checkpoint is incomplete locally (21/28 chunks ≈ 75%) and the remainder died
with the session — weights not usable.** Manifest + chunk hashes banked in
ckpt/. Lesson: pull in ≤64 MB chunks from the start, or accept checkpoint
loss on free tier; download throughput ~1.6 MB/s effective.

## Teardown
Session already gone at teardown ("not-found" on stop); verified "No active
sessions found on server" on a spare Colab account; active account restored to a spare Colab account
(the pre-task active account). No GitHub push, no HF upload.
Wall: ~08:02–09:24 UTC including two dead sessions and checkpoint pull;
final clean driver run 1,638 s.

## Koelony-scale estimate (labelled estimate)
v2 throughput 11.5× realtime at BS4 short clips. 100 h × 2 epochs ≈ 17.4
T4-hours ≈ 3–4 free sessions given observed session-death rate (2 of 3
sessions died mid-run today) — checkpoint/resume between sessions is
mandatory, and checkpoint pull at ~1.6 MB/s costs ~20 min per 1.9 GB.
Bigger lever than compute: data scale/quality (CV yue full ~14.5 h in this
mirror alone; MDCC needs signed licence; LegCo/MCE/conversational corpora
unexplored) and LR/schedule — loss plateaued early at 5e-6 with grad norms
≫ clip threshold, suggesting LR 1e-5 with colloquial data (not FLEURS) or
2 epochs may move CER more. Next pilot: full CV mirror (~12 h train after
eval holdout), LR 1e-5, 1 epoch, same dual eval with larger colloquial n.
