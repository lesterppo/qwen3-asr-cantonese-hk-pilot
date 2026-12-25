# Qwen3-ASR-0.6B Cantonese (Hong Kong) — pilot fine-tune

Can you train a [Koelony](https://huggingface.co/koelony)-style Hong Kong
Cantonese ASR model on a **free Google Colab T4**? This repo is the
end-to-end answer: yes — full-parameter fine-tune of
[`Qwen/Qwen3-ASR-0.6B`](https://huggingface.co/Qwen/Qwen3-ASR-0.6B)
(revision `5eb14417`) on ~19 hours of public Cantonese read speech,
trained, evaluated, packaged (BF16 + GGUF) and verified, with the
training code and honest results.

**Weights:** [`lesterppo/Qwen3-ASR-0.6B-Cantonese-HK-pilot`](https://huggingface.co/lesterppo/Qwen3-ASR-0.6B-Cantonese-HK-pilot) on Hugging Face (BF16 + GGUF).

This is a small, honestly-scoped pilot. It is **not affiliated with
Koelony**; their
[`koelony/Qwen3-ASR-0.6B-Cantonese-HK`](https://huggingface.co/koelony/Qwen3-ASR-0.6B-Cantonese-HK)
is a separate, much more extensively trained model (multi-corpus data
including MDCC, LegCo and MCE) reporting substantially lower CER on
standard benchmarks. We do not claim parity with it. Koelony's published
engineering notes (data-curation rules, the left-padding loss-masking bug)
informed this run — see Credits.

## Results

Greedy decoding, `language="Cantonese"` forced, CER pooled after NFKC
normalization and stripping whitespace/punctuation (no OpenCC).
Held-out sets are sentence-disjoint from training.

| Test set | n | Stock Qwen3-ASR-0.6B | This fine-tune |
|---|---|---|---|
| Colloquial held-out (Common Voice yue) | 160 | 9.65% | **8.71%** |
| Code-switching subset | 20 | 18.44% | 18.99% (no gain) |
| FLEURS yue_hant_hk validation (forgetting check) | 32 | 5.09% | 7.95% |

Simplified-Chinese marker clips: 0/160 on the colloquial set.
Raw per-clip results: [`results/`](results/). Full run reports:
[`docs/`](docs/) (v1 probe → v2 → v3 → tail rerun).

### Honest limitations

- **Code-switching not improved** (18.44% → 18.99%, n=20): read-speech
  training data lacks natural Cantonese–English mixing; e.g. "GitHub"
  may be transliterated as 結合. That needs targeted data (Koelony's
  MCE/hotword curriculum is the reference approach).
- **Forgetting:** formal/read-speech accuracy regressed (FLEURS
  5.09% → 7.95%). Other languages were not evaluated and are likely
  degraded versus the stock multilingual model.
- **Read-speech bias:** mostly prompted read speech, not spontaneous
  conversation or noisy/far-field audio.
- **Silence hallucination:** pair inference with a VAD/energy gate.
- Hotword/context biasing was not trained.

## Weights

Weights are **not in this git repo** (BF16 1.876 GB + GGUF ~2.1 GB
exceed GitHub limits). They are published on Hugging Face:
[**`lesterppo/Qwen3-ASR-0.6B-Cantonese-HK-pilot`**](https://huggingface.co/lesterppo/Qwen3-ASR-0.6B-Cantonese-HK-pilot)
— BF16 safetensors for `from_pretrained`, GGUF Q8_0 / Q6_K / Q4_K_M +
mmproj-Q8_0 under `gguf/` for llama.cpp, with the model card and usage
examples there. The exact artifacts are identified by SHA-256 in
[`WEIGHTS_SHA256SUMS`](WEIGHTS_SHA256SUMS):

- BF16 `model.safetensors` (612 tensors, `thinker.` key prefix):
  `7cff4bbfed241f85a22f81f684384ee639c51b5bda59135bc2918dd0a16455ea`
- GGUF Q8_0 / Q6_K / Q4_K_M + mmproj-Q8_0 (llama.cpp; Q8_0 transcripts
  identical to BF16 on a 5-clip spot-check, Q6_K 4/5, Q4_K_M converted
  but not transcription-tested).

The HF model card is also kept here as [`MODEL_CARD.md`](MODEL_CARD.md).

## Training summary

- **Data (18.93 h, 15,787 clips, 649 speakers):** Common Voice 16.1
  Cantonese via the ungated CC0 mirror
  `hon9kon9ize/commonvoice_16_1_bert_vits2`, plus capped
  `CanCLID/zoengjyutgaai` (~4% of hours). MDCC (signed licence) and
  gated official Common Voice were **not** used. Filtering: 0.5–20 s,
  ASCII-digit transcripts dropped, CJK unspaced, repeat cap 3, speaker
  cap 120, train sentences disjoint from all eval sentences.
  Manifest: [`results/manifest.json`](results/manifest.json).
- **Method:** full-parameter, FP32 weights + 8-bit AdamW — the only
  full-parameter route that fits a free Colab T4 (15 GB): FP16 autocast
  overflows (grad norm Inf), BF16 is emulated/slow on sm_75, standard
  AdamW OOMs. LR 1e-5 cosine + warmup, effective batch 8, 1 epoch /
  1,973 steps, gradient checkpointing, peak VRAM ~10.5–11.9 GB.
- **Stack:** torch 2.14.1+cu130, transformers 4.57.6, qwen-asr 0.0.6,
  datasets 5.0.1, accelerate 1.12.0, bitsandbytes 0.51.0.
- Free-tier sessions die mid-run: checkpoint every ~200 steps and pull
  incrementally in 64 MB hashed chunks; resume with fresh optimizer +
  continuing LR schedule. See [`docs/pitfalls.md`](docs/pitfalls.md).

## Reproduction outline

1. Provision a free Colab T4 (or any ≥15 GB GPU). Install the pinned
   stack above (`pip install qwen-asr==0.0.6 transformers==4.57.6
   bitsandbytes datasets accelerate`).
2. Run [`training/train_driver.py`](training/train_driver.py) on the
   GPU box: it downloads the base model + datasets, builds the
   manifest, unit-checks label masking, evaluates the baseline, trains
   1 epoch with periodic checkpoints, and evaluates the result.
   [`training/train_driver_resume_tail.py`](training/train_driver_resume_tail.py)
   is the resume-from-checkpoint variant (step 1400 → 1973) with the
   save-path smoke test.
3. Package: [`packaging/package_hf.py`](packaging/package_hf.py)
   restores the `thinker.` key prefix for `from_pretrained`;
   [`packaging/verify_package.py`](packaging/verify_package.py)
   load-and-transcribe checks the packaged directory.
4. GGUF: [`packaging/gguf_driver.py`](packaging/gguf_driver.py) +
   commands in [`docs/pitfalls.md`](docs/pitfalls.md) (llama.cpp main
   supports Qwen3-ASR conversion via `conversion/qwen3vl.py`).

Paths/accounts in the drivers are parameterized for a generic Colab
box; adapt the checkpoint-transfer steps to your own setup.

## Licence and credits

Apache-2.0 (code and base model). Training data CC0 (Mozilla Common
Voice contributors; CanCLID zoengjyutgaai). Thanks to the Qwen team
for Qwen3-ASR, Common Voice contributors, CanCLID, and Koelony for
their published engineering notes. No affiliation with or endorsement
by any of them.
