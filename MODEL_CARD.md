---
license: apache-2.0
language:
- yue
- zh
- en
base_model: Qwen/Qwen3-ASR-0.6B
base_model_relation: finetune
pipeline_tag: automatic-speech-recognition
library_name: transformers
tags:
- qwen3-asr
- cantonese
- yue-HK
- automatic-speech-recognition
---

# Qwen3-ASR-0.6B Cantonese (Hong Kong) — community fine-tune

A full-parameter fine-tune of [`Qwen/Qwen3-ASR-0.6B`](https://huggingface.co/Qwen/Qwen3-ASR-0.6B)
(revision `5eb144179a02acc5e5ba31e748d22b0cf3e303b0`) for Hong Kong Cantonese
speech recognition. It outputs Hong Kong Traditional Chinese with colloquial
characters (係, 喺, 嘅, 咗) and keeps English words in English where the
training data did.

This is a small, honestly-scoped pilot fine-tune trained on ~19 hours of
public Cantonese read speech on a free-tier Colab T4. It improves colloquial
Cantonese CER over the stock model on our held-out set (below), does **not**
improve Cantonese–English code-switching, and forgets some formal/read-speech
accuracy. It is not affiliated with Koelony; their
[`koelony/Qwen3-ASR-0.6B-Cantonese-HK`](https://huggingface.co/koelony/Qwen3-ASR-0.6B-Cantonese-HK)
is a separate, much more extensively trained model (multi-corpus data
including MDCC, LegCo and MCE) and reports substantially lower CER on
standard benchmarks (e.g. FLEURS yue_hant_hk 5.70%, Common Voice yue 5.12%,
MDCC 3.29%, MCE 6.98%). Those numbers are on different test sets with
different normalization than ours and are **not** directly comparable; we do
not claim parity with it.

## Usage

```python
import torch
from qwen_asr import Qwen3ASRModel  # pip install qwen-asr

asr = Qwen3ASRModel.from_pretrained(
    "<this-repo>",
    dtype=torch.bfloat16,
    device_map="cuda:0",
    max_new_tokens=256,
)
# Force Cantonese for Hong Kong Cantonese input
print(asr.transcribe(audio="sample.wav", language="Cantonese")[0].text)
```

`generation_config.json` sets `eos_token_id: [151643, 151645]`; without both
EOS ids generation can loop to the token limit.

Pair inference with a voice-activity / energy gate: like the stock model,
this fine-tune can hallucinate plausible Cantonese text on silence or steady
noise.

## Training

- **Base:** `Qwen/Qwen3-ASR-0.6B` @ `5eb14417` (Apache-2.0), full-parameter
  fine-tune, no LoRA adapter.
- **Data (~18.93 h, 15,787 clips, 649 speakers):**
  - Common Voice 16.1 Cantonese (yue/zh-HK validated) via the ungated CC0
    mirror `hon9kon9ize/commonvoice_16_1_bert_vits2` (underlying Common Voice
    data is CC0).
  - `CanCLID/zoengjyutgaai`, capped (~4% of hours, single speaker).
  - MDCC (signed licence) and gated official Common Voice were **not** used.
  - Filtering: 0.5–20 s clips, transcripts containing ASCII digits dropped,
    CJK transcripts unspaced, repeat cap 3 per sentence, speaker cap 120,
    training sentences disjoint from all evaluation sentences.
- **Method:** FP32 weights + 8-bit AdamW (the only full-parameter route that
  fits a free Colab T4; FP16 autocast overflows, standard AdamW OOMs),
  LR 1e-5 cosine with warmup, effective batch 8, 1 epoch / 1,973 steps,
  gradient checkpointing. The qwen-asr collator's left-padding loss-masking
  bug was patched (mask from the first real token via `attention_mask`) and
  label decoding unit-checked before training.

## Evaluation

Greedy decoding, `language="Cantonese"` forced, CER pooled over clips after
NFKC normalization and stripping whitespace/punctuation (no OpenCC
conversion). Held-out sets were sentence-disjoint from training.

| Test set | n | Stock Qwen3-ASR-0.6B | This model |
|---|---|---|---|
| Colloquial held-out (Common Voice yue) | 160 | 9.65% | **8.71%** |
| Code-switching subset of the above | 20 | 18.44% | 18.99% (no gain) |
| FLEURS yue_hant_hk validation (forgetting check) | 32 | 5.09% | 7.95% |

Simplified-Chinese marker clips: 0/160 on the colloquial set.

## Limitations

- **Code-switching not improved** (18.44% → 18.99% CER on n=20): read-speech
  training data lacks natural Cantonese–English mixing; e.g. "GitHub" may be
  transliterated as 結合.
- **Forgetting:** formal/read-speech accuracy regressed (FLEURS 5.09% →
  7.95%). Other languages were not evaluated and are likely degraded versus
  the stock multilingual model.
- **Read-speech bias:** training data is mostly prompted read speech, not
  spontaneous conversation, noisy audio, or far-field speech.
- **Silence hallucination:** use a VAD/energy gate (see Usage).
- Hotword/context biasing was not trained; do not expect koelony-style
  glossary biasing behaviour.

## Licence and credits

Apache-2.0, following the base model. Training data is CC0 (Common Voice
contributors; CanCLID zoengjyutgaai). Thanks to the Qwen team for
Qwen3-ASR, Mozilla Common Voice contributors, CanCLID, and Koelony, whose
published engineering notes (data curation rules and the left-padding
loss-masking bug) informed this training run. No affiliation with or
endorsement by any of them.

## GGUF (llama.cpp)

GGUF builds are in `gguf/` (converted with llama.cpp commit `336d459`,
which registers `Qwen3ASRForConditionalGeneration` conversion; the audio
projector is a separate mmproj file, as in Koelony's layout):

| File | Size |
|---|---|
| `gguf/Qwen3-ASR-0.6B-Cantonese-HK-pilot.Q8_0.gguf` | 804,755,840 B |
| `gguf/Qwen3-ASR-0.6B-Cantonese-HK-pilot.Q6_K.gguf` | 622,735,744 B |
| `gguf/Qwen3-ASR-0.6B-Cantonese-HK-pilot.Q4_K_M.gguf` | 484,222,336 B |
| `gguf/Qwen3-ASR-0.6B-Cantonese-HK-pilot.mmproj-Q8_0.gguf` | 214,392,928 B (required with any of the above) |

SHA-256 values are in `SHA256SUMS`. Spot-check on 5 held-out colloquial
clips (including code-switched `GitHub` / `email` / `Deep Speech` clips):
Q8_0 transcripts were identical to the BF16 model on 5/5 clips, Q6_K on
4/5 (one character variant, 稱為 vs 稱爲); pooled CER on those 5 clips was
16.49% for both BF16 and Q8_0, 15.46% for Q6_K. Q4_K_M was converted but
not transcription-tested. This is a 5-clip spot-check, not a benchmark.

```bash
llama-server \
  -m gguf/Qwen3-ASR-0.6B-Cantonese-HK-pilot.Q6_K.gguf \
  --mmproj gguf/Qwen3-ASR-0.6B-Cantonese-HK-pilot.mmproj-Q8_0.gguf \
  --host 127.0.0.1 --port 8180 -c 4096 -np 1
```

Then POST an OpenAI-compatible chat completion with an `input_audio`
content part (base64 WAV, `temperature: 0`); the reply looks like
`language Cantonese<asr_text>…` and the transcript is the part after
`<asr_text>`. A comma-separated hotword list can be put in a `system`
message, but note this fine-tune was **not** trained for hotword/context
biasing (see Limitations), so do not expect Koelony-style glossary
behaviour.
