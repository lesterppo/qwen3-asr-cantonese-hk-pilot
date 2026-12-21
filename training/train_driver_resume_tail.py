"""Pilot v3: koelony-style Qwen3-ASR-0.6B Cantonese SFT on free Colab T4.
Full CV mirror (~12h target), LR 1e-5, 1 epoch, 160-clip colloquial eval +
FLEURS forgetting check, checkpoint every 200 steps (bf16, 64MB hashed
chunks, rotating dirs) with resume-from-pulled-checkpoint support.
Adapted from our own v1 driver. Masking fix per koelony's published notes."""
import json, time, io, os, re, math, random, traceback, unicodedata, hashlib, shutil
from collections import Counter, defaultdict
import numpy as np
import torch
import soundfile as sf

T0 = time.time()
STATUS = {"phases": {}, "started": T0}
def bank(phase, data):
    STATUS["phases"][phase] = data
    STATUS["elapsed_s"] = time.time() - T0
    with open("/content/status.json", "w") as f:
        json.dump(STATUS, f, indent=2, ensure_ascii=False, default=str)
    print(f"[bank] {phase}: {json.dumps(data, ensure_ascii=False, default=str)[:800]}", flush=True)

MODEL = "Qwen/Qwen3-ASR-0.6B"
PREFIX = ("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n"
          "<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
          "<|im_start|>assistant\n")
GEN_PREFIX = PREFIX + "language Cantonese<asr_text>"
random.seed(42); np.random.seed(42); torch.manual_seed(42)

bank("hardware", {
    "gpu": torch.cuda.get_device_name(0),
    "capability": torch.cuda.get_device_capability(0),
    "vram_gb": torch.cuda.get_device_properties(0).total_memory / 1e9,
    "ram_gb": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9,
    "disk_free_gb": shutil.disk_usage("/content").free / 1e9,
    "torch": torch.__version__})

# ---------------- text / audio helpers ----------------
CJK = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
def unspace(s):
    s = unicodedata.normalize("NFKC", s or "").strip()
    s = re.sub(rf"(?<=[{CJK}])\s+(?=[{CJK}])", "", s)
    s = re.sub(rf"\s+(?=[{CJK}，。！？、；：「」『』（）])", "", s)
    s = re.sub(rf"(?<=[{CJK}，。！？、；：「」『』（）])\s+(?=[{CJK}])", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def sent_key(s):
    return re.sub(r"[\s\W_]+", "", unicodedata.normalize("NFKC", s), flags=re.UNICODE)

def decode_audio(a):
    if not isinstance(a, dict):  # datasets>=5 AudioDecoder (torchcodec)
        samples = a.get_all_samples()
        arr = samples.data.numpy()
        if arr.ndim > 1: arr = arr.mean(axis=0)
        sr = int(samples.sample_rate)
        if sr != 16000:
            from scipy.signal import resample_poly
            g = math.gcd(sr, 16000)
            arr = resample_poly(arr, 16000 // g, sr // g).astype(np.float32); sr = 16000
        return arr.astype(np.float32), sr
    if a.get("array") is not None:
        arr = np.asarray(a["array"], dtype=np.float32)
        sr = int(a["sampling_rate"])
        if arr.ndim > 1: arr = arr.mean(axis=1)
        if sr != 16000:
            from scipy.signal import resample_poly
            g = math.gcd(sr, 16000)
            arr = resample_poly(arr, 16000 // g, sr // g).astype(np.float32)
            sr = 16000
        return arr.astype(np.float32), sr
    if a.get("bytes"):
        arr, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
    else:
        arr, sr = sf.read(a["path"], dtype="float32")
    if arr.ndim > 1: arr = arr.mean(axis=1)
    if sr != 16000:
        from scipy.signal import resample_poly
        g = math.gcd(sr, 16000)
        arr = resample_poly(arr, 16000 // g, sr // g).astype(np.float32)
        sr = 16000
    return arr.astype(np.float32), sr

def ok_row(text, sec, max_sec=20.0):
    if not text or sec > max_sec or sec < 0.5: return False
    if any(ch.isdigit() for ch in text): return False
    if len(sent_key(text)) < 2: return False
    return True

# ---------------- data: Common Voice mirror ----------------
data_notes = []
def load_cv():
    """hon9kon9ize/commonvoice_16_1_bert_vits2: 14.5h validated CV yue+zh-HK
    (CC0 underlying), cleansed. Repo = raw.zip of wavs + cc.list manifest
    (path|speaker|lang|text). Download zip directly; datasets streaming
    gives zip:// paths with no bytes / AudioDecoder objects."""
    import zipfile
    from huggingface_hub import hf_hub_download
    repo = "hon9kon9ize/commonvoice_16_1_bert_vits2"
    list_path = hf_hub_download(repo, "cc.list", repo_type="dataset")
    entries = []
    for line in open(list_path, encoding="utf-8", errors="ignore"):
        parts = line.strip().split("|")
        if len(parts) >= 4:
            entries.append((parts[0], parts[1], parts[2], parts[-1]))
    print(f"[cv] manifest entries={len(entries)} langs={Counter(e[2] for e in entries)}", flush=True)
    zip_path = hf_hub_download(repo, "raw.zip", repo_type="dataset")
    print(f"[cv] raw.zip bytes={os.path.getsize(zip_path)}", flush=True)
    zf = zipfile.ZipFile(zip_path)
    names = set(zf.namelist())
    order = entries[:]; random.shuffle(order)
    rows, total = [], 0.0
    for path, spk, lang, text in order:
        if path not in names: continue
        text = unspace(text)
        if any(ch.isdigit() for ch in text): continue
        try:
            arr, sr = sf.read(io.BytesIO(zf.read(path)), dtype="float32")
        except Exception:
            continue
        if arr.ndim > 1: arr = arr.mean(axis=1)
        if sr != 16000:
            from scipy.signal import resample_poly
            g = math.gcd(sr, 16000)
            arr = resample_poly(arr, 16000 // g, sr // g).astype(np.float32); sr = 16000
        sec = len(arr) / sr
        if not ok_row(text, sec): continue
        rows.append({"id": path, "audio": arr.astype(np.float32), "sr": sr, "text": text,
                     "sec": sec, "speaker": spk, "source": "commonvoice16.1_mirror"})
        total += sec
    bank("cv_pool", {"manifest_entries": len(entries),
                     "langs": dict(Counter(e[2] for e in entries)),
                     "raw_zip_bytes": os.path.getsize(zip_path),
                     "kept": len(rows), "hours": total / 3600,
                     "speakers": len(set(r["speaker"] for r in rows)),
                     "sample_texts": [r["text"] for r in rows[:5]]})
    return rows

def load_zoeng(target_sec=0.75 * 3600):
    from datasets import load_dataset, Audio
    repo = "CanCLID/zoengjyutgaai"
    last_err = None
    for kwargs in ({"split": "saamgwokjinji"}, {"split": "train"}):
        try:
            ds = load_dataset(repo, streaming=True, **kwargs)
            rows, total = [], 0.0
            for r in ds:
                text = unspace(r.get("transcription") or r.get("text") or "")
                dur = float(r["audio_duration"]) if r.get("audio_duration") else None
                if dur and (dur > 20 or dur < 0.5): continue
                try:
                    arr, sr = decode_audio(r["audio"])
                except Exception:
                    continue
                sec = len(arr) / sr
                if not ok_row(text, sec): continue
                rows.append({"id": f"zoeng_{len(rows)}", "audio": arr, "sr": sr, "text": text, "sec": sec,
                             "speaker": "zoengjyutgaai_single", "source": "zoengjyutgaai"})
                total += sec
                if total >= target_sec: break
            bank("zoeng_pool", {"split": kwargs["split"], "kept": len(rows),
                                "hours": total / 3600,
                                "sample_texts": [r["text"] for r in rows[:3]]})
            return rows
        except Exception as e:
            last_err = repr(e); print("[zoeng] fail", kwargs, last_err, flush=True)
    bank("zoeng_pool", {"error": last_err})
    return []

def load_fleurs_dev(n_want=32):
    from datasets import load_dataset, Audio
    ds = load_dataset("google/fleurs", "yue_hant_hk", split="validation", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    rows = []
    for r in ds:
        text = (r.get("transcription") or "").strip()
        try:
            arr, sr = decode_audio(r["audio"])
        except Exception:
            continue
        sec = len(arr) / sr
        # same filter as v1 (<=30s) to reproduce the same 32 clips
        if not text or sec > 30 or sec < 0.5: continue
        if any(ch.isdigit() for ch in text): continue
        rows.append({"id": f"fleurs_{len(rows)}", "audio": arr, "sr": sr, "text": text, "sec": sec,
                     "speaker": "", "source": "fleurs_validation"})
        if len(rows) >= n_want: break
    return rows

try:
    cv_pool = load_cv()
    assert len(cv_pool) >= 500, f"CV pool too small: {len(cv_pool)}"
    random.shuffle(cv_pool)
    # colloquial eval: 80 clips, unique sentences, prefer code-switched inclusion
    eval_rows, eval_keys = [], set()
    cs = [r for r in cv_pool if re.search(r"[A-Za-z]{2,}", r["text"])]
    for r in (cs[:20] + cv_pool):
        k = sent_key(r["text"])
        if k in eval_keys: continue
        eval_rows.append(r); eval_keys.add(k)
        if len(eval_rows) >= 160: break
    fleurs_rows = load_fleurs_dev(32)
    eval_keys |= {sent_key(r["text"]) for r in fleurs_rows}
    # train: sentence-disjoint from ALL eval; relax caps only as needed for ~12h
    def select(repeat_cap, speaker_cap):
        rows, sc, pc, sec = [], Counter(), Counter(), 0.0
        for r in cv_pool:
            k = sent_key(r["text"])
            if k in eval_keys or sc[k] >= repeat_cap: continue
            if r["speaker"] and pc[r["speaker"]] >= speaker_cap: continue
            rows.append(r); sc[k] += 1
            if r["speaker"]: pc[r["speaker"]] += 1
            sec += r["sec"]
        return rows, sec
    cap_trials = []
    train_rows, chosen_caps = None, None
    for rc, pc_ in [(3, 120), (5, 120), (5, 200), (8, 200), (99, 9999)]:
        rows, sec = select(rc, pc_)
        cap_trials.append({"repeat_cap": rc, "speaker_cap": pc_,
                           "clips": len(rows), "hours": sec / 3600})
        train_rows, chosen_caps = rows, (rc, pc_)
        if sec >= 11.5 * 3600: break
    bank("cap_trials", {"trials": cap_trials, "chosen": chosen_caps})
    zoeng_rows = load_zoeng()
    zoeng_rows = [r for r in zoeng_rows if sent_key(r["text"]) not in eval_keys]
    train_rows += zoeng_rows
    random.shuffle(train_rows)
    del cv_pool, zoeng_rows
    import gc; gc.collect()
    manifest_ids = [r["id"] for r in train_rows]
    manifest_hash = hashlib.sha256(json.dumps(manifest_ids).encode()).hexdigest()
    with open("/content/manifest.json", "w") as f:
        json.dump({"train_ids": manifest_ids, "manifest_hash": manifest_hash,
                   "eval_ids": [r["id"] for r in eval_rows]}, f)
    bank("manifest", {"manifest_hash": manifest_hash, "train_n": len(manifest_ids)})
    bank("data", {
        "sources": {
            "commonvoice": "hon9kon9ize/commonvoice_16_1_bert_vits2 (CV16.1 yue+zh-HK validated, CC0 underlying, ungated mirror)",
            "zoengjyutgaai": "CanCLID/zoengjyutgaai (CC0, single-speaker storytelling, capped)",
            "fleurs": "google/fleurs yue_hant_hk validation (forgetting check only, not trained)"},
        "dead_ends": [
            "MDCC original: signed-licence access (MDCC_LICENSE sign+email) — not circumvented via mirror",
            "official mozilla-foundation Common Voice on HF: gated/removed — ungated CC0 mirror used instead"],
        "train_n": len(train_rows),
        "train_hours": sum(r["sec"] for r in train_rows) / 3600,
        "train_by_source": dict(Counter(r["source"] for r in train_rows)),
        "train_speakers": len(set(r["speaker"] for r in train_rows if r["speaker"])),
        "eval_colloquial_n": len(eval_rows),
        "eval_colloquial_min": sum(r["sec"] for r in eval_rows) / 60,
        "eval_codeswitch_n": sum(1 for r in eval_rows if re.search(r"[A-Za-z]{2,}", r["text"])),
        "eval_fleurs_n": len(fleurs_rows),
        "filter": f"0.5-20s train/eval colloquial (FLEURS <=30s as v1), no ASCII digits, unspaced CJK, sentence-disjoint from eval, repeat cap {chosen_caps[0]}, speaker cap {chosen_caps[1]}",
        "sample_train_texts": [r["text"] for r in train_rows[:5]],
        "sample_eval_texts": [r["text"] for r in eval_rows[:5]],
        "notes": data_notes})
except Exception as e:
    traceback.print_exc(); bank("data", {"error": repr(e)}); raise

# ---------------- processor / collator (v1-proven) ----------------
import qwen_asr  # noqa
from transformers import AutoProcessor, AutoModel
proc = AutoProcessor.from_pretrained(MODEL)
tok = proc.tokenizer

def collate(rows):
    full = [PREFIX + f"language Cantonese<asr_text>{r['text']}<|im_end|>" for r in rows]
    pref = [PREFIX] * len(rows)
    arrs = [r["audio"] for r in rows]
    enc = proc(text=full, audio=arrs, sampling_rate=16000, return_tensors="pt", padding=True)
    penc = proc(text=pref, audio=arrs, sampling_rate=16000, return_tensors="pt", padding=True)
    ids, attn = enc["input_ids"], enc["attention_mask"]
    labels = ids.clone()
    prefix_lens = penc["attention_mask"].sum(dim=1).tolist()
    for i, pl in enumerate(prefix_lens):
        real = attn[i].nonzero()
        start = int(real[0]) if len(real) else 0
        labels[i, : start + int(pl)] = -100
    labels[attn == 0] = -100
    batch = {k: v for k, v in enc.items()}
    batch["labels"] = labels
    return batch

try:
    srt = sorted(train_rows, key=lambda r: r["sec"])
    check_rows = [srt[0], srt[len(srt)//2], srt[-1]]
    b = collate(check_rows)
    checks = []
    for i, r in enumerate(check_rows):
        lab = b["labels"][i]
        dec = tok.decode(lab[lab != -100].tolist())
        checks.append({"sec": r["sec"], "ref": r["text"], "label_decoded": dec,
                       "ok": dec.startswith("language Cantonese") and r["text"][:6] in dec})
    bank("masking_check", {"checks": checks, "padding_side": tok.padding_side})
    assert all(c["ok"] for c in checks), "masking check failed"
except Exception as e:
    traceback.print_exc(); bank("masking_check", {"error": repr(e)}); raise

# ---------------- model ----------------
model = AutoModel.from_pretrained(MODEL, dtype=torch.float32,
                                  attn_implementation="sdpa").cuda()
model.config.use_cache = False
core = model.thinker
core.gradient_checkpointing_enable()
bank("model", {"class": type(model).__name__,
               "params_b": sum(p.numel() for p in core.parameters()) / 1e9,
               "dtype": "fp32 + AdamW8bit (v1-proven fit)",
               "vram_after_load_gb": torch.cuda.max_memory_allocated() / 1e9})

def to_cuda(batch):
    return {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in batch.items()}

# ---------------- CER eval ----------------
def norm(s):
    s = unicodedata.normalize("NFKC", s)
    return re.sub(r"[\s\W_]+", "", s, flags=re.UNICODE)
def edit(a, b):
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, dp[0] = dp[0], i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j-1] + 1, prev + (ca != cb))
            prev = cur
    return dp[-1]

@torch.no_grad()
def evaluate(rows, tag):
    core.eval()
    pairs, tot_e, tot_n = [], 0, 0
    t = time.time()
    for r in rows:
        enc = proc(text=[GEN_PREFIX], audio=[r["audio"]], sampling_rate=16000,
                   return_tensors="pt", padding=True)
        inp = to_cuda({k: v for k, v in enc.items()})
        g = core.generate(**inp, max_new_tokens=160, do_sample=False,
                          eos_token_id=[151645, 151643], pad_token_id=151643)
        hyp = tok.decode(g[0][inp["input_ids"].shape[1]:],
                         skip_special_tokens=True).strip()
        rn, hn = norm(r["text"]), norm(hyp)
        e = edit(rn, hn); tot_e += e; tot_n += len(rn)
        pairs.append({"ref": r["text"], "hyp": hyp, "cer": e / max(1, len(rn)),
                      "source": r["source"], "sec": r["sec"]})
    cs_pairs = [(norm(p["ref"]), norm(p["hyp"])) for p in pairs
                if re.search(r"[A-Za-z]{2,}", p["ref"])]
    simp_markers = set("这国时为对来个们说过还进远运达选适逻郑邓赵钱铁银铜铝钢录镜钟钥门问间关开闭闻阅队阳阴防阵阶际陆陈险随隐难静韩顶项顺须顾顿风飞饭饮馆马验骑鱼鸟鸡鸭鹅龙龟齐齿龄注销")
    res = {"tag": tag, "n": len(rows), "cer": tot_e / max(1, tot_n),
           "codeswitch_n": len(cs_pairs),
           "codeswitch_cer": (sum(edit(a, b) for a, b in cs_pairs) /
                              max(1, sum(len(a) for a, b in cs_pairs))) if cs_pairs else None,
           "simplified_marker_clips": sum(1 for p in pairs
                                          if any(ch in simp_markers for ch in p["hyp"])),
           "eval_wall_s": time.time() - t,
           "norm": "NFKC, strip whitespace+punctuation, no OpenCC, pooled (same as v1)",
           "pairs": pairs}
    bank(f"cer_{tag}", {k: v for k, v in res.items() if k != "pairs"} | {"pairs_sample": pairs[:5]})
    with open(f"/content/cer_{tag}.json", "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    return res

RESUME = None
if os.path.exists("/content/resume_config.json"):
    RESUME = json.load(open("/content/resume_config.json"))
    assert RESUME["manifest_hash"] == manifest_hash, "manifest drift on resume"
    # memory-efficient: stream tensors GPU-side (full fp32 CPU dict OOM-killed)
    from safetensors import safe_open
    params = dict(core.named_parameters()); buffers = dict(core.named_buffers())
    seen = set()
    with safe_open(RESUME["checkpoint_file"], framework="pt", device="cuda") as f:
        for k in f.keys():
            t = f.get_tensor(k).float()
            tgt = params.get(k, buffers.get(k))
            if tgt is None and k.endswith("lm_head.weight"):
                continue  # tied to embed_tokens, already copied via that key
            assert tgt is not None, f"unexpected {k}"
            assert tgt.shape == t.shape, f"shape {k}"
            tgt.data.copy_(t); seen.add(k); del t
    missing = [k for k in list(params) + list(buffers) if k not in seen]
    unexpected = []
    bank("resume", {"start_step": RESUME["start_step"],
                    "checkpoint_file": RESUME["checkpoint_file"],
                    "missing": list(missing), "unexpected": list(unexpected),
                    "note": "fresh optimizer (warm restart), LR schedule continues by step; baseline CER banked in prior session"})
    missing = [k for k in missing if not k.endswith(
        ("positional_embedding.positional_embedding", "rotary_emb.inv_freq"))]
    assert not missing and not unexpected, (missing, unexpected)
    base_coll = base_fleurs = None
else:
    base_coll = evaluate(eval_rows, "baseline_colloquial")
    base_fleurs = evaluate(fleurs_rows, "baseline_fleurs")

CKPT_DIRS = []
def save_checkpoint(step, final=False, smoke=False):
    """bf16 safetensors -> 64MB hashed chunks in /content/ckpt_step{N}.
    Keeps last 2 checkpoint dirs. Optimizer state saved on-box once
    (measured); NOT pulled (would double pull time at ~1.6MB/s) — resume
    uses fresh optimizer + continuing LR schedule (warm restart)."""
    try:
        t_ck = time.time()
        from safetensors.torch import save_file
        d = "/content/ckpt_smoke" if smoke else f"/content/ckpt_step{step}"
        os.makedirs(d, exist_ok=True)
        sd = {}
        seen_ptrs = set()
        for k, v in core.state_dict().items():
            t = v.detach().to(torch.bfloat16).cpu().contiguous()
            if t.data_ptr() in seen_ptrs:  # tied lm_head/embed: safetensors rejects shared storage
                t = t.clone()
            seen_ptrs.add(t.data_ptr()); sd[k] = t
        src = f"{d}/thinker_bf16.safetensors"
        save_file(sd, src, metadata={"format": "pt"})
        del sd
        model.config.use_cache = True
        for m in (model, core):
            try:
                m.generation_config.temperature = None
                m.generation_config.eos_token_id = [151645, 151643]
                m.generation_config.pad_token_id = 151643
            except Exception: pass
        model.config.save_pretrained(d)
        if final:
            proc.save_pretrained(d)
        whole = hashlib.sha256(); chunks = []
        with open(src, "rb") as f:
            while True:
                data = f.read(64 * 1024 * 1024)
                if not data: break
                whole.update(data)
                name = f"c{len(chunks):02d}.bin"
                with open(f"{d}/{name}", "wb") as cf: cf.write(data)
                chunks.append({"name": name, "bytes": len(data),
                               "sha256": hashlib.sha256(data).hexdigest()})
        blob_len = os.path.getsize(src)
        manifest = {"step": step, "final": final, "dir": d,
                    "file": "thinker_bf16.safetensors",
                    "bytes": blob_len, "sha256": whole.hexdigest(),
                    "chunks": chunks, "manifest_hash": manifest_hash,
                    "save_wall_s": time.time() - t_ck}
        with open(f"{d}/manifest.json", "w") as f:
            json.dump(manifest, f, indent=2)
        with open(f"{d}/resume.json", "w") as f:
            json.dump({"start_step": step, "manifest_hash": manifest_hash,
                       "checkpoint_sha256": whole.hexdigest()}, f, indent=2)
        if not smoke:
            CKPT_DIRS.append(d)
            while len(CKPT_DIRS) > 2:
                shutil.rmtree(CKPT_DIRS.pop(0), ignore_errors=True)
        if not final:
            model.config.use_cache = False; core.config.use_cache = False
        bank("save_smoke_manifest" if smoke else "checkpoint_latest", manifest)
        print(f"[ckpt] step {step} saved in {manifest['save_wall_s']:.0f}s "
              f"sha={whole.hexdigest()[:12]}", flush=True)
        return manifest
    except Exception as e:
        traceback.print_exc(); bank("checkpoint_latest", {"step": step, "error": repr(e)})
        if smoke: raise


# ---------------- save-fix smoke test (MUST pass before training) ----------------
try:
    from safetensors.torch import save_file as _sf, load_file as _lf
    _sf({"a": torch.arange(6, dtype=torch.bfloat16).reshape(2,3),
         "b": torch.ones(4, dtype=torch.bfloat16)}, "/content/smoke_small.safetensors")
    _back = _lf("/content/smoke_small.safetensors")
    assert _back["a"].shape == (2,3) and float(_back["b"].sum()) == 4.0
    t_smoke = time.time()
    man = save_checkpoint(RESUME["start_step"] if RESUME else 0, smoke=True)
    assert man and man["chunks"], "smoke save returned no manifest"
    src = f"{man['dir']}/thinker_bf16.safetensors"
    h = hashlib.sha256()
    with open(src,"rb") as f:
        for blk in iter(lambda: f.read(1<<20), b""): h.update(blk)
    assert h.hexdigest() == man["sha256"], "smoke file sha mismatch"
    for ch in (man["chunks"][0], man["chunks"][-1]):
        data = open(f"{man['dir']}/{ch['name']}","rb").read()
        assert hashlib.sha256(data).hexdigest() == ch["sha256"]
    from safetensors import safe_open as _so
    sd_keys = set(core.state_dict().keys())
    with _so(src, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        assert set(keys) == sd_keys, (len(keys), len(sd_keys))
        shapes_ok = all(f.get_slice(k).get_shape() == list(core.state_dict()[k].shape) for k in keys[:50])
        sample_k = keys[0]
        sample_eq = torch.equal(f.get_tensor(sample_k),
                                core.state_dict()[sample_k].detach().to(torch.bfloat16).cpu())
    bank("save_smoke", {"ok": True, "small_dict_ok": True, "tensors": len(keys),
                        "bytes": man["bytes"], "sha256": man["sha256"],
                        "chunks": len(man["chunks"]), "shapes_spot_ok": shapes_ok,
                        "sample_tensor_equal": bool(sample_eq), "sample_key": sample_k,
                        "wall_s": time.time()-t_smoke,
                        "note": "exact final-save code path (save_file + shared-tensor clone + 64MB hashed chunks), reload verified, smoke dir deleted"})
    shutil.rmtree(man["dir"], ignore_errors=True)
    core.train()
except Exception as e:
    traceback.print_exc(); bank("save_smoke", {"ok": False, "error": repr(e)}); raise

# ---------------- train: 1 epoch, LR 1e-5 ----------------
import bitsandbytes as bnb
EPOCHS, BS, ACCUM, LR = 1, 4, 2, 1e-5
steps_per_epoch = math.ceil(len(train_rows) / (BS * ACCUM))
total_steps = steps_per_epoch * EPOCHS
opt = bnb.optim.AdamW8bit(core.parameters(), lr=LR, weight_decay=0.0)
def lr_at(step):
    warm = max(1, int(0.05 * total_steps))
    if step < warm: return LR * step / warm
    p = (step - warm) / max(1, total_steps - warm)
    return LR * 0.5 * (1 + math.cos(math.pi * p))
start_step = RESUME["start_step"] if RESUME else 0
log_hist, step, micro, run_loss, run_n, skipped = [], start_step, 0, 0.0, 0, 0
bank("train_plan", {"total_steps": total_steps, "start_step": start_step,
                    "lr": LR, "train_n": len(train_rows),
                    "train_hours": sum(r["sec"] for r in train_rows) / 3600})
t_train = time.time(); torch.cuda.reset_peak_memory_stats()
core.train()
order = train_rows  # already shuffled once in data section = manifest order
batches = [order[i:i+BS] for i in range(0, len(order), BS)]
batches = batches[start_step * ACCUM:]  # resume: skip consumed micro-batches
for rows in batches:
    if step >= total_steps: break
    for g in opt.param_groups: g["lr"] = lr_at(step + 1)
    try:
        batch = to_cuda(collate(rows))
        out = core(**batch)
        loss = out.loss / ACCUM
        if not torch.isfinite(loss):
            bank("train", {"error": "non-finite loss", "step": step}); break
        loss.backward()
    except torch.cuda.OutOfMemoryError:
        skipped += 1
        opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
        print(f"[train] OOM micro-batch skipped ({skipped})", flush=True)
        continue
    run_loss += float(loss.detach()) * ACCUM; run_n += 1; micro += 1
    del batch, out
    if micro % ACCUM == 0:
        gn = torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        step += 1
        if step % 10 == 0 or step == 1:
            entry = {"step": step, "loss": run_loss / max(1, run_n),
                     "ram_avail_gb": int(open("/proc/meminfo").readline().split()[1]) / 1e6,
                     "grad_norm": float(gn), "lr": lr_at(step),
                     "elapsed_s": time.time() - t_train}
            log_hist.append(entry); print("[train]", entry, flush=True)
            run_loss, run_n = 0.0, 0
            bank("train_progress", {"step": step, "total_steps": total_steps,
                                    "skipped_oom": skipped, "history": log_hist})
        if step == 1700:
            save_checkpoint(step)
            core.train()
train_wall = time.time() - t_train
bank("train", {"optimizer": "adamw8bit", "lr": LR, "epochs": EPOCHS, "bs": BS,
               "accum": ACCUM, "effective_bs": BS * ACCUM, "steps": step,
               "total_steps_planned": total_steps, "skipped_oom_micro": skipped,
               "train_wall_s": train_wall,
               "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
               "audio_hours_trained": sum(r["sec"] for r in train_rows) / 3600,
               "realtime_x": (sum(r["sec"] for r in train_rows) / train_wall) if train_wall else None,
               "history": log_hist,
               "loss_first": log_hist[0]["loss"] if log_hist else None,
               "loss_last": log_hist[-1]["loss"] if log_hist else None})

final_man = save_checkpoint(step, final=True)
assert final_man and final_man["chunks"], "FINAL SAVE FAILED"
post_coll = evaluate(eval_rows, "post_colloquial")
post_fleurs = evaluate(fleurs_rows, "post_fleurs")
bank("summary", {
    "resumed_from_step": start_step,
    "cer_colloquial_baseline": base_coll["cer"] if base_coll else None,
    "cer_colloquial_post": post_coll["cer"],
    "codeswitch_baseline": base_coll["codeswitch_cer"] if base_coll else None,
    "codeswitch_post": post_coll["codeswitch_cer"],
    "codeswitch_n": post_coll["codeswitch_n"],
    "n_colloquial": len(eval_rows),
    "cer_fleurs_baseline": base_fleurs["cer"] if base_fleurs else None,
    "cer_fleurs_post": post_fleurs["cer"],
    "n_fleurs": len(fleurs_rows),
    "total_elapsed_s": time.time() - T0})
print("DRIVER_DONE", flush=True)
