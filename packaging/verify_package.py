import hashlib, io, json, os, subprocess, sys, zipfile
print(subprocess.run(["nvidia-smi","-L"],capture_output=True,text=True).stdout, flush=True)
subprocess.check_call([sys.executable,"-m","pip","install","-q","qwen-asr==0.0.6","datasets","soundfile","scipy"])
os.makedirs("/content/pkg",exist_ok=True)
man=json.load(open("/content/chunks/manifest.json"))
h=hashlib.sha256()
with open("/content/pkg/model.safetensors","wb") as o:
    for ch in man["chunks"]:
        b=open("/content/chunks/"+ch["name"],"rb").read()
        assert hashlib.sha256(b).hexdigest()==ch["sha256"], ch["name"]
        h.update(b); o.write(b)
assert h.hexdigest()==man["sha256"], h.hexdigest()
print("reassembled sha ok", h.hexdigest(), flush=True)
for f in os.listdir("/content/pkgfiles"):
    import shutil; shutil.copy("/content/pkgfiles/"+f,"/content/pkg/"+f)
print("pkg files", sorted(os.listdir("/content/pkg")), flush=True)

import numpy as np, soundfile as sf, torch
from qwen_asr import Qwen3ASRModel
asr=Qwen3ASRModel.from_pretrained("/content/pkg",dtype=torch.bfloat16,device_map="cuda:0",max_new_tokens=256)
print("loaded ok", flush=True)
def transcribe(arr,sr):
    buf=io.BytesIO(); sf.write(buf,arr,sr,format="WAV")
    open("/tmp/clip.wav","wb").write(buf.getvalue())
    return asr.transcribe(audio="/tmp/clip.wav",language="Cantonese")[0].text

results={"sha256":h.hexdigest(),"fleurs":[],"cv":[]}
from datasets import load_dataset, Audio
ds=load_dataset("google/fleurs","yue_hant_hk",split="validation",streaming=True).cast_column("audio",Audio(decode=False))
for r in ds:
    text=(r.get("transcription") or "").strip()
    if not text or any(c.isdigit() for c in text): continue
    arr,sr=sf.read(io.BytesIO(r["audio"]["bytes"]),dtype="float32")
    if arr.ndim>1: arr=arr.mean(axis=1)
    if len(arr)/sr>30 or len(arr)/sr<0.5: continue
    hyp=transcribe(arr,sr); results["fleurs"].append({"ref":text,"hyp":hyp})
    print("FLEURS",text,"||",hyp,flush=True)
    if len(results["fleurs"])>=5: break

from huggingface_hub import hf_hub_download
repo="hon9kon9ize/commonvoice_16_1_bert_vits2"
cc={}
for line in open(hf_hub_download(repo,"cc.list",repo_type="dataset"),encoding="utf-8",errors="ignore"):
    p=line.strip().split("|")
    if len(p)>=4: cc[p[0]]=p[-1]
zf=zipfile.ZipFile(hf_hub_download(repo,"raw.zip",repo_type="dataset"))
eval_ids=json.load(open("/content/eval_ids.json"))[:5]
for path in eval_ids:
    arr,sr=sf.read(io.BytesIO(zf.read(path)),dtype="float32")
    if arr.ndim>1: arr=arr.mean(axis=1)
    hyp=transcribe(arr,sr); results["cv"].append({"id":path,"ref":cc.get(path,""),"hyp":hyp})
    print("CV",path,cc.get(path,""),"||",hyp,flush=True)
json.dump(results,open("/content/verify_result.json","w"),ensure_ascii=False,indent=1)
print("VERIFY_DONE",flush=True)
