import base64, hashlib, io, json, os, shutil, subprocess, sys, time, urllib.request, zipfile
T0=time.time(); STATUS={"phases":{}}
def phase(name, **kw):
    STATUS["phases"][name]=dict(t=round(time.time()-T0), **kw)
    json.dump(STATUS, open("/content/gguf_status.json","w"), ensure_ascii=False, indent=1)
    print("PHASE", name, kw, flush=True)
def run(cmd, cwd=None, timeout=3600):
    print("+", " ".join(cmd), flush=True)
    r=subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    print(r.stdout[-3000:]); print(r.stderr[-3000:], flush=True)
    if r.returncode!=0: raise RuntimeError(f"cmd failed {r.returncode}: {cmd[0]}")
    return r
print(subprocess.run(["nvidia-smi","-L"],capture_output=True,text=True).stdout, flush=True)
print("cpus", os.cpu_count(), flush=True)
# reassemble package
os.makedirs("/content/pkg", exist_ok=True)
man=json.load(open("/content/chunks/manifest.json")); h=hashlib.sha256()
with open("/content/pkg/model.safetensors","wb") as o:
    for ch in man["chunks"]:
        b=open("/content/chunks/"+ch["name"],"rb").read()
        assert hashlib.sha256(b).hexdigest()==ch["sha256"], ch["name"]
        h.update(b); o.write(b)
assert h.hexdigest()==man["sha256"]
for f in os.listdir("/content/pkgfiles"): shutil.copy("/content/pkgfiles/"+f, "/content/pkg/"+f)
phase("reassemble", sha256=h.hexdigest())
# clone llama.cpp pinned main commit proven to contain Qwen3ASR conversion
COMMIT="336d4593b161582f2783fda26c5c381f1ec10533"
if not os.path.exists("/content/llama.cpp/convert_hf_to_gguf.py"):
    run(["git","init","-q","/content/llama.cpp"])
    run(["git","-C","/content/llama.cpp","remote","add","origin","https://github.com/ggml-org/llama.cpp"], timeout=120)
    run(["git","-C","/content/llama.cpp","fetch","-q","--depth","1","origin",COMMIT], timeout=900)
    run(["git","-C","/content/llama.cpp","checkout","-q","FETCH_HEAD"], timeout=300)
head=subprocess.run(["git","-C","/content/llama.cpp","rev-parse","HEAD"],capture_output=True,text=True).stdout.strip()
phase("clone", commit=head)
run([sys.executable,"-m","pip","install","-q","-r","requirements/requirements-convert_hf_to_gguf.txt","soundfile"], cwd="/content/llama.cpp", timeout=1200)
phase("pip")
os.makedirs("/content/gguf", exist_ok=True)
base="Qwen3-ASR-0.6B-Cantonese-HK-pilot"
# convert f16 main + q8 mmproj
run([sys.executable,"convert_hf_to_gguf.py","/content/pkg","--outfile","/content/gguf/model-f16.gguf","--outtype","f16","--model-name",base], cwd="/content/llama.cpp", timeout=1800)
phase("convert_f16", size=os.path.getsize("/content/gguf/model-f16.gguf"))
run([sys.executable,"convert_hf_to_gguf.py","/content/pkg","--mmproj","--outfile",f"/content/gguf/{base}.mmproj-Q8_0.gguf","--outtype","q8_0"], cwd="/content/llama.cpp", timeout=1800)
# mmproj converter may prefix mmproj- ; normalize
for f in os.listdir("/content/gguf"):
    if f.startswith("mmproj-") and f.endswith(".gguf"):
        os.rename("/content/gguf/"+f, f"/content/gguf/{base}.mmproj-Q8_0.gguf")
phase("convert_mmproj", files=sorted(os.listdir("/content/gguf")))
# build quantize + server CPU
run(["cmake","-B","build","-DGGML_CUDA=OFF","-DLLAMA_CURL=OFF","-DCMAKE_BUILD_TYPE=Release"], cwd="/content/llama.cpp", timeout=900)
run(["cmake","--build","build","-j",str(os.cpu_count() or 2),"--target","llama-quantize","llama-server"], cwd="/content/llama.cpp", timeout=3600)
phase("build")
for q in ["Q8_0","Q6_K","Q4_K_M"]:
    run(["./build/bin/llama-quantize","/content/gguf/model-f16.gguf",f"/content/gguf/{base}.{q}.gguf",q], cwd="/content/llama.cpp", timeout=1800)
    phase("quant_"+q, size=os.path.getsize(f"/content/gguf/{base}.{q}.gguf"))
os.remove("/content/gguf/model-f16.gguf")
# eval clips: same 5 CV held-out as BF16 verification
from huggingface_hub import hf_hub_download
import soundfile as sf
repo="hon9kon9ize/commonvoice_16_1_bert_vits2"
cc={}
for line in open(hf_hub_download(repo,"cc.list",repo_type="dataset"),encoding="utf-8",errors="ignore"):
    p=line.strip().split("|")
    if len(p)>=4: cc[p[0]]=p[-1]
zf=zipfile.ZipFile(hf_hub_download(repo,"raw.zip",repo_type="dataset"))
eval_ids=json.load(open("/content/eval_ids.json"))[:5]
os.makedirs("/content/clips",exist_ok=True); clips=[]
for path in eval_ids:
    arr,sr=sf.read(io.BytesIO(zf.read(path)),dtype="float32")
    if arr.ndim>1: arr=arr.mean(axis=1)
    fn="/content/clips/"+os.path.basename(path); sf.write(fn,arr,sr)
    clips.append({"id":path,"ref":cc.get(path,""),"file":fn})
phase("clips", n=len(clips))
def transcribe_all(model_file):
    srv=subprocess.Popen(["/content/llama.cpp/build/bin/llama-server","-m",model_file,
        "--mmproj",f"/content/gguf/{base}.mmproj-Q8_0.gguf","--host","127.0.0.1","--port","8180","-c","4096","-np","1"],
        stdout=open("/content/server.log","w"), stderr=subprocess.STDOUT)
    try:
        for _ in range(120):
            time.sleep(2)
            try:
                urllib.request.urlopen("http://127.0.0.1:8180/health",timeout=3); break
            except Exception: pass
        else: raise RuntimeError("server not healthy: "+open("/content/server.log").read()[-2000:])
        out=[]
        for c in clips:
            data=base64.b64encode(open(c["file"],"rb").read()).decode()
            body=json.dumps({"messages":[{"role":"user","content":[{"type":"input_audio",
                "input_audio":{"data":data,"format":"wav"}}]}],"temperature":0}).encode()
            req=urllib.request.Request("http://127.0.0.1:8180/v1/chat/completions",data=body,
                headers={"Content-Type":"application/json"})
            resp=json.load(urllib.request.urlopen(req,timeout=300))
            text=resp["choices"][0]["message"]["content"]
            hyp=text.split("<asr_text>")[-1].strip()
            out.append({"id":c["id"],"ref":c["ref"],"raw":text,"hyp":hyp})
            print("GGUF",os.path.basename(model_file),c["id"],c["ref"],"||",hyp,flush=True)
        return out
    finally:
        srv.terminate()
        try: srv.wait(timeout=30)
        except Exception: srv.kill()
results={"commit":head,"files":{},"verify":{}}
for q in ["Q6_K","Q8_0"]:
    results["verify"][q]=transcribe_all(f"/content/gguf/{base}.{q}.gguf")
    phase("verify_"+q)
# chunk outputs for pull
os.makedirs("/content/out_chunks",exist_ok=True)
manifest={"files":{}}
for f in sorted(os.listdir("/content/gguf")):
    p="/content/gguf/"+f; h=hashlib.sha256(); chunks=[]; i=0
    with open(p,"rb") as fh:
        while True:
            b=fh.read(64*1024*1024)
            if not b: break
            name=f"{f}.part{i:02d}"; open("/content/out_chunks/"+name,"wb").write(b)
            chunks.append({"name":name,"sha256":hashlib.sha256(b).hexdigest(),"size":len(b)}); h.update(b); i+=1
    manifest["files"][f]={"size":os.path.getsize(p),"sha256":h.hexdigest(),"chunks":chunks}
    results["files"][f]=manifest["files"][f]
json.dump(manifest,open("/content/out_chunks/manifest.json","w"),indent=1)
json.dump(results,open("/content/gguf_result.json","w"),ensure_ascii=False,indent=1)
phase("done", files=list(manifest["files"]))
print("GGUF_DONE",flush=True)
