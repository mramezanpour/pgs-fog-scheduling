# -*- coding: utf-8 -*-
"""Collect Ollama inference timings and NVIDIA GPU telemetry.

Requires Ollama and NVIDIA drivers. May download missing Llama weights.
No clock or power changes.
"""
import csv, datetime, json, os, platform, random, shutil, socket
import statistics, subprocess, time, urllib.request, urllib.error, zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

LLAMA = "llama3.2:1b-instruct-fp16"
QWEN = "qwen2.5:3b"
URL = "http://127.0.0.1:11434/api/"
PULL_IF_MISSING = True
CTX = 4096
REPEATS = 5
OLD = ("Write a long, detailed story about a lighthouse keeper who discovers an old map. "
       "Describe the places, the people and the journey in many paragraphs.")
CLOCK = time.perf_counter
FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
FIELDS = "index,name,driver_version,memory.total,memory.used,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu"
BASE = Path.home() / "PGS_Results"
def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def connect(endpoint, data=None, timeout=300):
    req = urllib.request.Request(URL+endpoint, data=None if data is None else json.dumps(data).encode(),
                                 headers={"Content-Type":"application/json"})
    try:
        return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=timeout)
    except urllib.error.HTTPError as err:
        raise RuntimeError(endpoint+" HTTP "+str(err.code)+" "+err.read(500).decode(errors="replace")) from None
def api(endpoint, data=None, timeout=300):
    with connect(endpoint,data,timeout) as r:
        j=json.load(r)
    if j.get("error"): raise RuntimeError(str(j["error"]))
    return j
def find(name):
    exe=shutil.which(name)
    if exe or os.name!="nt": return exe
    for path in [Path(os.getenv("LOCALAPPDATA",""))/"Programs"/"Ollama",
                 Path(os.getenv("ProgramFiles",""))/"NVIDIA Corporation"/"NVSMI",
                 Path(os.getenv("SystemRoot","C:/Windows"))/"System32"]:
        f=path/(name+".exe")
        if f.is_file():return str(f)
def start():
    try:return api("version",timeout=4)["version"]
    except (OSError,TimeoutError):
        exe=find("ollama")
        if not exe:raise RuntimeError("Open or install Ollama (https://ollama.com/download), then press F5 again.")
        subprocess.Popen([exe,"serve"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=FLAGS)
        for _ in range(30):
            time.sleep(1)
            try:return api("version",timeout=2)["version"]
            except OSError:pass
        raise RuntimeError("Open Ollama manually and retry F5.")
def devices():
    exe=find("nvidia-smi")
    if not exe:raise RuntimeError("nvidia-smi missing. Check the NVIDIA driver.")
    for fields in [FIELDS,"index,name,driver_version,memory.total,memory.used"]:
        r=subprocess.run([exe,"--query-gpu="+fields,"--format=csv,noheader,nounits"],
                         capture_output=True,text=True,timeout=20,creationflags=FLAGS)
        if r.returncode==0:
            return [dict(zip(fields.split(","),row)) for row in csv.reader(r.stdout.splitlines(),skipinitialspace=True) if row]
    raise RuntimeError("nvidia-smi failed. Check the NVIDIA driver.")
def lookup(tag,endpoint="tags"):
    return next((x for x in api(endpoint)["models"] if tag in [x.get("name"),x.get("model")]),None)
def pull():
    print("Downloading Llama FP16 via Ollama (~2.5 GB). ",flush=True)
    last=""
    with connect("pull",{"model":LLAMA,"stream":True},timeout=900) as r:
        for line in r:
            if not line.strip():continue
            x=json.loads(line)
            if x.get("error"):raise RuntimeError(x["error"])
            msg=x.get("status","")
            if x.get("total"):msg+=" "+str(5*int(20*x.get("completed",0)/x["total"]))+"%"
            if msg!=last:print(msg,flush=True);last=msg
    if not lookup(LLAMA):raise RuntimeError("Model download incomplete. Retry F5.")
def append(path,row):
    first=not path.exists()
    with path.open("a",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(row))
        if first:w.writeheader()
        w.writerow(row)
def save(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf-8")
def pack(folder):
    target=folder.parent/(folder.name+".zip")
    tmp=folder.parent/(folder.name+".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for f in folder.iterdir():
            if f.is_file() and f.suffix in (".csv",".json"):z.write(f,f.name)
    os.replace(tmp,target)
    return target
def generate(tag,prompt,limit,gate=None):
    payload={"model":tag,"prompt":prompt,"stream":True,"keep_alive":"10m",
             "options":{"temperature":0,"seed":1,"num_ctx":CTX,"num_predict":limit}}
    if gate:gate.wait(timeout=30)
    t=CLOCK();first=None;end=None
    with connect("generate",payload,timeout=600) as reply:
        for line in reply:
            if not line.strip():continue
            j=json.loads(line)
            if j.get("error"):raise RuntimeError(j["error"])
            if j.get("response") and first is None:first=CLOCK()
            if j.get("done"):end=CLOCK();break
    if end is None:raise RuntimeError("Incomplete generation stream.")
    n=j.get("eval_count",0);p=j.get("prompt_eval_count",0)
    dec=j.get("eval_duration",0)/1e9;pre=j.get("prompt_eval_duration",0)/1e9
    if n<1 or dec<=0:raise RuntimeError("No decode timing returned. Check Ollama version.")
    return dict(input_tokens=p,output_tokens=n,reason=j.get("done_reason",""),prefill_s=pre,
                decode_s=dec,prefill_tok_s=p/pre if pre and p else "",decode_tok_s=n/dec,
                ms_per_decode_token=1000*dec/n,first_text_ms=1000*(first-t) if first else "",
                client_total_s=end-t,load_ms=j.get("load_duration",0)/1e6,
                server_total_ms=j.get("total_duration",0)/1e6,start=t,stop=end)
def prompt(rep,words,idx,group):
    rng=random.Random(1000000*rep+group*100+idx)
    prefix="Trial "+str(rng.randrange(10000000,99999999))+". Background:"
    body=" ".join(rng.choices("red blue green water light air stone road bird tree".split(),k=words))
    return prefix+" "+body+"\nIgnore the background list. "+OLD
def summarize(folder):
    raw=folder/"requests.csv"
    if not raw.exists():return
    groups={}
    with raw.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            k=(r["model"],r["phase"],r["words"],r["limit"],r["clients"],r["placement"])
            groups.setdefault(k,[]).append(r)
    with (folder/"summary.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        metrics=["input_tokens","output_tokens","decode_tok_s","ms_per_decode_token","prefill_tok_s","first_text_ms","client_total_s"]
        w.writerow(["model","phase","words","limit","clients","placement","requests","short_outputs"]+["median_"+x for x in metrics])
        for k,rows in groups.items():
            vals=[[float(r[x]) for r in rows if r[x]!=""] for x in metrics]
            w.writerow(list(k)+[len(rows),sum(int(r["output_tokens"])<int(r["limit"]) for r in rows)]+[statistics.median(v) if v else "" for v in vals])
def benchmark(folder,meta,tag,device):
    info=lookup(tag)
    if not info:raise RuntimeError("Missing "+tag)
    details=info.get("details",{})
    quant=details.get("quantization_level","unknown")
    if tag==LLAMA and quant.upper() not in ("F16","FP16"):
        raise RuntimeError("Expected F16, detected "+quant+". Check the Ollama tag.")
    meta["models"][tag]=dict(quantization=quant,parameters=details.get("parameter_size"),digest=info.get("digest"),size=info.get("size"))
    print("\nModel",tag,quant,"- warming up",flush=True)
    for k in (0,1):generate(tag,prompt(0,128,k,0),32)
    stages=[(0,"legacy_prompt",0,256,1)]
    stages += [(i+1,"single",words,limit,1) for i,(words,limit) in enumerate(( (w,l) for w in (32,400,1400,2400) for l in (64,256) ))]
    stages += [(9,"concurrent",400,128,2),(10,"concurrent",400,128,4)]
    begin=CLOCK();done=0;total=REPEATS*len(stages)
    for rep in range(1,REPEATS+1):
        random.Random(301+rep).shuffle(stages)
        for g,phase,words,limit,clients in stages:
            before=devices()[device]
            texts=[OLD if phase=="legacy_prompt" else prompt(rep,words,i,g) for i in range(clients)]
            stamp=now();gate=Barrier(clients)
            with ThreadPoolExecutor(max_workers=clients) as pool:
                jobs=[pool.submit(generate,tag,s,limit,gate) for s in texts]
                rows=[job.result() for job in jobs]
            after=devices()[device]
            status=lookup(tag,"ps") or {}
            vram=status.get("size_vram",0) or 0;size=status.get("size",0) or 0
            where=("unknown" if not size else "CPU" if not vram else "GPU" if vram>=size else "mixed")
            common=dict(model=tag,phase=phase,words=words,limit=limit,clients=clients,rep=rep,utc=stamp,
                        placement=where,model_loaded_bytes=size,model_vram_bytes=vram,ctx_loaded=status.get("context_length",""))
            span=max(r["stop"] for r in rows)-min(r["start"] for r in rows)
            for i,r in enumerate(rows):
                r.pop("start");r.pop("stop")
                append(folder/"requests.csv",dict(**common,client=i+1,**r))
            append(folder/"groups.csv",dict(**common,wall_s=span,aggregate_tok_s=sum(r["output_tokens"] for r in rows)/span,
                   before_json=json.dumps(before),after_json=json.dumps(after)))
            done+=1;meta["completed_groups"]+=1
            eta=(CLOCK()-begin)/done*(total-done)
            print(f"{tag} {done}/{total}  {phase}  clients={clients}  {where}  ETA this model {eta/60:.1f} min",flush=True)
            if done%5==0:
                save(folder/"run.json",meta);summarize(folder);pack(folder)
            if where=="CPU":raise RuntimeError("Ollama reports CPU-only execution. Close GPU-heavy apps, restart Ollama and retry.")
            time.sleep(.25)
def main():
    lock=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
    try:lock.bind(("127.0.0.1",49376));lock.listen(1)
    except OSError:
        lock.close();print("Another run may be active. Use one console only.");return
    folder=BASE/datetime.datetime.now().strftime("PGS_3060_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True,exist_ok=False)
    print("Output:",folder,flush=True)
    meta=dict(protocol="PGS3060-v1",started=now(),os=platform.system(),python=platform.python_version(),
              models={},context=CTX,repeats=REPEATS,completed_groups=0,status="partial",errors=[])
    try:
        gpu=devices();meta["gpu"]=gpu
        ids=[i for i,r in enumerate(gpu) if "3060" in r["name"]]
        if len(ids)!=1 or len(gpu)!=1:raise RuntimeError("Expected a single NVIDIA RTX 3060. Check run.json for detected GPUs.")
        print(gpu[ids[0]]["name"])
        meta["ollama"]=start()
        print("Ollama",meta["ollama"])
        for tag in (LLAMA,QWEN):
            try:
                if not lookup(tag):
                    if tag==QWEN:
                        meta["qwen_skipped"]="not installed";print("Qwen absent. Skipping optional comparison.");continue
                    if not PULL_IF_MISSING:raise RuntimeError("Llama not installed.")
                    pull()
                benchmark(folder,meta,tag,ids[0])
            except Exception as err:
                message=tag+" "+str(err)[:600];meta["errors"].append(message);print("WARNING",message)
            finally:
                try:
                    if tag in meta["models"]:api("generate",{"model":tag,"keep_alive":0,"stream":False},timeout=30)
                except Exception:pass
        if not meta["errors"]:meta["status"]="complete"
    except KeyboardInterrupt:meta["errors"].append("Interrupted by user.")
    except Exception as err:meta["errors"].append(str(err)[:600]);print("ERROR",err)
    finally:
        lock.close();meta["finished"]=now();save(folder/"run.json",meta);summarize(folder)
        print("\nSTATUS:",meta["status"],"\nSEND THIS ZIP:",pack(folder),flush=True)
if __name__=="__main__":
    main()
