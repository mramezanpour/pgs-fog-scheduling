"""Run the simulation and evaluation pipeline."""
MODE = 'full'  # full, verify, or audit
WORKERS = 5
from pathlib import Path
import sys, subprocess, os, hashlib, shutil, time
ROOT=Path(__file__).resolve().parent
V='estimator_validation'
C='marginal_cost'
R='robustness'
plan=[
 ('baselines','checks compare own'),
 ('dyn','probe stress run'),
 ('abl','Run_Ablation'),
 (V,'instrument run stress stats closed'),
 (C,'replay metrics checks'),
 (R,'study summary'),
 ('hw','run short proxy report'),
 ('measured','sensitivity results'),
 ('baselines','sequential completion summarize prior_check'),
 ('trace','run_trace'),
 ('dispatch','run_ae run_dispatch summarize'),
 ('qos','Run_QoS'),
 ('.','verify')]
def main():
    import importlib.util
    missing=[n for n in ('numpy','scipy','pandas') if importlib.util.find_spec(n) is None]
    if missing:raise RuntimeError('Missing Python packages: '+', '.join(missing))
    if MODE not in ('full','audit','verify'):raise ValueError(MODE)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONUTF8='1',PGS_WORKERS=str(max(1,WORKERS)))
    env.pop('PYTHONOPTIMIZE',None)
    def call(d,n,log=None):
        cmd=[sys.executable,'-u',n+'.py']
        with subprocess.Popen(cmd,cwd=d,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace') as child:
            for line in child.stdout:
                print(line.rstrip(),flush=True)
                if log:log.write(line);log.flush()
            if child.wait():raise RuntimeError('Failed in '+str(d/n))
    if MODE!='full':
        call(ROOT/'baselines','checks')
        if MODE=='verify':call(ROOT,'verify')
        return
    # Separate new runs from the archived experiment data.
    src=[ROOT/'run_experiments.py',ROOT/'verify.py']+sorted(ROOT.glob('*/*.py'))
    src=[p for p in src if not p.parent.name.startswith('rerun_')]
    key=hashlib.sha256(b''.join(p.read_bytes() for p in src)).hexdigest()[:12]
    base=ROOT/('rerun_'+key)
    base.mkdir(exist_ok=True)
    print('Results:',base,flush=True)
    for p in src+[ROOT/'hw/calibration/decode_speed_qwen2.5-3b.csv']:
        q=base/p.relative_to(ROOT)
        q.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,q)
    for folder in ['weights','completion_weights']:(base/'baselines'/folder).mkdir(exist_ok=True)
    import urllib.request
    checksum='2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8'
    target=base/'trace/azure.csv'
    for path in [target,ROOT/'azure.csv',ROOT/'trace/azure.csv']:
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==checksum:
            if path!=target:shutil.copyfile(path,target)
            break
    else:
        print('Downloading the Microsoft Azure conversation trace',flush=True)
        with urllib.request.urlopen('https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_conv.csv',timeout=60) as response:
            data=response.read()
        if hashlib.sha256(data).hexdigest()!=checksum:raise ValueError('Different Azure trace. Supply the original azure.csv beside run_experiments.py.')
        target.write_bytes(data)
    jobs=[(d,n) for d,names in plan for n in names.split()]
    start=time.monotonic()
    for i,(d,n) in enumerate(jobs,1):
        here=base/d
        ok=here/(n+'.done')
        if ok.exists():
            print('Already finished',d,n);continue
        print('[%d/%d] %s/%s, %.1f min'%(i,len(jobs),d,n,(time.monotonic()-start)/60),flush=True)
        if d in ('abl','dispatch','qos'):shutil.copyfile(base/'baselines/greedy.csv',here/'greedy.csv')
        if d==V:shutil.copyfile(base/'dyn/final.csv',here/'reference.csv')
        if d=='qos':shutil.copyfile(base/'trace/results.csv',here/'reference.csv')
        if d in ('qos','dispatch'):shutil.copyfile(target,here/'azure.csv')
        with (here/(n+'.log')).open('w',encoding='utf8') as f:call(here,n,f)
        ok.write_text('ok')
    print('COMPLETE',base)
if __name__=='__main__':main()
