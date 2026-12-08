import sys, types, json, os, time
m=types.ModuleType('datasets'); m.load_dataset=None; sys.modules['datasets']=m
from bigcodebench.sanitize import sanitize
from bigcodebench.eval import untrusted_check
from concurrent.futures import ProcessPoolExecutor, as_completed
CODE=json.load(open('bcb_codecol.json'))
P=json.load(open('bcb_v014.json'))
stem={'DeepSeek':'DeepSeek-R1-Distill','Llama':'Llama-3-8B','Qwen':'Qwen2.5-Coder-7B'}
OUT=sys.argv[1]; MODE=sys.argv[2]
only=None
if len(sys.argv)>3: only=set(tuple(x) for x in json.load(open(sys.argv[3])))
def fix_body(body):
    return '\n'.join(('    '+l if (l.strip() and not l.startswith((' ','\t'))) else l) for l in body.split('\n'))
def job(g,tid,code):
    p=P[tid]
    t0=time.time()
    st,det=untrusted_check(code,p['test'],p['entry_point'],30*1024,30*1024,10,1,20)
    return dict(g=g,task_id=tid,mode=MODE,stat=st,details={k:str(v)[-600:] for k,v in det.items()},secs=time.time()-t0)
done=set()
if os.path.exists(OUT):
    for l in open(OUT): d=json.loads(l); done.add((d['g'],d['task_id']))
jobs=[]
for g,s in stem.items():
    raw=json.load(open(os.environ.get('ICTEVAL_ROOT', os.path.expanduser('~/ICTEVAL'))+f'/BigCodeBench_{s}_v3fresh.json'))
    for tid in CODE[g]:
        if (g,tid) in done or (only is not None and (g,tid) not in only): continue
        if MODE=='official':
            code=P[tid]['code_prompt']+"\n    pass\n"+sanitize(raw[tid][0],'task_func')
        elif MODE=='official_nocal':
            code=sanitize(raw[tid][0],'task_func')
        else:
            body=CODE[g][tid]
            code=body if 'def task_func' in body else P[tid]['code_prompt'].rstrip()+'\n'+fix_body(body)
        jobs.append((g,tid,code))
import random; random.Random(0).shuffle(jobs)
print(len(jobs),'jobs',flush=True)
with ProcessPoolExecutor(int(os.environ.get('W','5'))) as ex, open(OUT,'a') as f:
    futs=[ex.submit(job,*j) for j in jobs]
    for i,fu in enumerate(as_completed(futs)):
        try: r=fu.result()
        except Exception as e: r=dict(error=repr(e))
        f.write(json.dumps(r)+'\n'); f.flush()
        if i%100==0: print(i,time.strftime('%H:%M:%S'),flush=True)
