"""Where one compiled decode step of SmolLM2-135M spends its time (issue #536).

    FMT=q4_0 CANDLE_NUM_THREADS=1 RAYON_NUM_THREADS=1 python tests/bench/decode_step_split.py

Five parts: the products, every other operator, the replay loop around the
operators, the guard check, and the Python left over. Each is the 10th
percentile over 400 steps, so preempted steps do not count, and the parts need
not add up to the step. A share is meaningful on a busy machine at one thread;
at more threads run it alone.
"""
import os, time, torch, torchnative.compile as C, torchnative._dynamo_guards as G
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache
from torchnative.quant import quantize_
fmt=os.environ.get("FMT", "q4_0"); pc=time.perf_counter
name="HuggingFaceTB/SmolLM2-135M"; tok=AutoTokenizer.from_pretrained(name)
m=AutoModelForCausalLM.from_pretrained(name,dtype=torch.float32,attn_implementation="sdpa").eval()
if fmt!="fp32": quantize_(m,fmt)
end=torch._C._capture_end; cur=[0.,0.]
class T:
    def __init__(s,t): s.t=t
    def __getattr__(s,n): return getattr(s.t,n)
    def replay(s,x):
        a=pc(); r=s.t.replay(x); cur[0]+=pc()-a; return r
torch._C._capture_end=lambda *a,**k:T(end(*a,**k))
e0=G.RootGuardManager._eval
def ev(s,v,b):
    a=pc(); r=e0(s,v,b); cur[1]+=pc()-a; return r
G.RootGuardManager._eval=ev
C.attach_to_module(m,backend="replay"); prof=torch._C._capture_replay_profile
ids=tok("The capital of France is",return_tensors="pt")["input_ids"]; rows={False:[],True:[]}
def gen(on,n=100):
    p=m(ids,use_cache=True,past_key_values=StaticCache(config=m.config,max_cache_len=144)).past_key_values; x=torch.tensor([[5]]); prof(on)
    for _ in range(n):
        cur[:]=[0.,0.]; a=pc(); m(x,past_key_values=p,use_cache=True); w=pc()-a
        ops=0; prod=0
        if on:
            r=prof(True); ops=sum(v[1] for v in r.values())/1e9; prod=sum(v[1] for k,v in r.items() if "linear" in k or "matmul" in k or k=="aten.mm.default")/1e9
        rows[on].append((w,cur[0],cur[1],ops,prod))
with torch.no_grad():
    gen(False,20); rows[False].clear()
    for _ in range(4): gen(True); gen(False)
q=lambda on,f:sorted(map(f,rows[on]))[len(rows[on])//10]*1e3
print(f"{fmt} T={os.environ.get('CANDLE_NUM_THREADS', 'default')}: step {q(False,lambda r:r[0]):.2f} ms | products {q(True,lambda r:r[4]):.2f} | other operators {q(True,lambda r:r[3]-r[4]):.2f} | replay loop {q(True,lambda r:r[1]-r[3]):.2f} | guards {q(False,lambda r:r[2]):.2f} | other Python {q(False,lambda r:r[0]-r[1]-r[2]):.2f}")
