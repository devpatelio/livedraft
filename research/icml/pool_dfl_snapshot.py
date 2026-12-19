"""DFlash drafter (z-lab Qwen3-8B-DFlash-b16): packed training + greedy acceptance, matching vLLM: a block is [known token, mask*k] at positions s..s+k, attends to target features at positions < s plus its own block (both directions)."""
import os,collections,json,glob,math,random,time,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from safetensors import safe_open
from safetensors.torch import load_file
from tg import W
torch.backends.cuda.enable_cudnn_sdp(False); pool=ThreadPoolExecutor(8)
HUB="/mnt/work/dev_patel/lora_research/hf/hub/"; CK=glob.glob(HUB+"models--z-lab--Qwen3-8B-DFlash-b16/snapshots/*/")[0]; BASE=glob.glob(HUB+"models--Qwen--Qwen3-8B/snapshots/*/")[0]
H,NH,NKV,D,I,NL,MASK=4096,32,8,128,12288,5,151669
NT,EKEY,UKEY,ESCALE,SOFTCAP=5,"model.embed_tokens.weight","lm_head.weight",1.0,0.   # other targets (Gemma) reset these before DF.make()
META={}; MM={}
def load(n):
    if n not in META: META[n]=json.load(open(W+f"feats5/{n}.json")); MM[n]=np.memmap(W+f"feats5/{n}.bin",dtype=np.uint16,mode="r",shape=(META[n]["ntok"],NT*H))
    return META[n]
def cpu_seq(x):
    n,part,j=x; s=load(n)[part][j]; return torch.tensor(s["ids"]),torch.from_numpy(np.array(MM[n][s["off"]:s["off"]+s["L"]]).view(np.int16)),s["P"]
def fetch(b): return list(pool.map(cpu_seq,b))
class RMS(nn.Module):
    def __init__(s,d): super().__init__(); s.weight=nn.Parameter(torch.ones(d))
    def forward(s,x): f=x.float(); return (f*torch.rsqrt(f.pow(2).mean(-1,keepdim=True)+1e-6)*s.weight.float()).to(x.dtype)
class Att(nn.Module):
    def __init__(s):
        super().__init__(); L=lambda a,b: nn.Linear(a,b,bias=False); s.q_proj,s.k_proj,s.v_proj,s.o_proj=L(H,NH*D),L(H,NKV*D),L(H,NKV*D),L(NH*D,H); s.q_norm,s.k_norm=RMS(D),RMS(D)
class MLP(nn.Module):
    def __init__(s): super().__init__(); L=lambda a,b: nn.Linear(a,b,bias=False); s.gate_proj,s.up_proj,s.down_proj=L(H,I),L(H,I),L(I,H)
    def forward(s,x): return s.down_proj(F.silu(s.gate_proj(x))*s.up_proj(x))
class Layer(nn.Module):
    def __init__(s): super().__init__(); s.self_attn,s.mlp,s.input_layernorm,s.post_attention_layernorm=Att(),MLP(),RMS(H),RMS(H)
class DF(nn.Module):
    def __init__(s): super().__init__(); s.layers=nn.ModuleList([Layer() for _ in range(NL)]); s.norm,s.hidden_norm=RMS(H),RMS(H); s.fc=nn.Linear(NT*H,H,bias=False)
    @classmethod
    def make(cls,dtype=torch.float32):
        with torch.device("meta"): m=cls()
        m.to_empty(device="cpu"); m.load_state_dict(load_file(CK+"model.safetensors"),strict=True); m=m.to("cuda",dtype); ix=json.load(open(BASE+"model.safetensors.index.json"))["weight_map"] if os.path.exists(BASE+"model.safetensors.index.json") else collections.defaultdict(lambda: "model.safetensors")
        g=lambda k: safe_open(BASE+ix[k],"pt",device="cuda").get_tensor(k).bfloat16()
        m.E=[g(EKEY)*ESCALE if ESCALE!=1. else g(EKEY)]; m.U=[g(UKEY) if UKEY!=EKEY else g(EKEY)]; m.inv=(1/(1e6**(torch.arange(0,D,2).float()/D))).cuda(); return m
    def rope(s,x,pos):   # x [B,n,heads,D], pos [B,n]
        f=pos.float()[...,None]*s.inv; e=torch.cat([f,f],-1)[:,:,None]; a,b=x[...,:D//2],x[...,D//2:]; return x*e.cos().to(x.dtype)+torch.cat([-b,a],-1)*e.sin().to(x.dtype)
    def blocks(s,seqs,starts,k):
        """seqs: list of (ids cpu, h int16 cpu, P); starts: per sequence numpy array of block starts (position of the known token). Returns hidden [sum M, k, H], and for each block its targets [.,k] (-1 past the end)."""
        B=len(seqs); Ls=[len(x[0]) for x in seqs]; A=max(Ls); Ms=[len(x) for x in starts]; M=max(Ms); b=k+1
        h=torch.cat([x[1] for x in seqs]).pin_memory().cuda(non_blocking=True).view(torch.bfloat16); bi=torch.from_numpy(np.repeat(np.arange(B),Ls)).cuda(); pi=torch.from_numpy(np.concatenate([np.arange(l) for l in Ls])).cuda()
        ids=torch.full((B,A+b+1),-1).pin_memory()
        for i,x in enumerate(seqs): ids[i,:Ls[i]]=x[0]
        st=torch.full((B,M),-1)
        for i,x in enumerate(starts): st[i,:Ms[i]]=torch.from_numpy(x)
        ids,st=ids.cuda(),st.cuda(); ok=st>=0; s0=st.clamp(min=0); ctx=torch.zeros(B,A,H,device="cuda",dtype=torch.bfloat16).index_put((bi,pi),s.hidden_norm(s.fc(h)).bfloat16())
        tok=torch.full((B,M,b),MASK,device="cuda"); tok[:,:,0]=ids.gather(1,s0).clamp(min=0); x=s.E[0][tok].view(B,M*b,H); pos=(s0[:,:,None]+torch.arange(b,device="cuda")).view(B,M*b); apos=torch.arange(A,device="cuda")[None].expand(B,A)
        mc=apos[:,None,:]<s0[:,:,None]; mc=mc.repeat_interleave(b,1); own=torch.eye(M,dtype=torch.bool,device="cuda").repeat_interleave(b,0).repeat_interleave(b,1)[None].expand(B,M*b,M*b); mask=torch.cat([mc,own],-1)[:,None]; R=NH//NKV
        for l in s.layers:
            t=l.self_attn; z=l.input_layernorm(x); q=s.rope(t.q_norm(t.q_proj(z).view(B,M*b,NH,D)),pos)
            kk=torch.cat([s.rope(t.k_norm(t.k_proj(ctx).view(B,A,NKV,D)),apos),s.rope(t.k_norm(t.k_proj(z).view(B,M*b,NKV,D)),pos)],1); v=torch.cat([t.v_proj(ctx),t.v_proj(z)],1).view(B,A+M*b,NKV,D)
            kk,v=[y.transpose(1,2).repeat_interleave(R,1).to(q.dtype) for y in (kk,v)]
            x=x+t.o_proj(F.scaled_dot_product_attention(q.transpose(1,2),kk,v,attn_mask=mask).transpose(1,2).reshape(B,M*b,NH*D)); x=x+l.mlp(l.post_attention_layernorm(x))
        x=s.norm(x).view(B,M,b,H)[:,:,1:][ok]; tp=(s0[:,:,None]+1+torch.arange(k,device="cuda")); tg=ids.gather(1,tp.view(B,-1)).view(B,M,k)[ok]; return x,tg
    def loss(s,seqs,k=7,M=32,gamma=4.,rng=np.random):
        """CE on M random block starts per request, position weights exp(-i/gamma) as in DFlash."""
        starts=[]
        for ids,_,P in seqs: c=np.arange(P-1,len(ids)-1); starts.append(np.sort(rng.choice(c,min(M,len(c)),replace=False)))
        x,t=s.blocks(seqs,starts,k); w=torch.exp(-torch.arange(k,device="cuda")/gamma).expand(t.shape); v=t>=0; ce=F.cross_entropy(cap(F.linear(x[v].to(torch.bfloat16),s.U[0]).float()),t[v],reduction="none"); return (ce*w[v]).sum(),float(w[v].sum())
    @torch.no_grad()
    def acc(s,seq,k=7,chunk=64):
        """accepted drafts at every output position p (block starts at the last known token, P+p-1)."""
        ids,h,P=seq; out=[]; c=np.arange(P-1,len(ids)-1)
        for i in range(0,len(c),chunk):
            x,t=s.blocks([seq],[c[i:i+chunk]],k); pr=F.linear(x.to(torch.bfloat16),s.U[0]).argmax(-1); out.append(((pr==t)&(t>=0)).long().cumprod(1).sum(1).cpu())
        return torch.cat(out).numpy()
def cap(l): return SOFTCAP*torch.tanh(l/SOFTCAP) if SOFTCAP else l
def micro(seqs,k): s=sorted(seqs,key=lambda x:len(x[0])); return [s[i:i+k] for i in range(0,len(s),k)]
def step(m,opt,ps,batch,k=7,M=32,mb=8):
    opt.zero_grad(set_to_none=True); n=0.
    for g in micro(fetch(batch),mb):
        with torch.autocast("cuda",dtype=torch.bfloat16): l,c=m.loss(g,k,M)
        l.backward(); n+=c
    G=[p.grad for p in ps]; torch._foreach_div_(G,n); torch.nn.utils.clip_grad_norm_(G,1.0,foreach=True); opt.step()
