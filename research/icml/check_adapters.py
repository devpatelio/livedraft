import json,os,collections
from safetensors import safe_open
M="/mnt/work/dev_patel/lora_research/specdecode/adapters/manifest.json"
print(os.path.exists(M)); m=json.load(open(M)); print(len(m), m[0].keys() if isinstance(m,list) else list(m)[:3])
for e in m:
    p=e["path"]; c=json.load(open(p+"/adapter_config.json")); f=[x for x in os.listdir(p) if x.endswith(".safetensors")]
    ks=list(safe_open(p+"/"+f[0],"pt").keys()) if f else []
    mods=sorted({k.split(".lora_")[0].split(".")[-1] for k in ks if ".lora_" in k}); L=sorted({int(k.split("layers.")[1].split(".")[0]) for k in ks if "layers." in k})
    print(e["id"][:62].ljust(62),"r",c.get("r"),"a",c.get("lora_alpha"),"rs",c.get("use_rslora"),"dora",c.get("use_dora"),"mods",",".join(x[:4] for x in mods),"layers",(L[0],L[-1],len(L)) if L else None)
