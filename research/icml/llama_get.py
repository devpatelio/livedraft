"""llama_get.py: the second target. Llama-3.1-8B-Instruct, its public DFlash drafter and 21 public LoRA adapters, into RAM storage (the disk is nearly full)."""
import json
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import snapshot_download
from llama_ids import ADP, D
def get(x): repo, dst = x; snapshot_download(repo, local_dir=dst, token=False, allow_patterns=["*.safetensors", "*.json", "*.model"], ignore_patterns=["checkpoint*", "original/*", "*/*"]); return repo
L = [("unsloth/Meta-Llama-3.1-8B-Instruct", D + "base"), ("z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat", D + "drafter")] + [(r, D + "adapters/" + n) for n, r in ADP.items()]
for r in ThreadPoolExecutor(6).map(get, L): print("got", r, flush=True)
