"""export_pointer.py <streamrec tag, e.g. once_d64_s0> <out.pt>: the fitted hidden-key pointer and key map of a run, as livedraft/recall.py loads them."""
import sys, torch
D = "/mnt/work/dev_patel/lora_research/specdecode/probe/icml/streamrec/"; p, m = (torch.load(D + sys.argv[1] + x, map_location="cpu") for x in (".ptr.pt", ".map.pt"))
torch.save(dict(mean=m[0], basis=m[1], pointer=p["hid"], k=7, m=4), sys.argv[2]); print("wrote", sys.argv[2], tuple(m[1].shape))
