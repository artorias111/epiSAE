import time
import torch
from evo2 import Evo2
from huggingface_hub import hf_hub_download

print("torch", torch.__version__, "cuda", torch.version.cuda)
print("gpu", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))

t0 = time.time()
evo = Evo2("evo2_7b_262k")
print(f"model loaded in {time.time() - t0:.0f}s")
print("param dtype", next(evo.model.parameters()).dtype)
print(f"gpu mem after load {torch.cuda.memory_allocated() / 1e9:.1f} GB")

blocks = evo.model.blocks
print("n blocks", len(blocks))
print("block 26 type", type(blocks[26]).__name__)

cache = {}
def hook(module, inp, out):
    cache["out"] = out[0] if isinstance(out, tuple) else out
handle = blocks[26].register_forward_hook(hook)

seq = "ACTGGCCGCTTGACG" * 13
toks = torch.tensor(evo.tokenizer.tokenize(seq), dtype=torch.long).unsqueeze(0).to("cuda:0")

with torch.inference_mode():
    logits1 = evo.model(toks)[0]
    acts1 = cache["out"].float().clone()
    logits2 = evo.model(toks)[0]
    acts2 = cache["out"].float().clone()
handle.remove()

print("seq len", len(seq), "logits shape", tuple(logits1.shape))
print("blocks.26 output shape", tuple(acts1.shape), "dtype", cache["out"].dtype)
print(f"per-token L2 norm mean {acts1.norm(dim=-1).mean():.2f} min {acts1.norm(dim=-1).min():.2f} max {acts1.norm(dim=-1).max():.2f}")
print("repeat max abs diff acts", (acts1 - acts2).abs().max().item())
print("repeat max abs diff logits", (logits1.float() - logits2.float()).abs().max().item())
print(f"peak gpu mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")

sae_path = hf_hub_download(repo_id="Goodfire/Evo-2-Layer-26-Mixed", filename="sae-layer26-mixed-expansion_8-k_64.pt")
print("sae file", sae_path)
sae = torch.load(sae_path, map_location="cpu", weights_only=False)
if isinstance(sae, dict):
    for k, v in sae.items():
        print("sae key", k, tuple(v.shape) if hasattr(v, "shape") else v)
else:
    print("sae object type", type(sae))
