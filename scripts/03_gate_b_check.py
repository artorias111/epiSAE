import csv
import sys
import torch
from evo2 import Evo2
from huggingface_hub import hf_hub_download

in_tsv = sys.argv[1]
n_seqs = 256
batch_size = 32
k = 64

with open(in_tsv) as f:
    rows = [r for r in csv.DictReader(f, delimiter="\t") if r["length"] == "200"]
rows = sorted(rows, key=lambda r: r["seq_id"])[:n_seqs]
seqs = [r["sequence"] for r in rows]
print("sequences", len(seqs))

evo = Evo2("evo2_7b_262k")
model = evo.model

cache = {}
def hook(module, inp, out):
    cache["out"] = out[0] if isinstance(out, tuple) else out
model.blocks[26].register_forward_hook(hook)

def run(batch):
    toks = torch.tensor([evo.tokenizer.tokenize(s) for s in batch], dtype=torch.long).to("cuda:0")
    with torch.inference_mode():
        logits = model(toks)[0].float()
    lp = torch.log_softmax(logits[:, :-1], dim=-1).gather(-1, toks[:, 1:].unsqueeze(-1)).squeeze(-1)
    return lp.sum(dim=1).cpu(), cache["out"].float().cpu()

alone_ll, alone_acts, repeat_ll = [], [], []
for s in seqs:
    ll, acts = run([s])
    alone_ll.append(ll[0])
    alone_acts.append(acts[0])
alone_ll = torch.stack(alone_ll)
alone_acts = torch.stack(alone_acts)

for s in seqs[:16]:
    ll, _ = run([s])
    repeat_ll.append(ll[0])
repeat_ll = torch.stack(repeat_ll)

batch_ll, batch_acts = [], []
for i in range(0, len(seqs), batch_size):
    ll, acts = run(seqs[i:i + batch_size])
    batch_ll.append(ll)
    batch_acts.append(acts)
batch_ll = torch.cat(batch_ll)
batch_acts = torch.cat(batch_acts)

print("== 1. summed log-lik, alone vs batched")
d = (alone_ll - batch_ll).abs()
print(f"summed ll mean {alone_ll.mean():.2f} sd across seqs {alone_ll.std():.2f}")
print(f"alone vs batched abs diff mean {d.mean():.4f} median {d.median():.4f} max {d.max():.4f}")
print(f"alone vs alone repeat abs diff max {(alone_ll[:16] - repeat_ll).abs().max():.4f}")

print("== 2. layer-26 acts, alone vs batched")
rel = (alone_acts - batch_acts).norm(dim=-1) / alone_acts.norm(dim=-1)
print(f"per-token relative diff mean {rel.mean():.4f} max {rel.max():.4f}")

print("== 3. layer-26 norm by position")
pos_norm = alone_acts.norm(dim=-1).mean(dim=0)
print("mean norm positions 0-4", [round(v, 1) for v in pos_norm[:5].tolist()])
print(f"mean norm positions 5+ {pos_norm[5:].mean():.1f}, max over 5+ {pos_norm[5:].max():.1f} at {5 + pos_norm[5:].argmax().item()}")

sae_path = hf_hub_download(repo_id="Goodfire/Evo-2-Layer-26-Mixed", filename="sae-layer26-mixed-expansion_8-k_64.pt")
sd = torch.load(sae_path, map_location="cpu", weights_only=False)
sd = {key.replace("_orig_mod.", ""): v for key, v in sd.items()}
W = sd["W"].float().cuda()
b_enc = sd["b_enc"].float().cuda()
b_dec = sd["b_dec"].float().cuda()
print("SAE W", tuple(W.shape), "b_enc", tuple(b_enc.shape), "b_dec", tuple(b_dec.shape))

def encode(x, sub_bdec):
    pre = (x - b_dec if sub_bdec else x) @ W + b_enc
    f = torch.relu(pre)
    top = torch.topk(f, k, dim=-1)
    z = torch.zeros_like(f).scatter(-1, top.indices, top.values)
    return z

def fve(x, x_hat):
    return 1 - ((x - x_hat) ** 2).sum() / ((x - x.mean(dim=0)) ** 2).sum()

print("== 4. SAE reconstruction, alone acts, per-token TopK k=64")
x_all = alone_acts.reshape(-1, 4096).cuda()
x_no0 = alone_acts[:, 1:].reshape(-1, 4096).cuda()
best = None
for sub_bdec in (False, True):
    for scale in (1.0, 2.742, 1 / 2.742):
        res = []
        for x in (x_all, x_no0):
            z = encode(x * scale, sub_bdec)
            x_hat = (z @ W.T + b_dec) / scale
            res.append(fve(x, x_hat).item())
        l0 = (z > 0).sum(dim=-1).float().mean().item()
        print(f"sub_bdec {sub_bdec} scale {scale:.3f} FVE all {res[0]:.3f} FVE without pos0 {res[1]:.3f} L0 {l0:.1f}")
        if best is None or res[1] > best[2]:
            best = (sub_bdec, scale, res[1])
print("best config", best)

print("== 5. feature stability, alone vs batched, best config")
sub_bdec, scale, _ = best
za = encode(alone_acts[:, 1:].reshape(-1, 4096).cuda() * scale, sub_bdec) > 0
zb = encode(batch_acts[:, 1:].reshape(-1, 4096).cuda() * scale, sub_bdec) > 0
jac = (za & zb).sum(dim=-1).float() / (za | zb).sum(dim=-1).float()
print(f"per-token Jaccard of active features mean {jac.mean():.3f} min {jac.min():.3f} frac tokens identical {(jac == 1).float().mean():.3f}")
print(f"peak gpu mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
