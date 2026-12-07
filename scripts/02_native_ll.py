import csv
import sys
import time
from collections import defaultdict
import torch
from evo2 import Evo2

in_tsv = sys.argv[1]
out_dir = sys.argv[2]
batch_size = int(sys.argv[3]) if len(sys.argv) > 3 else 32
only = sys.argv[4].split(",") if len(sys.argv) > 4 else None

left_adapter = "ACTGGCCGCTTGACG"
right_adapter = "CACTGCGGCTCCTGC"
complement = str.maketrans("ACGT", "TGCA")

def revcomp(s):
    return s.translate(complement)[::-1]

contexts = {
    "bare": lambda s: s,
    "adapters": lambda s: left_adapter + s + right_adapter,
    "revcomp": revcomp,
}
if only:
    contexts = {k: v for k, v in contexts.items() if k in only}
print("batch size", batch_size, "contexts", list(contexts))

with open(in_tsv) as f:
    rows = list(csv.DictReader(f, delimiter="\t"))
print("sequences", len(rows))

evo = Evo2("evo2_7b_262k")
model = evo.model

def logprobs(seqs):
    toks = torch.tensor([evo.tokenizer.tokenize(s) for s in seqs], dtype=torch.long).to("cuda:0")
    with torch.inference_mode():
        logits = model(toks)[0].float()
    lp = torch.log_softmax(logits[:, :-1], dim=-1)
    return lp.gather(-1, toks[:, 1:].unsqueeze(-1)).squeeze(-1).cpu()

suffix = "" if batch_size == 32 else f"_b{batch_size}"

for name, transform in contexts.items():
    t0 = time.time()
    by_length = defaultdict(list)
    for r in rows:
        s = transform(r["sequence"])
        by_length[len(s)].append((r["seq_id"], s))

    ids, out = [], []
    n_batches = 0
    for length, items in by_length.items():
        for i in range(0, len(items), batch_size):
            chunk = items[i:i + batch_size]
            lp = logprobs([s for _, s in chunk])
            ids.extend(sid for sid, _ in chunk)
            out.extend(lp[j].clone() for j in range(len(chunk)))
            n_batches += 1
            if n_batches % 100 == 0:
                print(f"{name} batches {n_batches} seqs {len(ids)} {time.time() - t0:.0f}s", flush=True)

    first_id, first_seq = by_length[max(by_length, key=lambda k: len(by_length[k]))][0]
    alone = logprobs([first_seq])[0]
    batched = out[ids.index(first_id)]
    print(f"{name} batch-vs-alone max abs diff {(alone - batched).abs().max().item():.2e}")

    torch.save({"seq_id": ids, "logprob": out, "context": name, "batch_size": batch_size,
                "left_adapter": left_adapter, "right_adapter": right_adapter},
               f"{out_dir}/native_ll_{name}{suffix}.pt")
    print(f"{name} done: {len(ids)} seqs in {time.time() - t0:.0f}s, peak mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
