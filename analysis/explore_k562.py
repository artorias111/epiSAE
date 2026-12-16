# EDA through the parquet files
# %%
import pandas as pd

# %%
d = pd.read_parquet("../data/raw/siraj-variant-pairs/variant-pairs-k562.parquet")
print(d.shape)

# %%
# Calculate the epsilons
d['eps_act'] = d['refref_activity'] + d['altalt_activity'] - d['refalt_activity'] - d['altref_activity']

d['eps_skew'] = d['altalt_log2_skew'] - d['altref_log2_skew'] - d['refalt_log2_skew']

# %%
# Sanity check
print(d.shape)

# Get a summary of eps and eps_skew
print((d['eps_act'] - d['eps_skew']).abs().describe())

# %%
# Count the pairs with 2 or more windows
n = d.groupby("variant_pair_group_id")["window"].nunique()

print(n.value_counts().sort_index())

# %%
d41 = d[d["library"] == "OL41"]
d41.shape
per_pair = d41.groupby("variant_pair_group_id").size()
per_pair.value_counts().sort_index()

# %%
d["oligo"] = d["window"] + "_" + d["center_variant"]
d41 = d[d["library"] == "OL41"]

w = d41.pivot(index="variant_pair_group_id", columns="oligo", values="interaction_log2_skew")
w.head()

# %%
both = w[["left_var1", "right_var2"]].dropna()
print("pairs measured in both windows:", len(both))
print("Pearson r:", both["left_var1"].corr(both["right_var2"]))

# %%
ranks = both.rank()
print("Spearman r:", ranks["left_var1"].corr(ranks["right_var2"]))
both.plot.scatter(x="left_var1", y="right_var2", s=4, alpha=0.4)


# %%
act = d41.pivot(index="variant_pair_group_id", columns="oligo", values="any_active")
act.head()

# %%
keep = (act["left_var1"] == True) & (act["right_var2"] == True)
active_ids = keep[keep].index

both_act = both[both.index.isin(active_ids)]
print("pairs active in both windows:", len(both_act))
print("Pearson r:", both_act["left_var1"].corr(both_act["right_var2"]))

ranks_act = both_act.rank()
print("Spearman r:", ranks_act["left_var1"].corr(ranks_act["right_var2"]))
both_act.plot.scatter(x="left_var1", y="right_var2", s=4, alpha=0.4)


# %%
s21 = pd.read_csv("../data/siraj_table21_nonadditive.tsv", sep="\t") # changed to relative path
print(s21["Cell type"].value_counts())

s21_pairs = set(zip(s21["Variant 1"], s21["Variant 2"])) | set(zip(s21["Variant 2"], s21["Variant 1"]))
d["siraj_interacting"] = [(a, b) in s21_pairs for a, b in zip(d["variant1"], d["variant2"])]

per_pair = d.groupby("variant_pair_group_id")[["siraj_interacting", "label"]].max()
print(pd.crosstab(per_pair["siraj_interacting"], per_pair["label"]))

# %%
# Pair table: one row per variant pair, all cell lines and libraries
import glob

files = sorted(glob.glob("../data/raw/siraj-variant-pairs/variant-pairs-*.parquet"))
all_d = pd.concat([pd.read_parquet(f) for f in files])
all_d["siraj_interacting"] = [(a, b) in s21_pairs for a, b in zip(all_d["variant1"], all_d["variant2"])]

pairs = all_d.groupby("variant_pair_group_id").agg(
    variant1=("variant1", "first"),
    variant2=("variant2", "first"),
    distance=("distance", "first"),
    component_id=("component_id", "first"),
    active=("any_active", "max"),
    siraj_interacting=("siraj_interacting", "max"),
    n_oligos=("sequence", "nunique"),
)
print(pairs.shape)
print(pd.crosstab(pairs["active"], pairs["siraj_interacting"]))
print(pairs.groupby("siraj_interacting")["distance"].median())

# %%
# Baseline: does distance alone separate interacting pairs?
from sklearn.metrics import roc_auc_score, average_precision_score

p = pairs[pairs["active"]]
y = p["siraj_interacting"]
score = -p["distance"]

print("active pairs:", len(p), "fraction interacting:", round(y.mean(), 3))
print("distance AUROC:", round(roc_auc_score(y, score), 3))
print("distance AUPRC:", round(average_precision_score(y, score), 3))


# %%
import hashlib

states = {"rr": "sequence", "ar": "altref_sequence", "ra": "refalt_sequence", "aa": "altalt_sequence"}
for tag, col in states.items():
    all_d["sid_" + tag] = [hashlib.sha1(s.encode()).hexdigest()[:16] for s in all_d[col]]

useq = pd.read_csv("../data/unique_sequences.tsv", sep="\t")
known = set(useq["seq_id"])
for tag in states:
    missing = (~all_d["sid_" + tag].isin(known)).sum()
    print(tag, "missing", missing)

# %%
import torch
import glob

shard_files = sorted(glob.glob("../data/shard_*_main.pt"))
shards = [torch.load(f, map_location="cpu") for f in shard_files]

lookup = {}
for si, sh in enumerate(shards):
    for ri, sid in enumerate(sh["seq_ids"]):
        lookup[sid] = (si, ri)

print("shards", len(shards), "sequences", len(lookup))
print("k", shards[0]["k"], "skip", shards[0]["skip"])

known_sids = set(lookup)
for tag in states:
    print(tag, "found", all_d["sid_" + tag].isin(known_sids).all())

# %%
D_SAE = 32768

def sae_mean(sid):
    si, ri = lookup[sid]
    idx = shards[si]["sae_idx"][ri][10:]
    val = shards[si]["sae_val"][ri][10:]
    out = torch.zeros(D_SAE)
    out.index_add_(0, idx.reshape(-1).long(), val.reshape(-1).float())
    return out / idx.shape[0]

row = all_d[all_d["siraj_interacting"]].iloc[0]
z = {t: sae_mean(row["sid_" + t]) for t in states}
inter = z["aa"] - z["ar"] - z["ra"] + z["rr"]

print("pair", row["variant_pair_group_id"], "distance", row["distance"])
for t in states:
    si, ri = lookup[row["sid_" + t]]
    print(t, "positions", shards[si]["sae_idx"][ri].shape[0] - 10,
          "norm", round(z[t].norm().item(), 2),
          "nonzero", int((z[t] != 0).sum()))
print("interaction norm", round(inter.norm().item(), 4))
print("interaction nonzero", int((inter != 0).sum()))
print("ratio", round((inter.norm() / torch.stack(list(z.values())).norm(dim=1).mean()).item(), 4))
