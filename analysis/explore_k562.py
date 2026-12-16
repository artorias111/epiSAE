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


# %%
sid_cols = ["sid_" + t for t in states]
oligos = all_d.drop_duplicates(subset=["variant_pair_group_id"] + sid_cols)

per_pair = oligos.groupby("variant_pair_group_id").size()
print("pairs", len(per_pair), "unique oligos", len(oligos))
print(per_pair.describe())
print("sae_mean calls", 4 * len(oligos))

# %%
import time
import numpy as np

records = []
t0 = time.time()
for i, (pid, g) in enumerate(oligos.groupby("variant_pair_group_id")):
    acc = torch.zeros(D_SAE)
    norms, hap_norms = [], []
    for _, r in g.iterrows():
        z = {t: sae_mean(r["sid_" + t]) for t in states}
        v = z["aa"] - z["ar"] - z["ra"] + z["rr"]
        acc += v
        norms.append(v.norm().item())
        hap_norms.append(torch.stack(list(z.values())).norm(dim=1).mean().item())
    acc /= len(g)
    records.append({
        "variant_pair_group_id": pid,
        "n_oligos": len(g),
        "norm_of_mean": acc.norm().item(),
        "mean_of_norms": float(np.mean(norms)),
        "hap_norm": float(np.mean(hap_norms)),
    })
    if (i + 1) % 500 == 0:
        print(i + 1, "pairs", round(time.time() - t0), "s")

sae = pd.DataFrame(records).set_index("variant_pair_group_id")
sae["ratio"] = sae["norm_of_mean"] / sae["hap_norm"]
print(sae.shape, round(time.time() - t0), "s")
print(sae.describe())

# %%
ev = pairs.join(sae, rsuffix="_sae")
print("oligo counts agree:", (ev["n_oligos"] == ev["n_oligos_sae"]).all())
ev = ev[ev["active"]]
y = ev["siraj_interacting"]

print("active pairs", len(ev), "positives", int(y.sum()), "chance AUPRC", round(y.mean(), 3))
for col in ["norm_of_mean", "mean_of_norms", "ratio"]:
    print(col, "AUROC", round(roc_auc_score(y, ev[col]), 3),
          "AUPRC", round(average_precision_score(y, ev[col]), 3))
print("distance", "AUROC", round(roc_auc_score(y, -ev["distance"]), 3),
      "AUPRC", round(average_precision_score(y, -ev["distance"]), 3))

print()
print(ev[["norm_of_mean", "mean_of_norms", "ratio", "distance"]].corr(method="spearman")["distance"].round(3))


# %%
pair_ids = list(pairs.index)
pos = {pid: i for i, pid in enumerate(pair_ids)}
X = torch.zeros(len(pair_ids), D_SAE)

t0 = time.time()
for pid, g in oligos.groupby("variant_pair_group_id"):
    acc = torch.zeros(D_SAE)
    for _, r in g.iterrows():
        z = {t: sae_mean(r["sid_" + t]) for t in states}
        acc += z["aa"] - z["ar"] - z["ra"] + z["rr"]
    X[pos[pid]] = acc / len(g)

print(X.shape, round(time.time() - t0), "s", round(X.element_size() * X.nelement() / 1e6), "MB")
torch.save({"pair_ids": pair_ids, "X": X}, "../data/pair_interaction_sae.pt")


# %%
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict

blob = torch.load("../data/pair_interaction_sae.pt", weights_only=False)
idx = pd.Index(blob["pair_ids"])
mask = pairs.loc[idx, "active"].to_numpy()

Xa = blob["X"].numpy()[mask]
sub = pairs.loc[idx[mask]]
y = sub["siraj_interacting"].to_numpy().astype(int)
groups = sub["component_id"].to_numpy()
print(Xa.shape, "positives", y.sum(), "groups", len(np.unique(groups)))

cv = GroupKFold(n_splits=5)
rng = np.random.default_rng(0)
y_shuf = rng.permutation(y)

for C in [0.001, 0.01, 0.1, 1.0]:
    model = LogisticRegression(C=C, max_iter=2000)
    p = cross_val_predict(model, Xa, y, groups=groups, cv=cv, method="predict_proba")[:, 1]
    ps = cross_val_predict(model, Xa, y_shuf, groups=groups, cv=cv, method="predict_proba")[:, 1]
    print("C", C,
          "AUROC", round(roc_auc_score(y, p), 3),
          "AUPRC", round(average_precision_score(y, p), 3),
          "| shuffled", round(roc_auc_score(y_shuf, ps), 3), round(average_precision_score(y_shuf, ps), 3))




# %%
def evaluate(X, y, groups, alphas=(1000, 100, 10, 1), seed=0):
    cv = GroupKFold(n_splits=5)
    y_shuf = np.random.default_rng(seed).permutation(y)
    for a in alphas:
        m = LogisticRegression(alpha=a, max_iter=2000)
        p = cross_val_predict(m, X, y, groups=groups, cv=cv, method="predict_proba")[:, 1]
        ps = cross_val_predict(m, X, y_shuf, groups=groups, cv=cv, method="predict_proba")[:, 1]
        print("alpha", a,
              "AUROC", round(roc_auc_score(y, p), 3),
              "AUPRC", round(average_precision_score(y, p), 3),
              "| shuffled", round(roc_auc_score(y_shuf, ps), 3),
              round(average_precision_score(y_shuf, ps), 3))

def hid_mean(sid):
    si, ri = lookup[sid]
    return shards[si]["hidden_mean_from_pos10"][ri].float()

Xh = torch.zeros(len(pair_ids), 4096)
for pid, g in oligos.groupby("variant_pair_group_id"):
    acc = torch.zeros(4096)
    for _, r in g.iterrows():
        z = {t: hid_mean(r["sid_" + t]) for t in states}
        acc += z["aa"] - z["ar"] - z["ra"] + z["rr"]
    Xh[pos[pid]] = acc / len(g)

torch.save({"pair_ids": pair_ids, "X": Xh}, "../data/pair_interaction_hidden.pt")

Xha = Xh.numpy()[mask]
hnorm = np.linalg.norm(Xha, axis=1)
print("hidden zero-shot norm AUROC", round(roc_auc_score(y, hnorm), 3),
      "AUPRC", round(average_precision_score(y, hnorm), 3))
evaluate(Xha, y, groups)

# %%
key = ["variant_pair_group_id"] + sid_cols
ctrl = all_d.groupby(key, as_index=False).agg(
    component_id=("component_id", "first"),
    ar_label=("altref_label", "max"),
    ra_label=("refalt_label", "max"),
)
ctrl = ctrl.dropna(subset=["ar_label", "ra_label"])
print("oligos", len(ctrl), "AR emVar", int(ctrl["ar_label"].sum()), "RA emVar", int(ctrl["ra_label"].sum()))

feats, yc, gc = [], [], []
for r in ctrl.itertuples():
    rr = hid_mean(r.sid_rr)
    feats.append(hid_mean(r.sid_ar) - rr); yc.append(int(r.ar_label)); gc.append(r.component_id)
    feats.append(hid_mean(r.sid_ra) - rr); yc.append(int(r.ra_label)); gc.append(r.component_id)

Xc = torch.stack(feats).numpy()
yc = np.array(yc)
gc = np.array(gc)
print(Xc.shape, "positives", yc.sum(), "rate", round(yc.mean(), 3))

cnorm = np.linalg.norm(Xc, axis=1)
print("zero-shot norm AUROC", round(roc_auc_score(yc, cnorm), 3),
      "AUPRC", round(average_precision_score(yc, cnorm), 3))
evaluate(Xc, yc, gc)

# %%
def snv_diff(a, b):
    if len(a) != len(b):
        return None
    d = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if len(d) != 1:
        return None
    return d[0], a[d[0]], b[d[0]]

recs = []
for r in oligos.itertuples():
    for tag, col in [("ar", "altref_sequence"), ("ra", "refalt_sequence")]:
        d = snv_diff(r.sequence, getattr(r, col))
        if d is None:
            continue
        recs.append({"sid_rr": r.sid_rr, "sid_var": getattr(r, "sid_" + tag),
                     "pos": d[0], "ref": d[1], "alt": d[2], "component_id": r.component_id})

diag = pd.DataFrame(recs)
print(len(diag), "SNV states of", 2 * len(oligos))
print(diag["alt"].value_counts())

Xd = torch.stack([hid_mean(r.sid_var) - hid_mean(r.sid_rr) for r in diag.itertuples()]).numpy()
print(Xd.shape, "norm median", round(float(np.median(np.linalg.norm(Xd, axis=1))), 4))

from sklearn.model_selection import cross_val_score
m = LogisticRegression(alpha=10, max_iter=2000)
acc = cross_val_score(m, Xd, diag["alt"], groups=diag["component_id"], cv=GroupKFold(n_splits=5))
print("alt base accuracy", round(acc.mean(), 3),
      "majority class", round(diag["alt"].value_counts(normalize=True).max(), 3))
