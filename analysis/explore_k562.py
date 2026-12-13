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
s21 = pd.read_csv("/Users/shriram/Documents/PhD/Side projects/open source/claude-stuff/epiSAE/data/siraj_table21_nonadditive.tsv", sep="\t")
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
