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
