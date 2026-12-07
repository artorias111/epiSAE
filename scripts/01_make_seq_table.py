import glob
import hashlib
import pandas as pd

files = sorted(glob.glob("data/raw/siraj-variant-pairs/variant-pairs-*.parquet"))
df = pd.concat([pd.read_parquet(f) for f in files])

states = ["sequence", "altref_sequence", "refalt_sequence", "altalt_sequence"]
seqs = pd.unique(df[states].to_numpy().ravel())

out = pd.DataFrame({"sequence": seqs})
out["seq_id"] = [hashlib.sha1(s.encode()).hexdigest()[:16] for s in out["sequence"]]
out["length"] = out["sequence"].str.len()
assert out["seq_id"].is_unique
assert out["sequence"].str.fullmatch("[ACGT]+").all()

out[["seq_id", "length", "sequence"]].to_csv("data/unique_sequences.tsv", sep="\t", index=False)
print("rows", len(df), "unique sequences", len(out))
print(out["length"].describe())
