"""Группировка дублей и родственников; от семьи остаётся набор с наименьшим номером."""
import json, re, hashlib, itertools
import numpy as np
import pandas as pd
import config

L = [json.loads(s) for s in (config.DATA_DIR / "collect_log.jsonl").read_text(encoding="utf8").splitlines()]
M = pd.DataFrame([r for r in L if r["ok"]]).sort_values("did").drop_duplicates("did").reset_index(drop=True)
# серии с общим происхождением, которые по имени и значениям не ловятся: дополняется после просмотра списка
SERIES = json.loads((config.ROOT_DIR / "series.json").read_text(encoding="utf8")) if (config.ROOT_DIR / "series.json").exists() else {}

def base(name):
    s = re.sub(r"_seed_.*|\(.*?\)|[-_](dropped|clean|cleaned|reproduced|version|v\d+|binary|binarized|small|full|nominal|numeric).*", "", name.lower())
    return re.sub(r"[^a-zа-я]", "", s)

GENERIC = re.compile(r"^(v|x|f|a|att|attr|attribute|feature|col|var|input|oz)?[_ ]?\d+$", re.I)
info = {}
for r in M.itertuples():
    df = pd.read_csv(config.PROCESSED_DIR / f"{r.did}.csv")
    X = df.drop(columns="target")
    names = {str(c).lower().strip() for c in X.columns}
    real = {c for c in names if not GENERIC.match(c)}
    sig = {hashlib.md5(np.sort(X[c].to_numpy().round(6)).tobytes()).hexdigest() for c in X.columns if X[c].nunique() > 10}
    info[r.did] = (base(r.name), real if len(real) >= 3 and len(real) >= .5 * len(names) else set(), sig, len(X))

par = {d: d for d in info}
def root(d):
    while par[d] != d: d = par[d]
    return d
why = []
for a, b in itertools.combinations(info, 2):
    A, B, w = info[a], info[b], None
    if A[0] and A[0] == B[0]: w = "имя"
    elif A[1] and B[1] and len(A[1] & B[1]) / len(A[1] | B[1]) >= .8: w = "признаки"
    elif A[3] == B[3] and A[2] and B[2] and len(A[2] & B[2]) >= .5 * min(len(A[2]), len(B[2])): w = "значения"
    if w:
        why.append((a, b, w)); x, y = root(a), root(b); par[max(x, y)] = min(x, y)
nm = M.set_index("did").name
for key, pat in SERIES.items():
    ds = [d for d in info if re.search(pat, nm[d], re.I)]
    for d in ds[1:]:
        why.append((ds[0], d, "серия " + key)); x, y = root(ds[0]), root(d); par[max(x, y)] = min(x, y)
M["family"] = M.did.map(root)
M.to_csv(config.DATA_DIR / "manifest_all.csv", index=False)
C = M[M.did == M.family]
C.to_csv(config.DATA_DIR / "corpus.csv", index=False)
pd.DataFrame(why, columns=["a", "b", "why"]).to_csv(config.DATA_DIR / "family_links.csv", index=False)
if __name__ == "__main__":
    print("наборов", len(M), "семей", len(C), "диапазоны", pd.cut(C.ir, [0, 3, 9, 1e9], right=False).value_counts().tolist())
    for f, g in M.groupby("family"):
        if len(g) > 1: print(f, len(g), "|", "; ".join(g.name)[:260])
    print("ОДИНОЧКИ:", "; ".join(f"{r.name}[{r.n_rows}x{r.n_features}]" for r in C.itertuples() if (M.family == r.did).sum() == 1))
