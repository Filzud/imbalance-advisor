"""Вложенная проверка мета-модели и статистика. Каждый внешний шаг сохраняется, расчёт можно прерывать."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import json, sys, warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import KFold
import config
from compute_v2 import low_priority, WORKERS

M = list(config.BALANCING_METHODS)
OUT = config.DATA_DIR / "nested"

def load():
    c = pd.read_csv(config.DATA_DIR / "corpus.csv").set_index("did")
    S, F, X = {}, {}, {}
    for d in c.index:
        t = pd.read_csv(config.DATA_DIR / "per_dataset" / f"{d}_label.csv")
        bad = t.pr_auc.isna().groupby(t.method).mean() > .5
        S[d] = t.groupby("method").pr_auc.mean().where(~bad).reindex(M)
        F[d] = t.groupby("method").f1.mean().reindex(M)
        X[d] = pd.read_csv(config.DATA_DIR / "per_dataset" / f"{d}_meta.csv").set_index("feature").value
    return c, pd.DataFrame(S).T, pd.DataFrame(F).T, pd.DataFrame(X).T.replace([np.inf, -np.inf], np.nan)

def labels(S, F):
    r = {}
    for d in S.index:
        t = pd.DataFrame({"p": S.loc[d], "f": F.loc[d], "o": range(len(M))}).dropna(subset=["p"])
        r[d] = t.sort_values(["p", "f", "o"], ascending=[False, False, True]).index[0]
    return pd.Series(r)

def grid():
    g, out = np.random.default_rng(42), []
    for _ in range(12):
        out.append(("gb", dict(n_estimators=int(g.choice([100, 150, 200, 250, 300])), learning_rate=float(np.exp(g.uniform(np.log(.01), np.log(.3)))),
                               max_depth=int(g.integers(1, 5)), min_samples_leaf=int(g.integers(1, 9)), subsample=float(g.uniform(.6, 1)))))
        out.append(("rf", dict(n_estimators=int(g.choice([100, 200, 300, 400, 500, 600])), max_depth=int(g.integers(2, 17)), min_samples_leaf=int(g.integers(1, 9)),
                               max_features=[.5, "sqrt", "log2"][int(g.integers(3))], class_weight=[None, "balanced"][int(g.integers(2))])))
    return out

def fit_proba(kind, prm, Xa, ya, Xb):
    """Отсев и заполнение пропусков — только по обучающей части."""
    keep = Xa.columns[Xa.isna().mean() <= config.MF_MAX_NAN_FRACTION]
    med = Xa[keep].median()
    clip = lambda A: A[keep].fillna(med).fillna(0.).clip(-1e30, 1e30).to_numpy()
    m = (GradientBoostingClassifier if kind == "gb" else RandomForestClassifier)(random_state=config.RANDOM_SEED, **prm).fit(clip(Xa), ya)
    return pd.DataFrame(m.predict_proba(clip(Xb)), index=Xb.index, columns=m.classes_).reindex(columns=M, fill_value=0.)

def outer(d, X, y, R):
    warnings.simplefilter("ignore")
    tr = [i for i in X.index if i != d]
    folds = list(KFold(5, shuffle=True, random_state=config.RANDOM_SEED).split(tr))
    cost = []
    for kind, prm in grid():
        r = []
        for a, b in folds:
            a, b = [tr[i] for i in a], [tr[i] for i in b]
            p = fit_proba(kind, prm, X.loc[a], y[a], X.loc[b]).idxmax(axis=1)
            r += [R.at[i, p[i]] for i in b]
        cost.append(np.mean(r))
    k = int(np.argmin(cost)); kind, prm = grid()[k]
    p = fit_proba(kind, prm, X.loc[tr], y[tr], X.loc[[d]]).iloc[0]
    return {"did": int(d), "config": k, "kind": kind, "inner": float(cost[k]), **{m: float(p[m]) for m in M}}

def regret(S):
    return pd.DataFrame(S.max(axis=1).to_numpy()[:, None] - S.apply(lambda r: r.fillna(r.min()), axis=1).to_numpy(), S.index, M)

def report(c, S, y, R, P):
    ids = list(P.index); pred = P[M].idxmax(axis=1); pick = lambda s: pd.Series([R.at[d, s[d]] for d in ids], ids)
    const = lambda m: pd.Series(m, ids)
    A = {"мета-модель": pick(pred), "class_weight": pick(const("class_weight")), "baseline": pick(const("baseline")), "smote": pick(const("smote")),
         "правило по IR": pick(c.ir[ids].map(lambda v: "smote" if v < 9 else "smote_enn")), "случайный": R.loc[ids].mean(axis=1)}
    H = {"мета-модель": pred == y[ids], **{m: y[ids] == m for m in ("class_weight", "baseline", "smote")}}
    H["правило по IR"] = c.ir[ids].map(lambda v: "smote" if v < 9 else "smote_enn") == y[ids]
    opt = S.max(axis=1)[ids]; r = A["мета-модель"]; ix = np.random.default_rng(42).integers(0, len(ids), (10000, len(ids)))
    p = {k: wilcoxon((r - q).where((r - q).abs() > 1e-12, 0.)).pvalue for k, q in A.items() if k != "мета-модель"}
    h, m = {}, 0
    for i, k in enumerate(sorted(p, key=p.get)): m = max(m, min(1, p[k] * (len(p) - i))); h[k] = m
    rows = []
    for k, q in A.items():
        d = r - q; lo, hi = np.percentile(q.to_numpy()[ix].mean(1), [2.5, 97.5]); dl, dh = np.percentile(d.to_numpy()[ix].mean(1), [2.5, 97.5])
        rows.append(dict(стратегия=k, top1=H[k].mean() if k in H else 1 / 6, разрыв=q.mean(), ди_низ=lo, ди_верх=hi, медиана=q.median(), доля_оптимума=1 - q.mean() / opt.mean(),
                         разность=d.mean(), разн_низ=dl, разн_верх=dh, лучше=(d < -1e-12).sum(), хуже=(d > 1e-12).sum(), p=p.get(k), p_холм=h.get(k)))
    T = pd.DataFrame(rows)
    top3 = np.mean([y[d] in P.loc[d, M].astype(float).nlargest(3).index for d in ids])
    return T, top3, y[ids].value_counts(normalize=True).iloc[:3].sum()

def main():
    low_priority(); OUT.mkdir(exist_ok=True)
    c, S, F, X = load(); y, R = labels(S, F), regret(S)
    todo = [d for d in c.index if not (OUT / f"{d}.json").exists()]
    print("наборов", len(c), "осталось", len(todo), flush=True)
    with ProcessPoolExecutor(WORKERS, initializer=low_priority) as ex:
        for i, f in enumerate(as_completed([ex.submit(outer, d, X, y, R) for d in todo]), 1):
            r = f.result(); (OUT / f"{r['did']}.json").write_text(json.dumps(r)); print(i, len(todo), flush=True)
    P = pd.DataFrame([json.loads((OUT / f"{d}.json").read_text()) for d in c.index]).set_index("did")
    P.to_csv(config.DATA_DIR / "predictions_v2.csv"); S.to_csv(config.DATA_DIR / "scores_v2.csv"); y.rename("label").to_csv(config.DATA_DIR / "labels_v2.csv", index_label="did"); X.to_csv(config.DATA_DIR / "meta_features_v2.csv", index_label="did")
    T, t3, c3 = report(c, S, y, R, P); T.to_csv(config.DATA_DIR / "results_v2.csv", index=False)
    print(T.round(4).to_string()); print("top3", round(t3, 3), "три частые метки", round(c3, 3)); print(y.value_counts().to_dict(), P.kind.value_counts().to_dict())

if __name__ == "__main__":
    main()
