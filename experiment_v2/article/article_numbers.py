"""Все числа статьи из data/ -> article/article_numbers.json. Запуск из корня: python article/article_numbers.py"""
import json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, binomtest
import config, nested_v2 as n

M = n.M
c, S, F, X = n.load(); y, R = n.labels(S, F), n.regret(S)
P = pd.read_csv(config.DATA_DIR / "predictions_v2.csv").set_index("did")
ids = list(c.index); pred = P[M].idxmax(axis=1)
out = {}
man = pd.read_csv(config.DATA_DIR / "manifest_all.csv")
def _raw_candidates():      # тот же отбор, что в collect_v2.candidates(), но до удаления повторов по имени
    k_ = 0
    for x_ in json.loads((config.DATA_DIR / "openml_listing_2026-12-25.json").read_text())["data"]["dataset"]:
        q = {z["name"]: float(z["value"]) for z in x_["quality"] if z["value"] not in ("", None)}
        try: n_, p_, lo, hi = q["NumberOfInstances"], q["NumberOfFeatures"] - 1, q["MinorityClassSize"], q["MajorityClassSize"]
        except KeyError: continue
        if lo < 20 or p_ < 1 or p_ > 2000 or not 200 <= n_ <= 50000 or hi / lo < 1.5: continue
        if q.get("NumberOfMissingValues", 0) / (n_ * p_) > 0.3: continue
        k_ += 1
    return k_
out["corpus"] = dict(по_описаниям=_raw_candidates(), кандидатов=sum(1 for _ in open(config.DATA_DIR / "collect_log.jsonl", encoding="utf8")), прошло=len(man), семей=len(c),
    семей_с_родственниками=int((man.family.value_counts() > 1).sum()), удалено=len(man) - len(c),
    ir_min=c.ir.min(), ir_max=c.ir.max(), ir_med=c.ir.median(), rows_min=int(c.n_rows.min()), rows_max=int(c.n_rows.max()),
    feat_min=int(c.n_features.min()), feat_max=int(c.n_features.max()), minority_min=int(c.minority.min()), missing_max=c.missing.max(),
    диапазоны=pd.cut(c.ir, [0, 3, 9, 1e9], right=False).value_counts(sort=False).tolist())
out["labels"] = y.value_counts().to_dict(); out["labels_share"] = y.value_counts(normalize=True).round(4).to_dict()
out["measurements"] = len(c) * 6 * 25; out["inapplicable"] = S.isna().sum().to_dict()
keep = X.columns[X.isna().mean() <= config.MF_MAX_NAN_FRACTION]
out["meta"] = dict(всего=X.shape[1], после_отсева_на_всём_корпусе=len(keep))
# стратегии
irrule = c.ir.map(lambda v: "smote" if v < 9 else "smote_enn")
pick = lambda s: pd.Series([R.at[d, s[d]] for d in ids], ids)
A = {"мета-модель": pick(pred), "random": R.mean(axis=1), "IR": pick(irrule)}
for m in M: A[m] = R[m]
H = {"мета-модель": pred == y, "IR": irrule == y}
for m in M: H[m] = y == m
opt = S.max(axis=1); r = A["мета-модель"]
ix = np.random.default_rng(42).integers(0, len(ids), (10000, len(ids)))
rows = {}
for k, q in A.items():
    lo, hi = np.percentile(q.to_numpy()[ix].mean(1), [2.5, 97.5]); d = r - q
    rows[k] = dict(top1=float(H[k].mean()) if k in H else 1 / 6, верно=int(H[k].sum()) if k in H else None, разрыв=q.mean(), ди=[lo, hi], медиана=q.median(),
                   pr_auc=opt.mean() - q.mean(), доля_оптимума=1 - q.mean() / opt.mean(), лучше=int((d < -1e-12).sum()), хуже=int((d > 1e-12).sum()),
                   равно=int((d.abs() <= 1e-12).sum()), d_станд=float(d.mean() / d.std()) if d.std() > 0 else None)
h = H["мета-модель"].to_numpy().astype(float); lo, hi = np.percentile(h[ix].mean(1), [2.5, 97.5]); rows["мета-модель"]["top1_ди"] = [lo, hi]
out["oracle_pr_auc"] = opt.mean()
# основной анализ протокола: двусторонний Уилкоксон, Холм на пять сравнений
main5 = ["class_weight", "baseline", "smote", "IR", "random"]
p = {k: wilcoxon((r - A[k]).where((r - A[k]).abs() > 1e-12, 0.)).pvalue for k in main5}
hm, m_ = {}, 0
for i, k in enumerate(sorted(p, key=p.get)): m_ = max(m_, min(1, p[k] * (len(p) - i))); hm[k] = m_
for k in main5: rows[k]["p"] = p[k]; rows[k]["p_холм"] = hm[k]
out["strategies"] = rows
# дополнительно (вне протокола): Мак-Немар по точности
mc = {}
for k in ["class_weight", "baseline", "smote", "IR", "smote_enn"]:
    b, d_ = int((H["мета-модель"] & ~H[k]).sum()), int((~H["мета-модель"] & H[k]).sum()); mc[k] = dict(только_мета=b, только_стратегия=d_, p=binomtest(b, b + d_, .5).pvalue)
m_ = 0
for i, k in enumerate(sorted(mc, key=lambda k: mc[k]["p"])): m_ = max(m_, min(1, mc[k]["p"] * (len(mc) - i))); mc[k]["p_холм"] = m_
out["mcnemar"] = mc
out["top3"] = float(np.mean([y[d] in P.loc[d, M].astype(float).nlargest(3).index for d in ids])); t3 = y.value_counts(normalize=True).iloc[:3]
out["top3_const"] = dict(метки=list(t3.index), доля=float(t3.sum()))
out["regret_dist"] = dict(нулевой=int((r < 1e-12).sum()), доля_нулевого=float((r < 1e-12).mean()), точных=int((pred == y).sum()), le002=float((r <= .02).mean()), n_le002=int((r <= .02).sum()),
    gt01=int((r > .1).sum()), p75=float(np.percentile(r, 75)), p90=float(np.percentile(r, 90)), максимум=float(r.max()), среднее_к_медиане=float(r.mean() / r.median()))
miss = pred != y
out["errors"] = dict(несовпадений=int(miss.sum()), из_них_разрыв_lt0005=int((miss & (r < .005)).sum()), с_smote_enn=int((miss & ((pred == "smote_enn") | (y == "smote_enn"))).sum()),
    рекомендовано=pred.value_counts().to_dict(), верно_по_меткам=(pred[pred == y]).value_counts().to_dict())
top = r.nlargest(4); out["worst"] = [dict(did=int(d), name=c.name[d], разрыв=float(r[d]), метка=y[d], рекомендация=pred[d], pr_метки=float(S.at[d, y[d]]), pr_реком=float(S.at[d, pred[d]]), ir=float(c.ir[d])) for d in top.index]
band = pd.cut(c.ir, [0, 3, 9, 1e9], right=False, labels=["лёгкий", "средний", "тяжёлый"])
T = pd.DataFrame({"r": r, "hit": pred == y, "cw": R.class_weight, "base": R.baseline, "b": band})
out["bands"] = {k: dict(n=len(g), верно=int(g.hit.sum()), top1=float(g.hit.mean()), разрыв=float(g.r.mean()), медиана=float(g.r.median()), class_weight=float(g.cw.mean()), baseline=float(g.base.mean())) for k, g in T.groupby("b", observed=True)}
# устойчивость метки: в каждом повторе лучший способ определяется тем же правилом, что и метка
# (PR-AUC, при равенстве F1, затем порядок в списке). В extra_v2.py стоит idxmax, который при равенстве
# берёт первый по алфавиту столбец, из-за этого там получалось 0,571 и 0,180.
a, ob_in, ob_out = [], [], []
for d in ids:
    L = pd.read_csv(config.DATA_DIR / "per_dataset" / f"{d}_label.csv")
    t = L.groupby(["repeat", "method"])[["pr_auc", "f1"]].mean()
    w = []
    for rep in range(5):
        o = t.loc[rep].reindex(M).assign(o=range(len(M))).dropna(subset=["pr_auc"]).sort_values(["pr_auc", "f1", "o"], ascending=[False, False, True])
        w.append(o.index[0])
    a.append(np.mean([z == y[d] for z in w]))
    # смещение оракула: способ выбирается по четырём повторам, оценивается на пятом
    pr = t.pr_auc.unstack().reindex(columns=M)
    for rep in range(5):
        tr_ = pr.drop(index=rep).mean().dropna()
        ob_out.append(pr.loc[rep, tr_.idxmax()]); ob_in.append(pr.loc[rep].max())
ob_out, ob_in = np.array(ob_out, float), np.array(ob_in, float)
out["oracle_bias"] = dict(оракул_25_блоков=float(S.max(axis=1).mean()), перебор_на_отложенном_повторе=float(np.nanmean(ob_out)),
                          максимум_в_том_же_повторе=float(np.nanmean(ob_in)), разность=float(S.max(axis=1).mean() - np.nanmean(ob_out)))
g = S.apply(lambda v: v.nlargest(2).iloc[0] - v.nlargest(2).iloc[1], axis=1)
out["stability"] = dict(в_повторе=float(np.mean(a)), во_всех_пяти=float(np.mean(np.array(a) == 1)), n_во_всех_пяти=int((np.array(a) == 1).sum()), разница_1_2_lt0005=float((g < .005).mean()), медиана_разницы=float(g.median()))
out["kinds"] = P.kind.value_counts().to_dict(); out["configs_top"] = P.config.value_counts().head(5).to_dict()
json.dump(out, open(pathlib.Path(__file__).with_name("article_numbers.json"), "w", encoding="utf8"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
