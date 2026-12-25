"""Пример локального объяснения и итоговая модель. Запуск из корня: python article/example.py

КРИТЕРИЙ ВЫБОРА ПРИМЕРА (записан до расчёта SHAP, 25.12.2026):
среди наборов, для которых рекомендация при проверке с исключением набора совпала с меткой,
берётся набор с наибольшей предсказанной вероятностью рекомендованного способа
(при равенстве - с меньшим номером). SHAP считается по модели, обученной без этого набора,
с той конфигурацией, которую для него выбрала внутренняя проверка (data/nested/<did>.json).
"""
import json, sys, pathlib, warnings
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import KFold
import config, nested_v2 as n
from src import interpretation as I
warnings.simplefilter("ignore")
HERE = pathlib.Path(__file__).parent
M = n.M
c, S, F, X = n.load(); y, R = n.labels(S, F), n.regret(S)
P = pd.read_csv(config.DATA_DIR / "predictions_v2.csv").set_index("did")
pred = P[M].idxmax(axis=1); pmax = P[M].max(axis=1)

def fit(kind, prm, Xa, ya):
    keep = Xa.columns[Xa.isna().mean() <= config.MF_MAX_NAN_FRACTION]; med = Xa[keep].median()
    clip = lambda A: A[keep].fillna(med).fillna(0.).clip(-1e30, 1e30)
    m = (GradientBoostingClassifier if kind == "gb" else RandomForestClassifier)(random_state=config.RANDOM_SEED, **prm).fit(clip(Xa).to_numpy(), ya)
    return m, clip

ok = pmax[pred == y].sort_index()
d = int(ok.idxmax())
cand = ok.nlargest(5)
print("кандидаты:", {int(k): round(v, 3) for k, v in cand.items()}, "выбран", d, c.name[d])
k = int(P.config[d]); kind, prm = n.grid()[k]
tr = [i for i in X.index if i != d]
model, clip = fit(kind, prm, X.loc[tr], y[tr])
proba = pd.Series(model.predict_proba(clip(X.loc[[d]]).to_numpy())[0], model.classes_).reindex(M, fill_value=0.)
assert np.allclose(proba.to_numpy(), P.loc[d, M].astype(float).to_numpy(), atol=1e-9), "прогноз не воспроизвёлся"
bg = clip(X.loc[tr]); x = clip(X.loc[[d]])
# Перестановочный SHAP. В инструменте (src/interpretation.build_explainer) число вычислений модели оставлено
# по умолчанию (max_evals=500), при 132 признаках это одна перестановка, и мелкие вклады случайны.
# Здесь вклады усредняются по N_PERM перестановкам с явным зерном; второе зерно нужно для проверки устойчивости.
import shap, time
names = list(bg.columns); N_PERM = 50; MAX_EVALS = N_PERM * (2 * len(names) + 1); SEEDS = (0, 1)
ci = list(model.classes_).index(pred[d]); runs = {}
for sd in SEEDS:
    t0 = time.perf_counter()
    e_ = shap.Explainer(model.predict_proba, shap.maskers.Independent(bg, max_samples=config.SHAP_BACKGROUND_MAX), feature_names=names, seed=sd)
    q_ = e_(x, max_evals=MAX_EVALS)
    assert type(e_).__name__ == "PermutationExplainer"
    runs[sd] = (q_.values[0, :, ci], float(np.asarray(q_.base_values)[0, ci]), time.perf_counter() - t0)
    print("зерно", sd, "время", round(runs[sd][2], 1), "с", flush=True)
contrib, base, _ = runs[SEEDS[0]]; contrib2 = runs[SEEDS[1]][0]
rank1 = pd.Series(np.abs(contrib), names).rank(ascending=False).astype(int); rank2 = pd.Series(np.abs(contrib2), names).rank(ascending=False).astype(int)
stable = []                      # признаки, чьё место одинаково при обоих зёрнах, считая с первого места подряд
for f_ in rank1.sort_values().index:
    if rank1[f_] == rank2[f_]: stable.append(f_)
    else: break
print("устойчивые места:", stable, "| макс. расхождение вкладов между зёрнами", float(np.abs(contrib - contrib2).max()))
factors = I._top_factors(contrib, names, config.SHAP_TOP_FACTORS)
text = f"Рекомендован метод «{pred[d]}»: ключевые факторы — {I._reasons_phrase(factors)}."
order = np.argsort(-np.abs(contrib))
res = dict(did=d, name=c.name[d], n_rows=int(c.n_rows[d]), n_features=int(c.n_features[d]), ir=float(c.ir[d]), метка=y[d], рекомендация=pred[d],
           вероятность=float(proba[pred[d]]), вероятности=proba.round(4).to_dict(), конфигурация=dict(номер=k, вид=kind, **prm), база=base,
           сумма=float(base + contrib.sum()), текст=text, признаков=len(names),
           shap=dict(перестановок=N_PERM, max_evals=MAX_EVALS, фон=config.SHAP_BACKGROUND_MAX, зёрна=list(SEEDS), устойчивые_места=stable,
                     макс_расхождение=float(np.abs(contrib - contrib2).max()), время_с=[runs[sd][2] for sd in SEEDS],
                     топ_зерно_1=[names[j] for j in np.argsort(-np.abs(contrib))[:10]], топ_зерно_2=[names[j] for j in np.argsort(-np.abs(contrib2))[:10]],
                     вклады_зерно_2={names[j]: float(contrib2[j]) for j in np.argsort(-np.abs(contrib2))[:15]},
                     верных_smote=int(((pred == y) & (y == "smote")).sum())),
           вклады=[dict(признак=names[j], описание=I._humanize(names[j]), значение=float(x.iloc[0, j]), медиана_корпуса=float(bg.iloc[:, j].median()), shap=float(contrib[j])) for j in order],
           pr_auc={m: (None if pd.isna(S.at[d, m]) else float(S.at[d, m])) for m in M}, кандидаты={int(k_): float(v) for k_, v in cand.items()})
json.dump(res, open(HERE / "example.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
print(json.dumps({k_: v for k_, v in res.items() if k_ != "вклады"}, ensure_ascii=False))
for v in res["вклады"][:10]: print(v)
print("остальные", len(names) - 10, "в сумме", round(sum(v["shap"] for v in res["вклады"][10:]), 4))

# итоговая модель: та же внутренняя проверка, но на всём корпусе
ids = list(X.index); folds = list(KFold(5, shuffle=True, random_state=config.RANDOM_SEED).split(ids)); cost = []
for kind_, prm_ in n.grid():
    r = []
    for a, b in folds:
        a, b = [ids[i] for i in a], [ids[i] for i in b]
        p = n.fit_proba(kind_, prm_, X.loc[a], y[a], X.loc[b]).idxmax(axis=1); r += [R.at[i, p[i]] for i in b]
    cost.append(float(np.mean(r)))
kf = int(np.argmin(cost)); kind_, prm_ = n.grid()[kf]
fm, fclip = fit(kind_, prm_, X, y)
keep = list(fclip(X).columns)
joblib.dump(dict(model=fm, feature_names=keep, median=X[keep].median(), classes=list(fm.classes_), config=dict(номер=kf, вид=kind_, **prm_)), HERE / "final_model.joblib")
# группы мета-признаков
from pymfe.mfe import MFE
grp = {}
for g_ in config.META_FEATURE_GROUPS:
    for f in MFE.valid_metafeatures(groups=[g_]): grp.setdefault(f, g_)
gcount = pd.Series([grp.get(f.split(".")[0], "дисбаланс") for f in keep]).value_counts().to_dict()
graw = pd.Series([grp.get(f.split(".")[0], "дисбаланс") for f in X.columns]).value_counts().to_dict()
fin = dict(конфигурация=dict(номер=kf, вид=kind_, **prm_), внутренний_разрыв=cost[kf], признаков=len(keep), группы=gcount, группы_до_отсева=graw,
           сетка=[dict(номер=i, вид=a_, **b_) for i, (a_, b_) in enumerate(n.grid())], частота_конфигураций=P.config.value_counts().to_dict(),
           отсеяны=[f for f in X.columns if f not in keep])
json.dump(fin, open(HERE / "final_model.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
print(json.dumps({k_: v for k_, v in fin.items() if k_ != "сетка"}, ensure_ascii=False))
