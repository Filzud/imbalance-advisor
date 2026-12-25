"""Время построения объяснения при настройках примера из п. 2.5 (перестановочный SHAP, 50 перестановок,
фон 50 наборов, явное зерно). Запуск из корня: python article/timing_explain.py
Модель - итоговая модель инструмента (article/final_model.joblib). Один процесс, один поток, пониженный приоритет.
Для сравнения замеряется и настройка по умолчанию в src/interpretation.build_explainer (max_evals=500, одна перестановка).
Результат: article/timing_explain.json (остальные столбцы табл. 3 остаются из timing.json)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = "1"
import ctypes, json, sys, pathlib, time, warnings, platform
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, joblib, shap
import config
from src.meta_features import extract_meta_features
from src import interpretation as I
warnings.simplefilter("ignore")
ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
HERE = pathlib.Path(__file__).parent
B = joblib.load(HERE / "final_model.joblib"); names = B["feature_names"]
c = pd.read_csv(config.DATA_DIR / "corpus.csv").set_index("did")
Xc = pd.read_csv(config.DATA_DIR / "meta_features_v2.csv").set_index("did").replace([np.inf, -np.inf], np.nan)
bg = Xc[names].fillna(B["median"]).fillna(0.).clip(-1e30, 1e30)
N_PERM = 50; MAX_EVALS = N_PERM * (2 * len(names) + 1)
def explain(x, n_perm):
    t = time.perf_counter()
    if n_perm == 1:
        np.random.seed(config.RANDOM_SEED); I.build_explainer(B["model"], bg)(x.to_frame().T)
    else:
        e = shap.Explainer(B["model"].predict_proba, shap.maskers.Independent(bg, max_samples=config.SHAP_BACKGROUND_MAX), feature_names=list(names), seed=0)
        e(x.to_frame().T, max_evals=MAX_EVALS)
    return time.perf_counter() - t
res = dict(python=platform.python_version(), потоков=1, перестановок=N_PERM, max_evals=MAX_EVALS, фон=config.SHAP_BACKGROUND_MAX, наборы=[])
explain(bg.iloc[0], 1)          # прогрев (первый вызов shap компилирует код)
for did in (820, 37, 44, 179):
    df = pd.read_csv(config.PROCESSED_DIR / f"{did}.csv"); X, y = df.drop(columns="target"), df["target"]
    v = extract_meta_features(X, y).replace([np.inf, -np.inf], np.nan)
    x = v.reindex(names).fillna(B["median"]).fillna(0.).clip(-1e30, 1e30)
    one = [explain(x, 1) for _ in range(3)]; many = [explain(x, N_PERM) for _ in range(2)]
    r = dict(did=did, name=c.name[did], объяснение_1=float(np.median(one)), объяснение=float(np.median(many)), все=dict(one=one, many=many))
    res["наборы"].append(r); print(r, flush=True)
    json.dump(res, open(HERE / "timing_explain.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
