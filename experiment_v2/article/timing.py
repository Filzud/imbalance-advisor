"""Табл. 5: время выбора способа на одном ядре. Запуск из корня: python article/timing.py
Перебор: шесть стратегий, дерево решений, стратифицированная проверка (5 блоков и 5x5, как при разметке).
Инструмент: расчёт мета-признаков + прогноз итоговой модели (article/final_model.joblib).
Объяснение: перестановочный SHAP для одного набора, фон - матрица мета-признаков корпуса. Считается отдельно.
Один процесс, один поток, пониженный приоритет."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = "1"
import ctypes, json, sys, pathlib, time, warnings, platform, subprocess
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
import config, nested_v2 as n
from src.labeling import build_pipeline
from src.meta_features import extract_meta_features
from src import interpretation as I
warnings.simplefilter("ignore")
ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
HERE = pathlib.Path(__file__).parent
B = joblib.load(HERE / "final_model.joblib"); names = B["feature_names"]
c = pd.read_csv(config.DATA_DIR / "corpus.csv").set_index("did")
Xc = pd.read_csv(config.DATA_DIR / "meta_features_v2.csv").set_index("did").replace([np.inf, -np.inf], np.nan)
bg = Xc[names].fillna(B["median"]).fillna(0.).clip(-1e30, 1e30)

def search(X, y, rep):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=rep, random_state=config.RANDOM_SEED); t = time.perf_counter()
    for m in config.BALANCING_METHODS:
        cross_validate(build_pipeline(m, y, 5), X.to_numpy(), y.to_numpy(), cv=cv, scoring={"pr": "average_precision", "f1": "f1"}, error_score=np.nan)
    return time.perf_counter() - t
def tool(X, y):
    t = time.perf_counter(); v = extract_meta_features(X, y).replace([np.inf, -np.inf], np.nan)
    x = v.reindex(names).fillna(B["median"]).fillna(0.).clip(-1e30, 1e30); p = B["model"].predict_proba(x.to_numpy().reshape(1, -1))[0]
    return time.perf_counter() - t, x, B["classes"][int(np.argmax(p))]
def explain(x):
    t = time.perf_counter(); np.random.seed(config.RANDOM_SEED); I.build_explainer(B["model"], bg)(x.to_frame().T); return time.perf_counter() - t
cpu = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True).stdout.strip()
res = dict(процессор=cpu, python=platform.python_version(), потоков=1, наборы=[])
for did in (820, 37, 44, 179):
    df = pd.read_csv(config.PROCESSED_DIR / f"{did}.csv"); X, y = df.drop(columns="target"), df["target"]
    k = 3 if len(X) < 10000 else 1
    s5 = [search(X, y, 1) for _ in range(3)]; s25 = [search(X, y, 5) for _ in range(k)]
    tt = [tool(X, y) for _ in range(3)]; ex = [explain(tt[0][1]) for _ in range(3)]
    r = dict(did=did, name=c.name[did], объектов=len(X), признаков=X.shape[1], перебор_5=float(np.median(s5)), перебор_5x5=float(np.median(s25)),
             инструмент=float(np.median([a[0] for a in tt])), объяснение=float(np.median(ex)), рекомендация=tt[0][2], все=dict(s5=s5, s25=s25, tool=[a[0] for a in tt], ex=ex))
    res["наборы"].append(r); print(r, flush=True)
    json.dump(res, open(HERE / "timing.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
