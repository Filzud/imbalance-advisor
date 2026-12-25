"""Разметка (5x5) и мета-признаки. Каждый набор сохраняется отдельно, расчёт можно прерывать."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import ctypes, json, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import config

OUT = config.DATA_DIR / "per_dataset"
WORKERS = 4

def low_priority():
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
    warnings.simplefilter("ignore")

def one(did, task):
    from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
    from src.labeling import build_pipeline
    from src.meta_features import extract_meta_features
    warnings.simplefilter("ignore")
    t = time.time()
    df = pd.read_csv(config.PROCESSED_DIR / f"{did}.csv")
    X, y = df.drop(columns="target"), df["target"]
    path = OUT / f"{did}_{task}.csv"
    if task == "meta":
        res = extract_meta_features(X, y).rename("value").rename_axis("feature").reset_index()
    else:
        cv, parts = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=config.RANDOM_SEED), []
        for m in config.BALANCING_METHODS:
            try:
                s = cross_validate(build_pipeline(m, y, 5), X.to_numpy(), y.to_numpy(), cv=cv,
                                   scoring={"pr": "average_precision", "f1": "f1"}, error_score=np.nan)
                pr, f1 = s["test_pr"], s["test_f1"]
            except ValueError:  # способ не сработал ни в одном блоке
                pr = f1 = np.full(25, np.nan)
            parts.append(pd.DataFrame({"method": m, "repeat": np.repeat(range(5), 5), "fold": list(range(5)) * 5, "pr_auc": pr, "f1": f1}))
        res = pd.concat(parts)
    tmp = path.with_suffix(".tmp"); res.to_csv(tmp, index=False); tmp.replace(path)
    return did, task, time.time() - t

def main(ids):
    low_priority(); OUT.mkdir(exist_ok=True)
    jobs = [(d, t) for d in ids for t in ("label", "meta") if not (OUT / f"{d}_{t}.csv").exists()]
    print("осталось заданий", len(jobs), flush=True)
    with ProcessPoolExecutor(WORKERS, initializer=low_priority) as ex:
        fs = {ex.submit(one, *j): j for j in jobs}
        for i, f in enumerate(as_completed(fs), 1):
            try:
                d, t, s = f.result(); print(f"{i}/{len(jobs)} {d} {t} {s:.0f}с", flush=True)
            except Exception as e:
                print(f"{i}/{len(jobs)} ОШИБКА {fs[f]}: {str(e)[:200]}", flush=True)

if __name__ == "__main__":
    ids = [int(a) for a in sys.argv[1:]] or pd.read_csv(config.DATA_DIR / "corpus.csv").did.tolist()
    main(ids)
