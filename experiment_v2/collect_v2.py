"""Сбор расширенного корпуса. Можно прервать и запустить снова: скачанное не повторяется."""
import json, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import ctypes
import pandas as pd
import config
config.MANIFEST_PATH = config.DATA_DIR / "manifest_all.csv"
from src import data_collection as dc
from src.utils import configure_network
import openml

MAX_FEATURES, MIN_MINORITY = 2000, 20
LOG = config.DATA_DIR / "collect_log.jsonl"

def candidates():
    rows = []
    for x in json.loads((config.DATA_DIR / "openml_listing_2026-12-25.json").read_text())["data"]["dataset"]:
        q = {k["name"]: float(k["value"]) for k in x["quality"] if k["value"] not in ("", None)}
        try:
            n, p = q["NumberOfInstances"], q["NumberOfFeatures"] - 1
            lo, hi = q["MinorityClassSize"], q["MajorityClassSize"]
        except KeyError:
            continue
        if lo < MIN_MINORITY or p < 1 or p > MAX_FEATURES or not 200 <= n <= 50000 or hi / lo < 1.5:
            continue
        if q.get("NumberOfMissingValues", 0) / (n * p) > 0.3:
            continue
        rows.append((int(x["did"]), x["name"], n * p))
    df = pd.DataFrame(rows, columns=["did", "name", "cells"]).sort_values("did").drop_duplicates("name")
    return df.sort_values("cells")

def main():
    k = ctypes.windll.kernel32; k.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)  # ниже обычного
    configure_network()
    openml.config.set_root_cache_directory(str(config.RAW_DIR))
    done = set()
    if LOG.exists():
        done = {json.loads(s)["did"] for s in LOG.read_text(encoding="utf8").splitlines()}
    c = candidates()
    print("кандидатов", len(c), "уже есть", len(done), flush=True)
    lock = threading.Lock()
    def one(did, name):
        res = dc.download_and_process(int(did))
        rec = {"did": int(did), "name": name, "ok": False}
        if res:
            r, X, y = res
            if int(y.sum()) >= MIN_MINORITY:
                rec.update(ok=True, n_rows=r.n_rows, n_features=r.n_features, ir=r.imbalance_ratio,
                           missing=r.missing_fraction, minority=int(y.sum()))
        with lock, LOG.open("a", encoding="utf8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(lambda t: one(t.did, t.name), [t for t in c.itertuples(index=False) if t.did not in done]))
    L = [json.loads(s) for s in LOG.read_text(encoding="utf8").splitlines()]
    print("готово: прошло", sum(r["ok"] for r in L), "из", len(L), flush=True)

if __name__ == "__main__":
    main()
