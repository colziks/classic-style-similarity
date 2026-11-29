"""Сплит ПО ПРОИЗВЕДЕНИЯМ (не по чанкам) — чтобы не было утечки данных.

Для каждого автора произведения распределяются по train/val/test.
Чанки потом нарезаются внутри уже определённого сплита.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def split_by_work(meta: pd.DataFrame, val_frac=0.15, test_frac=0.15, seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    meta = meta.copy()
    meta["split"] = "train"
    for author, g in meta.groupby("author"):
        ids = g["work_id"].to_numpy().copy()
        rng.shuffle(ids)
        n = len(ids)
        if n < 3:
            print(f"[warn] у автора {author} всего {n} произведений — сплит неполный")
        n_test = max(1, round(n * test_frac)) if n >= 3 else 0
        n_val = max(1, round(n * val_frac)) if n >= 3 else 0
        meta.loc[meta.work_id.isin(ids[:n_test]), "split"] = "test"
        meta.loc[meta.work_id.isin(ids[n_test:n_test + n_val]), "split"] = "val"
    return meta


def assert_no_leakage(meta: pd.DataFrame) -> None:
    per_work = meta.groupby("work_id")["split"].nunique()
    assert (per_work == 1).all(), "Одно произведение попало в несколько сплитов!"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/metadata.csv")
    ap.add_argument("--out", default="data/splits")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    meta = pd.read_csv(a.meta, comment="#")
    res = split_by_work(meta, seed=a.seed)
    assert_no_leakage(res)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    res.to_csv(Path(a.out) / "works_split.csv", index=False)
    print(res.groupby(["author", "split"]).size().unstack(fill_value=0))
