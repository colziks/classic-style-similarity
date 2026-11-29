"""Baseline (MLE): char n-gram TF-IDF + LogReg. Метрики: accuracy, Recall@3, macro-F1."""
import argparse

import numpy as np
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from stylo.data.dataset import load_chunks


def recall_at_k(proba: np.ndarray, y_true: np.ndarray, classes: np.ndarray, k: int = 3) -> float:
    topk = classes[np.argsort(-proba, axis=1)[:, :k]]
    return float(np.mean([y in row for y, row in zip(y_true, topk)]))


def main(cfg_path: str):
    cfg = yaml.safe_load(open(cfg_path))
    d = cfg["data"]
    path = f"{d['splits_dir']}/works_split.csv"
    tr = load_chunks(path, "train", d["chunk_sentences"], d["chunk_stride"], d["min_chunk_chars"])
    te = load_chunks(path, "test", d["chunk_sentences"], d["chunk_stride"], d["min_chunk_chars"])
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, max_features=300_000)
    Xtr, Xte = vec.fit_transform(tr.text), vec.transform(te.text)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr, tr.author)
    pred, proba = clf.predict(Xte), clf.predict_proba(Xte)
    print("accuracy :", accuracy_score(te.author, pred))
    print("macro-F1 :", f1_score(te.author, pred, average="macro"))
    print("recall@3 :", recall_at_k(proba, te.author.to_numpy(), clf.classes_, cfg["inference"]["top_k"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    main(ap.parse_args().config)
