"""Общие метрики для baseline и контрастивной модели (MLE).

Считаем на двух уровнях:
  chunk — каждый чанк отдельно;
  work  — оценки чанков усредняются по произведению (ближе к реальному сценарию).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def recall_at_k(scores: np.ndarray, y_true, classes, k: int = 3) -> float:
    classes = np.asarray(classes)
    k = min(k, len(classes))
    topk = classes[np.argsort(-scores, axis=1)[:, :k]]
    return float(np.mean([y in row for y, row in zip(y_true, topk)]))


def compute_metrics(scores: np.ndarray, y_true, classes, k: int = 3) -> dict:
    classes, y_true = np.asarray(classes), np.asarray(y_true)
    pred = classes[scores.argmax(1)]
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro")),
        f"recall@{k}": recall_at_k(scores, y_true, classes, k),
        "n": int(len(y_true)),
    }


def aggregate_by_work(scores: np.ndarray, y_true, work_ids):
    df = pd.DataFrame(scores)
    cols = list(df.columns)
    df["_work"], df["_y"] = np.asarray(work_ids), np.asarray(y_true)
    g = df.groupby("_work")
    return g[cols].mean().to_numpy(), g["_y"].first().to_numpy()


def evaluate(scores: np.ndarray, y_true, work_ids, classes, k: int = 3) -> dict:
    ws, wy = aggregate_by_work(scores, y_true, work_ids)
    return {"chunk": compute_metrics(scores, y_true, classes, k),
            "work": compute_metrics(ws, wy, classes, k)}


def cosine_scores(emb: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    e = emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-12)
    c = centroids / np.linalg.norm(centroids, axis=1, keepdims=True).clip(1e-12)
    return e @ c.T
