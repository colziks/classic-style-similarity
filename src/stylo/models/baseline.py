"""Baseline (MLE): char n-gram TF-IDF + LogReg. Метрики: accuracy, macro-F1, Recall@3."""
import argparse
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from stylo.config import load_config
from stylo.data.dataset import check_chunks, load_chunks
from stylo.eval import evaluate


def run_baseline(cfg: dict) -> dict:
    d = cfg["data"]
    path = f"{d['splits_dir']}/works_split.csv"
    args = (d["chunk_sentences"], d["chunk_stride"], d["min_chunk_chars"])
    tr, te = load_chunks(path, "train", *args), load_chunks(path, "test", *args)
    check_chunks(tr, te, "test")
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, max_features=300_000)
    Xtr, Xte = vec.fit_transform(tr.text), vec.transform(te.text)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr, tr.author)
    return evaluate(clf.predict_proba(Xte), te.author.to_numpy(), te.work_id.to_numpy(),
                    clf.classes_, cfg["inference"]["top_k"])


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    res = run_baseline(cfg)
    for level, m in res.items():
        print(level, {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()})
    out = Path(cfg.get("report_dir", "reports")); out.mkdir(parents=True, exist_ok=True)
    (out / "metrics_baseline.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    main(ap.parse_args().config)
