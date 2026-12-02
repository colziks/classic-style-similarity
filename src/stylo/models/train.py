"""Обучение RuBERT с SupCon/Triplet (MLE).

Каждую эпоху: train -> центроиды авторов (подвыборка train) -> метрики на val ->
строка в лог (CSV). Лучший по val macro-F1 чекпоинт сохраняется вместе с центроидами.
"""
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from stylo.config import load_config
from stylo.data.dataset import check_chunks, load_chunks
from stylo.eval import cosine_scores, evaluate
from .encoder import StyleEncoder
from .losses import batch_hard_triplet_loss, supcon_loss


def class_balanced_batches(df, authors, batch_size, rng):
    """Батчи с несколькими примерами от каждого автора (иначе у SupCon нет позитивов)."""
    per_author = {a: df.index[df.author == a].tolist() for a in authors}
    k = max(batch_size // len(authors), 2)
    for _ in range(max(len(df) // (k * len(authors)), 1)):
        idx = []
        for a in authors:
            idx += rng.choices(per_author[a], k=k)
        yield idx


@torch.no_grad()
def embed(model, texts, bs=32) -> np.ndarray:
    model.eval()
    out = [F.normalize(model(texts[i:i + bs]), dim=1).cpu() for i in range(0, len(texts), bs)]
    return torch.cat(out).numpy()


def author_centroids(model, df, authors, max_per_author, bs, seed) -> np.ndarray:
    sub = pd.concat([g.sample(min(len(g), max_per_author), random_state=seed)
                     for _, g in df.groupby("author")])
    emb = embed(model, sub.text.tolist(), bs)
    C = np.stack([emb[(sub.author == a).to_numpy()].mean(0) for a in authors])
    return C / np.linalg.norm(C, axis=1, keepdims=True)


def main(cfg_path):
    cfg = load_config(cfg_path)
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    d, m, t, ev = cfg["data"], cfg["model"], cfg["train"], cfg["eval"]
    device = t["device"] if t["device"] != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    path = f"{d['splits_dir']}/works_split.csv"
    args = (d["chunk_sentences"], d["chunk_stride"], d["min_chunk_chars"])
    tr, va = load_chunks(path, "train", *args), load_chunks(path, "val", *args)
    check_chunks(tr, va, "val")
    authors = sorted(tr.author.unique()); a2i = {a: i for i, a in enumerate(authors)}
    print(f"device={device} | train={len(tr)} val={len(va)} чанков | авторов={len(authors)}")

    model = StyleEncoder(m["encoder"], m["proj_dim"], m["max_len"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"])
    rng = random.Random(cfg["seed"])
    loss_fn = (lambda f, y: supcon_loss(f, y, cfg["loss"]["temperature"])) \
        if cfg["loss"]["name"] == "supcon" else batch_hard_triplet_loss

    report = Path(cfg.get("report_dir", "reports")); report.mkdir(parents=True, exist_ok=True)
    ckpt = Path("checkpoints"); ckpt.mkdir(exist_ok=True)
    log, best = [], -1.0
    for ep in range(t["epochs"]):
        model.train(); losses = []
        for idx in tqdm(list(class_balanced_batches(tr, authors, t["batch_size"], rng)), desc=f"epoch {ep}"):
            batch = tr.loc[idx]
            y = torch.tensor([a2i[a] for a in batch.author], device=device)
            loss = loss_fn(model(batch.text.tolist()), y)
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())

        C = author_centroids(model, tr, authors, ev["centroid_max_per_author"], ev["batch_size"], cfg["seed"])
        row = {"epoch": ep, "train_loss": float(np.mean(losses))}
        if len(va):
            scores = cosine_scores(embed(model, va.text.tolist(), ev["batch_size"]), C)
            res = evaluate(scores, va.author.to_numpy(), va.work_id.to_numpy(), authors, cfg["inference"]["top_k"])
            for lvl, mm in res.items():
                row.update({f"val_{lvl}_{k}": v for k, v in mm.items() if k != "n"})
        log.append(row); pd.DataFrame(log).to_csv(report / "train_log.csv", index=False)
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})

        score = row.get("val_chunk_macro_f1", -row["train_loss"])  # без val — по лоссу
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "authors": authors, "cfg": cfg,
                        "centroids": {a: torch.tensor(C[i]) for i, a in enumerate(authors)}},
                       ckpt / "supcon.pt")
            print(f"  ✔ лучший чекпоинт (epoch {ep})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    main(ap.parse_args().config)
