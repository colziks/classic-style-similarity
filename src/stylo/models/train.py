"""Обучение RuBERT с SupCon/Triplet (MLE). Сохраняет чекпоинт и центроиды авторов (train)."""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm

from stylo.data.dataset import load_chunks
from .encoder import StyleEncoder
from .losses import batch_hard_triplet_loss, supcon_loss


def class_balanced_batches(df, authors, batch_size, rng):
    """Батчи с несколькими примерами от каждого автора (иначе у SupCon нет позитивов)."""
    per_author = {a: df.index[df.author == a].tolist() for a in authors}
    k = max(batch_size // len(authors), 2)
    steps = len(df) // batch_size
    for _ in range(steps):
        idx = []
        for a in authors:
            idx += rng.choices(per_author[a], k=k)
        yield idx


@torch.no_grad()
def compute_centroids(model, df, authors, bs=32):
    model.eval()
    embs = []
    for i in range(0, len(df), bs):
        embs.append(torch.nn.functional.normalize(model(df.text.iloc[i:i + bs].tolist()), dim=1).cpu())
    embs = torch.cat(embs)
    labels = df.author.to_numpy()
    return {a: torch.nn.functional.normalize(embs[labels == a].mean(0), dim=0) for a in authors}


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    d, m, t = cfg["data"], cfg["model"], cfg["train"]
    device = "cuda" if t["device"] == "auto" and torch.cuda.is_available() else \
        ("cpu" if t["device"] == "auto" else t["device"])
    path = f"{d['splits_dir']}/works_split.csv"
    tr = load_chunks(path, "train", d["chunk_sentences"], d["chunk_stride"], d["min_chunk_chars"])
    authors = sorted(tr.author.unique()); a2i = {a: i for i, a in enumerate(authors)}

    model = StyleEncoder(m["encoder"], m["proj_dim"], m["max_len"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"])
    rng = random.Random(cfg["seed"])
    loss_fn = (lambda f, y: supcon_loss(f, y, cfg["loss"]["temperature"])) \
        if cfg["loss"]["name"] == "supcon" else batch_hard_triplet_loss

    for ep in range(t["epochs"]):
        model.train(); losses = []
        for idx in tqdm(class_balanced_batches(tr, authors, t["batch_size"], rng), desc=f"epoch {ep}"):
            batch = tr.loc[idx]
            y = torch.tensor([a2i[a] for a in batch.author], device=device)
            loss = loss_fn(model(batch.text.tolist()), y)
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
        print(f"epoch {ep}: loss={np.mean(losses):.4f}")

    out = Path("checkpoints"); out.mkdir(exist_ok=True)
    torch.save({"model": model.state_dict(), "authors": authors, "cfg": cfg,
                "centroids": compute_centroids(model, tr, authors)}, out / "supcon.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    main(ap.parse_args().config)
