"""Загрузка чанков по готовому сплиту."""
import pandas as pd

from .text import clean_text, make_chunks, split_sentences


def load_chunks(splits_csv: str, split: str, size=8, stride=8, min_chars=200) -> pd.DataFrame:
    works = pd.read_csv(splits_csv)
    works = works[works.split == split]
    rows = []
    for _, w in works.iterrows():
        with open(w.text_path, encoding="utf-8") as f:
            sents = split_sentences(clean_text(f.read()))
        for i, ch in enumerate(make_chunks(sents, size, stride, min_chars)):
            rows.append({"work_id": w.work_id, "author": w.author, "chunk_id": i, "text": ch})
    return pd.DataFrame(rows)


def check_chunks(tr: pd.DataFrame, other: pd.DataFrame, name: str = "val/test") -> None:
    """Печатает чанки по авторам и предупреждает, если автор пропал (напр., из-за min_chars)."""
    print(f"чанков по авторам: train={tr.author.value_counts().to_dict()}, "
          f"{name}={other.author.value_counts().to_dict()}")
    lost = set(tr.author) ^ set(other.author)
    if lost:
        print(f"[warn] авторы есть не во всех сплитах: {sorted(lost)} — проверь min_chunk_chars/размер чанка")
