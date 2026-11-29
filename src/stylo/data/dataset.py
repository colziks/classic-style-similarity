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
