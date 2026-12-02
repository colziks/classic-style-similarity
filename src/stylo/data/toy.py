"""Синтетический мини-корпус ТОЛЬКО для отладки пайплайна (метрики на нём ничего не значат).

У каждого «автора» свой набор редких слов, длина предложений и пунктуация.
"""
import argparse
import random
from pathlib import Path

import pandas as pd

COMMON = ("и в не на он она это что как но они был была быть всё его её весь так уже только когда "
          "тогда человек дом день время рука глаз слово голова дорога вечер утро ночь дело").split()

STYLES = {
    "authorA": {"name": "Автор А", "rare": "сей оный дабы поелику сударь батюшка матушка ибо дескать".split(),
                "len": (18, 30), "inner": [", ", "; "], "end": [".", "."]},
    "authorB": {"name": "Автор Б", "rare": "вдруг резко мигом тотчас пустяк чёрт нервно шёпотом".split(),
                "len": (4, 9), "inner": [" — ", ", "], "end": ["!", ".", "?"]},
    "authorC": {"name": "Автор В", "rare": "степь роща туман лазурь тишина просторы дали зыбь".split(),
                "len": (10, 16), "inner": [", ", ": "], "end": [".", "…"]},
}


def _sentence(st: dict, rng: random.Random) -> str:
    n = rng.randint(*st["len"])
    words = [rng.choice(st["rare"]) if rng.random() < 0.3 else rng.choice(COMMON) for _ in range(n)]
    out = words[0][0].upper() + words[0][1:]
    for w in words[1:]:
        out += (rng.choice(st["inner"]) if rng.random() < 0.15 else " ") + w
    return out + rng.choice(st["end"])


def generate_toy_corpus(out_dir, n_works: int = 6, n_sents: int = 80, seed: int = 42) -> pd.DataFrame:
    rng, out, rows = random.Random(seed), Path(out_dir), []
    for key, st in STYLES.items():
        (out / "raw" / key).mkdir(parents=True, exist_ok=True)
        for i in range(n_works):
            wid = f"{key}_{i:03d}"
            p = out / "raw" / key / f"{wid}.txt"
            p.write_text(" ".join(_sentence(st, rng) for _ in range(n_sents)), encoding="utf-8")
            rows.append({"work_id": wid, "author": st["name"], "title": f"Toy {i}",
                         "year": 1850 + i, "text_path": p.as_posix()})
    meta = pd.DataFrame(rows)
    meta.to_csv(out / "metadata.csv", index=False)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/toy")
    a = ap.parse_args()
    print(generate_toy_corpus(a.out).groupby("author").size())
