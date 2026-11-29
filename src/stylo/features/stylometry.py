"""Интерпретируемые стилометрические признаки (DA)."""
import re
from collections import Counter

import numpy as np

from stylo.data.text import split_sentences

PUNCT = list(",.;:!?—–-«»()…\"")
_WORD_RE = re.compile(r"[а-яёА-ЯЁ]+(?:-[а-яёА-ЯЁ]+)*")


def tokenize(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text)]


def ttr(tokens: list[str], window: int = 1000) -> float:
    """Длинно-устойчивый TTR: среднее по окнам фиксированной длины (MATTR)."""
    if len(tokens) < window:
        return len(set(tokens)) / max(len(tokens), 1)
    vals = [len(set(tokens[i:i + window])) / window for i in range(0, len(tokens) - window, window // 2)]
    return float(np.mean(vals))


def basic_features(text: str) -> dict[str, float]:
    sents = split_sentences(text)
    toks = tokenize(text)
    sent_len = [len(tokenize(s)) for s in sents] or [0]
    n_chars = max(len(text), 1)
    feats = {
        "ttr": ttr(toks),
        "avg_sent_len": float(np.mean(sent_len)),
        "std_sent_len": float(np.std(sent_len)),
        "avg_word_len": float(np.mean([len(t) for t in toks])) if toks else 0.0,
    }
    for p in PUNCT:
        feats[f"punct_{p}"] = text.count(p) / n_chars * 1000  # на 1000 символов
    return feats


def ngram_counts(tokens: list[str], n: int = 2) -> Counter:
    return Counter(zip(*[tokens[i:] for i in range(n)]))

# TODO (DA): частеречный профиль через Natasha/pymorphy -> pos_profile(text)
