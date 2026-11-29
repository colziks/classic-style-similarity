"""Log-odds ratio с информативным Дирихле-приором (Monroe et al., 2008).

Для каждого автора сравниваем частоты слов с остальным корпусом.
z-score > 0 -> слово характерно для автора; < 0 -> избегается автором.
"""
from collections import Counter

import numpy as np
import pandas as pd


def log_odds_dirichlet(counts_a: Counter, counts_bg: Counter, alpha0: float = 1000.0) -> pd.DataFrame:
    vocab = set(counts_a) | set(counts_bg)
    n_a, n_b = sum(counts_a.values()), sum(counts_bg.values())
    total = n_a + n_b
    rows = []
    for w in vocab:
        ya, yb = counts_a.get(w, 0), counts_bg.get(w, 0)
        aw = alpha0 * (ya + yb) / total  # приор пропорционален общей частоте
        la = np.log((ya + aw) / (n_a + alpha0 - ya - aw))
        lb = np.log((yb + aw) / (n_b + alpha0 - yb - aw))
        delta = la - lb
        var = 1 / (ya + aw) + 1 / (yb + aw)
        rows.append((w, ya, yb, delta, delta / np.sqrt(var)))
    df = pd.DataFrame(rows, columns=["token", "count_author", "count_rest", "log_odds", "z"])
    return df.sort_values("z", ascending=False).reset_index(drop=True)
