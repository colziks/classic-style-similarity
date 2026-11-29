"""Инференс: косинусная близость к центроидам -> проценты; разбор по предложениям."""
import torch
import torch.nn.functional as F

from stylo.data.text import split_sentences


def similarity_to_percent(emb: torch.Tensor, centroids: dict, temp: float = 0.05) -> dict[str, float]:
    """emb: (N, D). Возвращает усреднённые по N проценты по авторам."""
    authors = list(centroids)
    C = torch.stack([centroids[a] for a in authors])
    cos = F.normalize(emb, dim=-1) @ C.T                      # (N, A)
    probs = torch.softmax(cos / temp, dim=-1).mean(0)
    return {a: float(p) * 100 for a, p in zip(authors, probs)}


@torch.no_grad()
def analyze_text(model, centroids: dict, text: str, temp: float = 0.05, context: int = 1):
    """Возвращает (общие проценты, [(предложение, {автор: %})]).

    context — сколько соседних предложений добавлять к каждому, т.к. одно короткое
    предложение даёт шумный вектор.
    """
    model.eval()
    sents = split_sentences(text)
    windows = [" ".join(sents[max(0, i - context): i + context + 1]) for i in range(len(sents))]
    embs = torch.cat([model(windows[i:i + 32]) for i in range(0, len(windows), 32)]).cpu()
    overall = similarity_to_percent(embs, centroids, temp)
    per_sentence = [(s, similarity_to_percent(e[None], centroids, temp)) for s, e in zip(sents, embs)]
    return overall, per_sentence
