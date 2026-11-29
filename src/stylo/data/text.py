"""Очистка текста и разбиение на предложения/чанки."""
import re

_SENT_RE = re.compile(r"(?<=[.!?…])\s+(?=[«\"\-—–]?[А-ЯЁA-Z])")


def clean_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    """Простой regex-сплиттер; для финала можно заменить на Natasha/razdel."""
    text = re.sub(r"\s*\n\s*", " ", text)
    return [s.strip() for s in _SENT_RE.split(text) if s.strip()]


def make_chunks(sentences: list[str], size: int = 8, stride: int = 8,
                min_chars: int = 200) -> list[str]:
    chunks = []
    for i in range(0, max(len(sentences) - size + 1, 1), stride):
        c = " ".join(sentences[i:i + size])
        if len(c) >= min_chars:
            chunks.append(c)
    return chunks
