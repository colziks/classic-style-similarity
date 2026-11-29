"""RuBERT-энкодер + проекционная голова (mean pooling)."""
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class StyleEncoder(nn.Module):
    def __init__(self, name="DeepPavlov/rubert-base-cased", proj_dim=128, max_len=256):
        super().__init__()
        self.tok = AutoTokenizer.from_pretrained(name)
        self.bert = AutoModel.from_pretrained(name)
        self.proj = nn.Sequential(nn.Linear(self.bert.config.hidden_size, 512), nn.ReLU(),
                                  nn.Linear(512, proj_dim))
        self.max_len = max_len

    def forward(self, texts: list[str]) -> torch.Tensor:
        enc = self.tok(texts, padding=True, truncation=True, max_length=self.max_len,
                       return_tensors="pt").to(self.bert.device)
        out = self.bert(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1)
        pooled = (out * mask).sum(1) / mask.sum(1)
        return self.proj(pooled)
