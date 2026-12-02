# stylo-ru — на какого русского классика похож текст?

Учебный NLP-проект (команда 2 чел.: Data Analyst + ML Engineer).
RuBERT + Supervised Contrastive Learning → косинусная близость к центроидам авторов →
проценты сходства, разбор по предложениям (heatmap), интерпретируемые маркеры (log-odds, SHAP).

## Быстрый старт
```bash
python -m venv .venv && source .venv/bin/activate
make install
# 1. положить тексты в data/raw/, заполнить data/metadata.csv
make split        # сплит по произведениям
make baseline     # TF-IDF + LogReg
make train        # RuBERT + SupCon
make demo         # Streamlit
make test

# отладка пайплайна без реального корпуса (синтетика, метрики ничего не значат)
make toy          # генерация + сплит + baseline
make toy-train    # RuBERT + SupCon на синтетике
```
На Windows без `make` запускайте команды из `Makefile` напрямую (`python -m stylo...`).

## Структура
```
configs/        гиперпараметры (default.yaml)
data/           raw/ interim/ processed/ splits/ + metadata.csv
notebooks/      EDA, анализ ошибок
src/stylo/
  data/         очистка, чанки, сплит по произведениям
  features/     стилометрия (TTR, пунктуация, длины), log-odds
  models/       baseline, encoder, losses (SupCon/Triplet), train
  inference/    проценты сходства, разбор по предложениям
  interpret/    SHAP
  viz/          UMAP
app/            Streamlit-демо
tests/          pytest
docs/           roadmap.md
```
Подробный план и роли — в [docs/roadmap.md](docs/roadmap.md).
