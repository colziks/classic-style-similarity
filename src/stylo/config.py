"""Загрузка конфига. Явный utf-8 важен на Windows (по умолчанию там cp1251)."""
import yaml


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
