import json
import os
from pathlib import Path
import logging

logger = logging.getLogger("ts_forecast")

CACHE_DIR = Path("hyperparam_cache")
CACHE_DIR.mkdir(exist_ok=True)


def get_cache_path(group: str, model_name: str) -> Path:
    return CACHE_DIR / f"{group}_{model_name}.json"


def save_best_params(group: str, model_name: str, best_params: dict):
    path = get_cache_path(group, model_name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2)
    logger.info(f"Сохранены параметры для {group}/{model_name} в {path}")


def load_best_params(group: str, model_name: str) -> dict | None:
    path = get_cache_path(group, model_name)
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None
