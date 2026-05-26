import json
import logging
from pathlib import Path
from config import WEIGHTS_CACHE_DIR

logger = logging.getLogger("ts_forecast")


def get_weights_path(group: str, model_name: str, ext: str = "pt") -> Path:
    return WEIGHTS_CACHE_DIR / f"{group}_{model_name}.{ext}"


def get_meta_path(group: str, model_name: str) -> Path:
    return WEIGHTS_CACHE_DIR / f"{group}_{model_name}.json"


def save_weights(group: str, model_name: str, model, train_time_sec: float = None):
    if not hasattr(model, "save"):
        logger.warning(f"Model {model_name} does not support save()")
        return
    path = get_weights_path(group, model_name)
    model.save(str(path))
    logger.info(f"[CACHE] Weights {group}/{model_name} saved to {path}")

    if train_time_sec is not None:
        meta = {"train_time_sec": round(train_time_sec, 2)}
        meta_path = get_meta_path(group, model_name)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        logger.info(f"[CACHE] Meta {group}/{model_name} saved: {meta}")


def load_weights(group: str, model_name: str, model) -> tuple[bool, float | None]:
    if not hasattr(model, "load"):
        return False, None
    path = get_weights_path(group, model_name)
    if path.exists():
        model.load(str(path))
        logger.info(f"[CACHE] Weights {group}/{model_name} loaded from {path}")

        cached_train_time = None
        meta_path = get_meta_path(group, model_name)
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            cached_train_time = meta.get("train_time_sec")

        return True, cached_train_time
    return False, None