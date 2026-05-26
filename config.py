import os
from pathlib import Path

BASE_DIR = Path(__file__).parent.resolve()
DATA_DIR = BASE_DIR / "datasets"
REPORTS_DIR = BASE_DIR / "reports"

GROUP_PATHS = {
    "group_a": DATA_DIR / "groub_a" / "groub_a.csv",
    "group_b": DATA_DIR / "groub_b" / "groub_b.csv",
    "group_c": DATA_DIR / "groub_c" / "groub_c.csv",
}

GROUP_FREQUENCIES = {
    "group_a": "30min",
    "group_b": "D",
    "group_c": "D",
}

GROUP_LABELS = {
    "group_a": "Погода (Воронеж, 30min)",
    "group_b": "Энергопотребление (PJME, дневное)",
    "group_c": "Доходность USD/RUB (дневная)",
}

VAL_RATIO = 0.05   # 5% для всех моделей
TEST_RATIO = 0.25
TRAIN_RATIO = 0.70

RANDOM_SEED = 42

MODEL_NAMES = [
    "baseline",
    "arima",
    "lstm",
    "deepar",
    "nbeats",
    "nhits",
    "tft",
    "tide",
    "tcn",
]


def ensure_reports_dirs():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    for group in GROUP_PATHS:
        (REPORTS_DIR / group).mkdir(parents=True, exist_ok=True)

# === Кэширование весов моделей ===
CACHE_GLOBAL_ENABLED = True               # глобальный выключатель
WEIGHTS_CACHE_DIR = BASE_DIR / "model_weights"

# Настройки для каждой модели (cache_weights – сохранять/загружать веса)
MODEL_CACHE_CONFIG = {
    "baseline": {"cache_weights": False, "force_retrain": False},
    "arima":    {"cache_weights": False, "force_retrain": False},
    "lstm":     {"cache_weights": True,  "force_retrain": False},
    "deepar":   {"cache_weights": True,  "force_retrain": False},
    "nbeats":   {"cache_weights": True,  "force_retrain": False},
    "nhits":    {"cache_weights": True,  "force_retrain": False},
    "tft":      {"cache_weights": True,  "force_retrain": False},
    "tide":     {"cache_weights": True,  "force_retrain": False},
    "tcn":      {"cache_weights": True,  "force_retrain": False},
}

def ensure_cache_dirs():
    WEIGHTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ===== Размеры данных (честное сравнение) =====
MAX_TRAIN_POINTS = 50000  # все модели используют не более 50000 последних точек для обучения

# ===== Анализ деградации качества по горизонту =====
HORIZON_ANALYSIS_ENABLED = True
HORIZON_ANALYSIS_STEP = 10

# ===== Диапазоны горизонтов для ранжирования =====
HORIZON_ZONES = {
    "short": (1, 50),
    "medium": (51, 200),
    "long": (201, None),
}
