import pandas as pd
from pathlib import Path
from config import GROUP_PATHS, GROUP_FREQUENCIES
import logging

logger = logging.getLogger("ts_forecast")


def load_group(group: str) -> pd.DataFrame:
    path = GROUP_PATHS.get(group)
    if path is None or not path.exists():
        raise FileNotFoundError(f"Файл для {group} не найден: {path}")

    df = pd.read_csv(path)
    df["ds"] = pd.to_datetime(df["ds"])
    df = df.sort_values("ds").reset_index(drop=True)

    if "y" not in df.columns:
        raise ValueError(f"В файле {path} отсутствует колонка 'y'")

    freq = GROUP_FREQUENCIES.get(group)
    if freq:
        expected_index = pd.date_range(start=df["ds"].min(), end=df["ds"].max(), freq=freq)
        missing = expected_index.difference(df["ds"])
        if len(missing) > 0:
            logger.warning(f"[{group}] Обнаружены пропуски: {len(missing)} точек. Заполняем NaN.")
        df = df.set_index("ds").reindex(expected_index).reset_index()
        df = df.rename(columns={"index": "ds"})

    df = df.ffill().bfill()
    logger.info(f"[{group}] Загружено {len(df)} записей, частота={freq}")
    return df
