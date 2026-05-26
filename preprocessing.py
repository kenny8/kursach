import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from config import TRAIN_RATIO
import logging

logger = logging.getLogger("ts_forecast")


class TimeSeriesScaler:
    def __init__(self, method: str = "minmax"):
        if method == "minmax":
            self.y_scaler = MinMaxScaler()
            self.x_scaler = MinMaxScaler()
        else:
            self.y_scaler = StandardScaler()
            self.x_scaler = StandardScaler()
        self.fitted = False

    def fit_transform(self, df: pd.DataFrame):
        df = df.copy()
        self.y_scaler.fit(df[["y"]])
        df["y"] = self.y_scaler.transform(df[["y"]]).ravel()

        x_cols = [c for c in df.columns if c.startswith("x")]
        if x_cols:
            self.x_scaler.fit(df[x_cols])
            df[x_cols] = self.x_scaler.transform(df[x_cols])
        else:
            self.x_scaler = None

        self.fitted = True
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted:
            raise RuntimeError("Scaler не обучен. Вызовите fit_transform().")
        df = df.copy()
        df["y"] = self.y_scaler.transform(df[["y"]]).ravel()
        x_cols = [c for c in df.columns if c.startswith("x")]
        if x_cols and self.x_scaler is not None:
            df[x_cols] = self.x_scaler.transform(df[x_cols])
        return df

    def inverse_transform_y(self, values: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("Scaler не обучен.")
        return self.y_scaler.inverse_transform(values.reshape(-1, 1)).ravel()


def split_train_test(df: pd.DataFrame, train_ratio: float = TRAIN_RATIO) -> tuple:
    n = len(df)
    split_idx = int(n * train_ratio)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    logger.info(f"Разделение: train={len(train_df)} ({train_ratio:.0%}), test={len(test_df)} ({1-train_ratio:.0%})")
    return train_df, test_df

def split_train_val_test(df: pd.DataFrame, train_ratio: float, val_ratio: float, test_ratio: float) -> tuple:
    """Тройной сплит: train/val/test"""
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()
    
    logger.info(f"Тройное разделение: train={len(train_df)} ({train_ratio:.0%}), "
                f"val={len(val_df)} ({val_ratio:.0%}), test={len(test_df)} ({test_ratio:.0%})")
    return train_df, val_df, test_df