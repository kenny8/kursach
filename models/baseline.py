import numpy as np
import pandas as pd
from .base import BaseModel
from .validation import validate_horizon
import logging

logger = logging.getLogger("ts_forecast")


class BaselineModel(BaseModel):
    def __init__(self):
        super().__init__("baseline")
        self._last_value = None

    def fit(self, train_data, **kwargs):
        y = train_data["y"].values if isinstance(train_data, pd.DataFrame) else train_data
        self._last_value = y[-1] if len(y) > 0 else 0.0
        self.is_fitted = True
        logger.info(f"Baseline обучен: last_value={self._last_value}")

    def predict(self, horizon: int):
        validate_horizon(horizon)
        if self._last_value is None:
            raise RuntimeError("Baseline не обучен")
        return np.full(horizon, self._last_value)
