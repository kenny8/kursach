import numpy as np
import pandas as pd
import warnings
import time
from .base import BaseModel
from .validation import validate_horizon
from statsmodels.tsa.arima.model import ARIMA as StatsARIMA

import logging

logger = logging.getLogger("ts_forecast")


class ArimaModel(BaseModel):
    def __init__(self):
        super().__init__("arima")
        self.model = None
        self.result = None
        self._y = None
        self._seasonal = False
        self._m = 1

    def fit(self, train_data, **kwargs):
        y = train_data["y"].values if isinstance(train_data, pd.DataFrame) else train_data
        self._y = y
        self._seasonal = kwargs.get("seasonal", False)
        self._m = kwargs.get("seasonal_period", 1)

        order = kwargs.get("order", (1, 1, 1))
        seasonal_order = kwargs.get("seasonal_order", None)

        logger.info(f"[ARIMA fit start] order={order}, seasonal={self._seasonal}, seasonal_order={seasonal_order}, len(train)={len(y)}")
        t0 = time.time()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self._seasonal and self._m > 1 and seasonal_order is not None:
                self.model = StatsARIMA(y, order=order, seasonal_order=seasonal_order)
                self.params["seasonal_order"] = seasonal_order
            else:
                self.model = StatsARIMA(y, order=order)

            self.result = self.model.fit()
            self.params["order"] = order
            self.is_fitted = True

        elapsed = time.time() - t0
        logger.info(f"[ARIMA fit done] order={order}, season_len={getattr(self.result, 'params', 'n/a')}, elapsed={elapsed:.2f}s, aic={self.result.aic:.2f}")

    def predict(self, horizon: int):
        validate_horizon(horizon)
        if self.result is None:
            raise RuntimeError("ARIMA не обучен")
        return self.result.forecast(steps=horizon)
