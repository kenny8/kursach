import time
import tempfile
import numpy as np
import pandas as pd
import torch
import logging
from .base import BaseModel
from .loss_history import LossHistoryCallback
from .validation import validate_horizon

logger = logging.getLogger("ts_forecast")

try:
    from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
except ImportError:
    try:
        from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
    except ImportError:
        EarlyStopping = None
        ModelCheckpoint = None

try:
    from darts.models import RNNModel
    from darts import TimeSeries
    from darts.utils.likelihood_models import GaussianLikelihood
    from darts.utils.likelihood_models.base import LikelihoodType  # ← НОВЫЙ ИМПОРТ

    from torch.nn.modules.loss import GaussianNLLLoss, MSELoss
    from torch.nn.modules.activation import Softplus
    from torchmetrics.collections import MetricCollection
    from torch.optim import Adam

    torch.serialization.add_safe_globals([
        GaussianLikelihood,
        GaussianNLLLoss,
        Softplus,
        LikelihoodType,
        MSELoss,
        MetricCollection,
        Adam,  # ← ДОБАВИТЬ
    ])
    class DeepARModel(BaseModel):
        def __init__(self, device="auto"):
            super().__init__("deepar")
            self._darts_model = None
            self._device = device
            self._series = None
            self._loss_callback = LossHistoryCallback()
            self._checkpoint_cb = None

        def _trainer_kwargs(self):
            acc = "gpu" if self._device == "cuda" or (self._device == "auto" and torch.cuda.is_available()) else "cpu"
            kwargs = {"accelerator": acc, "devices": 1, "enable_progress_bar": True, "log_every_n_steps": 10, "enable_checkpointing": True}
            callbacks = [self._loss_callback]
            if EarlyStopping is not None:
                callbacks.append(EarlyStopping(monitor="val_loss", patience=10, mode="min", verbose=True))
            if ModelCheckpoint is not None:
                self._checkpoint_cb = ModelCheckpoint(
                    monitor="val_loss", mode="min", save_top_k=1,
                    dirpath=tempfile.mkdtemp(), filename="best",
                )
                callbacks.append(self._checkpoint_cb)
            kwargs["callbacks"] = callbacks
            return kwargs

        def fit(self, train_data, **kwargs):
            if isinstance(train_data, pd.DataFrame):
                series = TimeSeries.from_dataframe(train_data, time_col="ds", value_cols="y")
            else:
                series = train_data
            self._series = series
            # Extract validation data
            val_data = kwargs.pop("val_data", None)
            val_series = None
            if isinstance(val_data, pd.DataFrame):
                val_series = TimeSeries.from_dataframe(val_data, time_col="ds", value_cols="y")
            else:
                val_series = val_data

            input_chunk = kwargs.get("input_chunk_length", 48)
            hidden_dim = kwargs.get("hidden_dim", 64)
            n_rnn_layers = kwargs.get("n_rnn_layers", kwargs.get("num_layers", 1))
            dropout = kwargs.get("dropout", 0.1)
            batch_size = kwargs.get("batch_size", 64)
            n_epochs = kwargs.get("n_epochs", 100)
            lr = kwargs.get("lr", 1e-3)
            ocl = kwargs.get("output_chunk_length", 1)

            model = RNNModel(
                input_chunk_length=input_chunk,
                output_chunk_length=ocl,
                training_length=input_chunk + ocl + 12,
                model="LSTM",
                hidden_dim=hidden_dim,
                n_rnn_layers=n_rnn_layers,
                dropout=dropout,
                batch_size=batch_size,
                n_epochs=n_epochs,
                likelihood=GaussianLikelihood(),
                optimizer_kwargs={"lr": lr},
                pl_trainer_kwargs=self._trainer_kwargs(),
            )
            logger.info(f"[DeepAR(RNNModel)] Начало обучения: n_epochs={n_epochs}, series_len={len(series)}, device={self._device}")
            t0 = time.time()
            model.fit(series, val_series=val_series)
            elapsed = time.time() - t0
            logger.info(f"[DeepAR(RNNModel)] Обучение завершено за {elapsed:.1f}s")

            if self._checkpoint_cb is not None and self._checkpoint_cb.best_model_path:
                try:
                    ckpt = torch.load(self._checkpoint_cb.best_model_path, map_location=self._device, weights_only=True)
                    if 'state_dict' in ckpt:
                        model.model.load_state_dict(ckpt['state_dict'])
                        logger.info(f"[DeepAR] Восстановлены лучшие веса (val_loss={self._checkpoint_cb.best_model_score:.6f})")
                except Exception as e:
                    logger.warning(f"[DeepAR] Не удалось загрузить best checkpoint: {e}")

            self._darts_model = model
            self.is_fitted = True
            self.params.update(kwargs)
            self.loss_history = self._loss_callback.get_history()

        def predict(self, horizon: int):
            validate_horizon(horizon)
            if self._darts_model is None:
                raise RuntimeError("DeepAR(RNNModel) не обучен")
            forecast = self._darts_model.predict(horizon, num_samples=100)
            return forecast.mean().values().flatten()

        # ==== Model weight caching methods ====
        def save(self, path: str):
            if self._darts_model is None:
                raise RuntimeError("DeepAR model not trained; cannot save")
            self._darts_model.save(str(path))
            logger.info(f"DeepAR weights saved: {path}")

        def load(self, path: str):
            # Determine appropriate Darts model class
            DartsModel = RNNModel
            self._darts_model = DartsModel.load(str(path))
            self.is_fitted = True
            logger.info(f"DeepAR weights loaded: {path}")

except ImportError:
    class DeepARModel(BaseModel):  # type: ignore[no-redef]
        def __init__(self, device="auto"):
            super().__init__("deepar")

        def fit(self, train_data, **kwargs):
            pass

        def predict(self, horizon: int):
            return np.zeros(horizon)
