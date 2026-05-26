import numpy as np
import pandas as pd
import logging
import torch
import torch.nn as nn
from .base import BaseModel
from .validation import validate_horizon
from metrics import mae
from numpy import dtype
from numpy.dtypes import Float32DType
logger = logging.getLogger("ts_forecast")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class _LSTMNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout, output_len):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.batchnorm = nn.BatchNorm1d(hidden_size)
        self.fc = nn.Linear(hidden_size, output_len)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.batchnorm(out)
        out = self.fc(out)
        return out


class LSTMModel(BaseModel):
    def __init__(self, device="auto"):
        super().__init__("lstm")
        if device == "auto":
            self.device = DEVICE
        else:
            self.device = torch.device(device)
        self.net = None
        self.scaler_mean = None
        self.scaler_std = None
        self.input_len = None
        self.output_len = None
        self.is_fitted = False

    def _make_datasets(self, df, input_len, output_len):
        """Создаёт X (входные последовательности) и Y (целевые последовательности)"""
        y = df["y"].values.astype(np.float32)
        x_cols = [c for c in df.columns if c.startswith("x")]
        exog = df[x_cols].values.astype(np.float32) if x_cols else None

        n = len(y)
        X_list, Y_list = [], []

        for i in range(n - input_len - output_len + 1):
            if exog is not None and len(x_cols) > 0:
                x_seq = np.hstack([y[i:i + input_len].reshape(-1, 1), exog[i:i + input_len]])
            else:
                x_seq = y[i:i + input_len].reshape(-1, 1)
            y_seq = y[i + input_len:i + input_len + output_len]
            X_list.append(x_seq)
            Y_list.append(y_seq)

        if len(X_list) == 0:
            return np.array([]), np.array([])

        X = np.stack(X_list, axis=0)
        Y = np.stack(Y_list, axis=0)
        return X, Y

    def fit(self, train_data, val_data=None, input_len=48, output_len=1, hidden_size=64, num_layers=2,
            dropout=0.0, lr=1e-3, epochs=50, batch_size=64, patience=10, min_delta=1e-4, **kwargs):

        if isinstance(train_data, pd.DataFrame):
            train_df = train_data.copy()
        else:
            raise ValueError("train_data должен быть pd.DataFrame")

        self.input_len = input_len
        self.output_len = output_len

        # Создаём датасеты для обучения
        X_train, Y_train = self._make_datasets(train_df, input_len, output_len)
        if len(X_train) == 0:
            logger.warning("LSTM: недостаточно данных для обучения.")
            return

        # Обработка валидационных данных
        if val_data is not None:
            if isinstance(val_data, pd.DataFrame):
                val_df = val_data.copy()
            else:
                raise ValueError("val_data должен быть pd.DataFrame")

            X_val, Y_val = self._make_datasets(val_df, input_len, output_len)
            if len(X_val) == 0:
                logger.warning("LSTM: недостаточно валидационных данных, используем сплит из train")
                # Fallback на внутренний сплит
                n_train = int(len(X_train) * 0.9)
                X_val, Y_val = X_train[n_train:], Y_train[n_train:]
                X_train, Y_train = X_train[:n_train], Y_train[:n_train]
        else:
            # Если валидация не передана, делаем внутренний сплит (90/10)
            logger.info("LSTM: val_data не передан, делаем внутренний сплит 90/10")
            n_train = int(len(X_train) * 0.9)
            X_val, Y_val = X_train[n_train:], Y_train[n_train:]
            X_train, Y_train = X_train[:n_train], Y_train[:n_train]

        logger.info(f"LSTM: train_samples={len(X_train)}, val_samples={len(X_val)}")

        # Конвертируем в тензоры
        X_train_t = torch.from_numpy(X_train).float().to(self.device)
        Y_train_t = torch.from_numpy(Y_train).float().to(self.device)
        X_val_t = torch.from_numpy(X_val).float().to(self.device)
        Y_val_t = torch.from_numpy(Y_val).float().to(self.device)

        # Создаём сеть
        n_input = X_train_t.shape[2]
        self.net = _LSTMNet(n_input, hidden_size, num_layers, dropout, output_len).to(self.device)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=1e-5)

        best_val = float("inf")
        patience_counter = 0
        best_state_dict = None
        train_losses = []
        val_losses = []

        for epoch in range(epochs):
            # Training
            self.net.train()
            total_loss = 0
            for i in range(0, len(X_train_t), batch_size):
                xb = X_train_t[i:i + batch_size]
                yb = Y_train_t[i:i + batch_size]
                optimizer.zero_grad()
                pred = self.net(xb)
                loss = criterion(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += loss.item() * xb.size(0)

            avg_train_loss = total_loss / len(X_train_t)
            train_losses.append(avg_train_loss)

            # Validation
            self.net.eval()
            with torch.no_grad():
                val_pred = self.net(X_val_t)
                val_loss = criterion(val_pred, Y_val_t).item()
            val_losses.append(val_loss)

            if (epoch + 1) % 10 == 0 or epoch == 0:
                logger.info(
                    f"LSTM epoch {epoch + 1}/{epochs}, train_loss={avg_train_loss:.6f}, val_loss={val_loss:.6f}")

            # Early stopping
            if val_loss < best_val - min_delta:
                best_val = val_loss
                patience_counter = 0
                best_state_dict = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f"LSTM early stopping at epoch {epoch + 1}, best_val_loss={best_val:.6f}")
                    break

        # Restore best weights
        if best_state_dict is not None:
            self.net.load_state_dict(best_state_dict)
            logger.info(f"LSTM restored best weights (val_loss={best_val:.6f})")

        self.loss_history = {"train_loss": train_losses, "val_loss": val_losses}

        self.params.update({
            "input_len": input_len,
            "output_len": output_len,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "dropout": dropout,
            "lr": lr,
            "epochs": epochs,
            "batch_size": batch_size,
        })

        # Сохраняем данные для predict
        self.train_y = train_df["y"].values.astype(np.float32)
        x_cols = [c for c in train_df.columns if c.startswith("x")]
        self.train_x_cols = x_cols
        self.train_exog = train_df[x_cols].values.astype(np.float32) if x_cols else None
        self.is_fitted = True

    def predict(self, horizon: int):
        validate_horizon(horizon)
        if self.net is None or not self.is_fitted:
            raise RuntimeError("LSTM не обучен")
        self.net.eval()

        y = self.train_y[-self.input_len:].copy()
        exog = self.train_exog[-self.input_len:].copy() if self.train_exog is not None else None

        preds = []
        with torch.no_grad():
            while len(preds) < horizon:
                if exog is not None:
                    last_y = y[-self.input_len:]
                    last_exog = exog[-self.input_len:]
                    x_seq = np.hstack([last_y.reshape(-1, 1), last_exog])
                else:
                    x_seq = y[-self.input_len:].reshape(-1, 1)
                x_t = torch.from_numpy(x_seq).float().unsqueeze(0).to(self.device)
                pred_block = self.net(x_t).cpu().numpy().ravel()
                preds.extend(pred_block)
                y = np.append(y, pred_block)
                if exog is not None:
                    last_exog_row = exog[-1:].copy()
                    exog = np.vstack([exog, np.repeat(last_exog_row, len(pred_block), axis=0)])
        return np.array(preds[:horizon])

    # ==== Model weight caching methods ====
    def save(self, path: str):
        if self.net is None:
            raise RuntimeError("Model not trained; cannot save weights")

        torch.save({
            "model_state_dict": self.net.state_dict(),
            "params": self.params,
            "input_len": self.input_len,
            "output_len": self.output_len,
            "input_size": self.net.lstm.input_size,
            "hidden_size": self.net.lstm.hidden_size,
            "num_layers": self.net.lstm.num_layers,
            "dropout": self.net.lstm.dropout,
            "train_y": self.train_y,  # ← уже numpy, не надо в тензор
            "train_exog": self.train_exog,  # ← уже numpy
        }, path)
        logger.info(f"LSTM weights saved: {path}")

    def load(self, path: str):
        torch.serialization.add_safe_globals([
            np.ndarray,
            np.dtype,
            np.core.multiarray._reconstruct,
            Float32DType  # <-- Добавлен недостающий тип
        ])
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.params = checkpoint["params"]
        self.input_len = checkpoint["input_len"]
        self.output_len = checkpoint["output_len"]
        hidden_size = checkpoint["hidden_size"]
        num_layers = checkpoint["num_layers"]
        dropout = checkpoint["dropout"]
        input_size = checkpoint["input_size"]
        self.net = _LSTMNet(input_size, hidden_size, num_layers, dropout, self.output_len).to(self.device)
        self.net.load_state_dict(checkpoint["model_state_dict"])

        # Просто берём как есть (уже numpy массивы)
        self.train_y = checkpoint.get("train_y")
        self.train_exog = checkpoint.get("train_exog")

        self.is_fitted = True
        logger.info(f"LSTM weights loaded: {path}")