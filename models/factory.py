import inspect

from .base import BaseModel
from .baseline import BaselineModel
from .arima_model import ArimaModel
from .lstm_model import LSTMModel
from .deepar_model import DeepARModel
from .nbeats_model import NBeatsModel
from .nhits_model import NHiTSModel
from .tft_model import TFTModel
from .tide_model import TiDEModel
from .tcn_model import TCNModel

MODEL_REGISTRY = {
    "baseline": BaselineModel,
    "arima": ArimaModel,
    "lstm": LSTMModel,
    "deepar": DeepARModel,
    "nbeats": NBeatsModel,
    "nhits": NHiTSModel,
    "tft": TFTModel,
    "tide": TiDEModel,
    "tcn": TCNModel,
}


def get_model(model_name: str, **kwargs) -> BaseModel:
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Неизвестная модель: {model_name}. Доступные: {list(MODEL_REGISTRY.keys())}")
    cls = MODEL_REGISTRY[model_name]
    sig = inspect.signature(cls.__init__)
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return cls(**filtered_kwargs)
