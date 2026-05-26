from abc import ABC, abstractmethod


class BaseModel(ABC):
    def __init__(self, name: str):
        self.name = name
        self.params = {}
        self.is_fitted = False

    @abstractmethod
    def fit(self, train_data, **kwargs):
        pass

    @abstractmethod
    def predict(self, horizon: int):
        pass

    def get_params(self):
        return self.params.copy()

    def set_params(self, **params):
        self.params.update(params)
