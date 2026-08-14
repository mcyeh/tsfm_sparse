import torch.nn as nn


class Forecaster(nn.Module):
    def __init__(self, model_path, *args, **kwargs):
        super().__init__()
        self._load_model(model_path, *args, **kwargs)

    def _load_model(self, model_path, *args, **kwargs):
        raise NotImplementedError

    def forecast(self, context, horizon):
        raise NotImplementedError
