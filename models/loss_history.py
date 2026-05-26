import logging

logger = logging.getLogger("ts_forecast")

try:
    from pytorch_lightning.callbacks import Callback

    class LossHistoryCallback(Callback):
        def __init__(self):
            self.train_loss = []
            self.val_loss = []
            self._epoch_train_loss = 0.0
            self._train_samples = 0

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            loss = outputs.detach().item() if hasattr(outputs, "detach") else outputs
            if isinstance(loss, dict):
                loss = loss.get("loss", 0)
                if hasattr(loss, "item"):
                    loss = loss.item()
            batch_size = batch[0].size(0) if isinstance(batch, (list, tuple)) else len(batch)
            self._epoch_train_loss += loss * batch_size
            self._train_samples += batch_size

        def on_train_epoch_end(self, trainer, pl_module):
            if self._train_samples > 0:
                avg_loss = self._epoch_train_loss / self._train_samples
                self.train_loss.append(avg_loss)
            self._epoch_train_loss = 0.0
            self._train_samples = 0

        def on_validation_epoch_end(self, trainer, pl_module):
            metrics = trainer.callback_metrics
            val_loss = metrics.get("val_loss")
            if val_loss is not None:
                self.val_loss.append(val_loss.item() if hasattr(val_loss, "item") else float(val_loss))

        def get_history(self):
            return {
                "train_loss": self.train_loss.copy(),
                "val_loss": self.val_loss.copy(),
            }

except ImportError:

    class LossHistoryCallback:
        def __init__(self):
            self.train_loss = []
            self.val_loss = []

        def get_history(self):
            return {"train_loss": [], "val_loss": []}