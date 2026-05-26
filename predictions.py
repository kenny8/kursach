import pandas as pd
from pathlib import Path
import logging

logger = logging.getLogger("ts_forecast")


def save_predictions(
    group: str,
    model_name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    preds: pd.Series | list | None,
    reports_dir: str | Path,
) -> Path:
    reports_dir = Path(reports_dir)
    out_dir = reports_dir / group / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_part = train_df[["ds", "y"]].copy()
    train_part["split"] = "train"
    train_part["prediction"] = float("nan")

    test_part = test_df[["ds", "y"]].copy()
    test_part["split"] = "test"
    if preds is not None:
        preds_series = pd.Series(preds, index=test_part.index)
        test_part["prediction"] = preds_series.values
    else:
        test_part["prediction"] = float("nan")

    combined = pd.concat([train_part, test_part], ignore_index=True)
    combined = combined.sort_values("ds").reset_index(drop=True)

    out_path = out_dir / f"{model_name}.csv"
    combined.to_csv(out_path, index=False)
    logger.info(f"Предсказания сохранены: {out_path}")
    return out_path
