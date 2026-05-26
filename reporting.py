import pandas as pd
import numpy as np
from pathlib import Path
import logging

logger = logging.getLogger("ts_forecast")


def rank_models_by_zone(horizon_data, zones):
    """
    Ранжирование моделей по всем метрикам в каждой зоне горизонта.

    Параметры:
        horizon_data: {model_name: DataFrame с колонками horizon, mae, mse, rmse, mape, smape, mase}
        zones: {zone_name: (min_h, max_h)}

    Возвращает:
        {zone_name: [dict(model=, MAE=, MSE=, RMSE=, MAPE=, sMAPE=, MASE=), ...]}
        — список словарей, отсортированных по MAE (от лучшей к худшей)
    """
    METRICS = ["MAE", "MSE", "RMSE", "MAPE", "sMAPE", "MASE"]
    METRIC_COLS = [c.lower() for c in METRICS]

    zone_ranking = {}
    for zone_name, (h_min, h_max) in zones.items():
        model_scores = []
        for model_name, hdf in horizon_data.items():
            mask = (hdf['horizon'] >= h_min)
            if h_max is not None:
                mask &= (hdf['horizon'] <= h_max)
            zone_data = hdf.loc[mask]
            if len(zone_data) == 0:
                continue

            row = {"model": model_name}
            has_any = False
            for col, metric in zip(METRIC_COLS, METRICS):
                if col in zone_data.columns:
                    vals = zone_data[col].dropna()
                    if len(vals) > 0:
                        row[metric] = vals.mean()
                        has_any = True
                    else:
                        row[metric] = np.nan
                else:
                    row[metric] = np.nan

            if has_any:
                model_scores.append(row)

        model_scores.sort(key=lambda x: x.get("MAE", np.inf) if np.isfinite(x.get("MAE", np.inf)) else np.inf)
        zone_ranking[zone_name] = model_scores
    return zone_ranking

RANK_COLS = ["MAE", "MSE", "RMSE", "MAPE", "sMAPE", "MASE"]

DIAG_COLS = [
    "residual_mean",
    "residual_std",
    "residual_skew",
    "residual_kurtosis",
    "ljung_box_mean_pvalue",
    "ljung_box_passed",
    "durbin_watson",
    "dw_passed",
    "jarque_bera_pvalue",
    "jb_passed",
    "kpss_pvalue",
    "kpss_passed",
    "all_tests_passed",
]


def rank_models(df):
    """
    Ранжирование моделей по сумме средних рангов по всем метрикам.

    Логика:
    1. Берём только модели, у которых есть хотя бы одна не-NaN метрика.
    2. Для каждой метрики — сортировка, назначение ранга (0 = лучшая).
    3. Средний ранг по всем метрикам = сумма_рангов / число_метрик_с_данными.
    4. Финальный ранг — сортировка по среднему рангу.

    Возвращает список моделей, отсортированных от лучшей к худшей.
    """
    models = []
    scores = []

    for _, row in df.iterrows():
        model = row.get("model", "unknown")
        ranks_sum = 0.0
        n_valid = 0
        for col in RANK_COLS:
            val = row.get(col)
            if val is not None and not (isinstance(val, str) and val == "FAILED"):
                try:
                    v = float(val)
                    if np.isfinite(v):
                        n_valid += 1
                except (ValueError, TypeError):
                    pass

        if n_valid == 0:
            continue

        for col in RANK_COLS:
            col_values = []
            for _, r in df.iterrows():
                v = r.get(col)
                if v is not None and not (isinstance(v, str) and v == "FAILED"):
                    try:
                        fv = float(v)
                        if np.isfinite(fv):
                            col_values.append((r.get("model", "unknown"), fv))
                    except (ValueError, TypeError):
                        pass

            col_values.sort(key=lambda x: x[1])
            rank_map = {m: i for i, (m, _) in enumerate(col_values)}
            rank = rank_map.get(model, len(col_values))
            ranks_sum += rank

        mean_rank = ranks_sum / len(RANK_COLS)
        models.append(model)
        scores.append(mean_rank)

    sorted_pairs = sorted(zip(models, scores), key=lambda x: x[1])
    return [m for m, _ in sorted_pairs]


def generate_report(results, group, reports_dir="reports", horizon_data=None):
    df = pd.DataFrame(results)
    group_dir = Path(reports_dir) / group
    group_dir.mkdir(parents=True, exist_ok=True)

    # Приводим метрики к числовому типу
    for col in RANK_COLS + DIAG_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # --- Ранжирование ---
    ranked_models = rank_models(df)
    best_models = ranked_models[:3] if ranked_models else []

    # Добавляем колонку "Rank" в DataFrame
    rank_map = {m: i + 1 for i, m in enumerate(ranked_models)}
    df["Rank"] = df["model"].map(rank_map).fillna(0).astype(int)

    # Сохраняем CSV
    csv_path = group_dir / "summary.csv"
    df.to_csv(csv_path, index=False)
    logger.info(f"Summary CSV сохранён: {csv_path}")

    # --- Текстовый отчёт ---
    txt_path = group_dir / "report.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"Отчёт для группы {group}\n")
        f.write("=" * 60 + "\n")
        f.write(f"Всего моделей: {len(df)}\n")
        if best_models:
            f.write(f"Топ-3 модели (по среднему рангу метрик):\n")
            for i, m in enumerate(best_models, 1):
                f.write(f"  {i}. {m}\n")
        else:
            f.write("Нет моделей с корректными метриками для ранжирования.\n")
        f.write("\n")

        # --- Ранжирование по зонам горизонта ---
        if horizon_data:
            from config import HORIZON_ZONES
            f.write("Ранжирование по зонам горизонта:\n")
            f.write("=" * 90 + "\n")
            zone_ranking = rank_models_by_zone(horizon_data, HORIZON_ZONES)

            zone_labels = {
                "short": "Ближний горизонт (1-50)",
                "medium": "Средний горизонт (51-200)",
                "long": "Дальний горизонт (201+)",
            }
            METRICS = ["MAE", "MSE", "RMSE", "MAPE", "sMAPE", "MASE"]
            for zone_name in ["short", "medium", "long"]:
                label = zone_labels.get(zone_name, zone_name)
                f.write(f"\n{label}:\n")
                scores = zone_ranking.get(zone_name, [])
                if scores:
                    header = f"{'№':<4} {'Модель':<20}"
                    fmt = f"{'':<4} {'':<20}"
                    for m in METRICS:
                        header += f" {m:<12}"
                        fmt += f" {'':<12}"
                    f.write(header + "\n")
                    f.write("─" * len(header) + "\n")
                    for i, entry in enumerate(scores, 1):
                        line = f"{i:<4} {entry['model']:<20}"
                        for m in METRICS:
                            v = entry.get(m)
                            if v is not None and np.isfinite(v):
                                if m in ("MAPE", "sMAPE"):
                                    line += f" {v:<10.2f}  "
                                else:
                                    line += f" {v:<12.6f}"
                            else:
                                line += f" {'N/A':<12}"
                        f.write(line + "\n")
                else:
                    f.write("  Нет данных\n")

            # Точка отказа
            f.write(f"\nТочка отказа (MAE >125% от базового):\n")
            for _, row in df.iterrows():
                bh = row.get("break_horizon")
                if bh is not None and bh != "FAILED" and str(bh) != "-1":
                    try:
                        bh_val = int(float(bh))
                        f.write(f"  {row['model']}: {bh_val} шагов\n")
                    except (ValueError, TypeError):
                        pass

            f.write("\n")

        f.write(f"{'Модель':<20} {'Rank':<6} {'MAE':<14} {'RMSE':<14} {'MAPE':<10} {'sMAPE':<10} {'MASE':<10}\n")
        f.write("-" * 80 + "\n")
        for _, row in df.iterrows():
            m = row.get("model", "?")
            rank = row.get("Rank", "?")
            mae_v = f"{row['MAE']:.4f}" if pd.notna(row.get("MAE")) else "N/A"
            rmse_v = f"{row['RMSE']:.4f}" if pd.notna(row.get("RMSE")) else "N/A"
            mape_v = f"{row['MAPE']:.2f}" if pd.notna(row.get("MAPE")) else "N/A"
            smape_v = f"{row['sMAPE']:.2f}" if pd.notna(row.get("sMAPE")) else "N/A"
            mase_v = f"{row['MASE']:.4f}" if pd.notna(row.get("MASE")) else "N/A"
            f.write(f"{m:<20} {str(rank):<6} {mae_v:<14} {rmse_v:<14} {mape_v:<10} {smape_v:<10} {mase_v:<10}\n")
        f.write("\n")

        # --- Подробная информация по каждой модели ---
        for _, row in df.iterrows():
            f.write(f"Модель: {row['model']}")
            if "Rank" in df.columns:
                r = row["Rank"]
                if r > 0:
                    f.write(f" (место #{int(r)})")
            f.write("\n")

            # Метрики
            f.write(f"  ── Метрики ──\n")
            for col in RANK_COLS:
                if col in df.columns:
                    val = row.get(col)
                    if val is not None and not (isinstance(val, str) and val == "FAILED"):
                        try:
                            f.write(f"    {col}: {float(val):.6g}\n")
                        except (ValueError, TypeError):
                            f.write(f"    {col}: {val}\n")
                    else:
                        f.write(f"    {col}: FAILED\n")

            # Диагностики
            if any(col in df.columns for col in DIAG_COLS):
                f.write(f"  ── Диагностика остатков ──\n")
                for col in DIAG_COLS:
                    if col in df.columns:
                        val = row.get(col)
                        if val is not None and not (isinstance(val, str) and val == "FAILED"):
                            try:
                                f.write(f"    {col}: {float(val):.6g}\n")
                            except (ValueError, TypeError):
                                f.write(f"    {col}: {val}\n")

            # Параметры и время
            for col in df.columns:
                if col not in ["model", "Rank"] + RANK_COLS + DIAG_COLS:
                    val = row.get(col)
                    if val is not None and str(val) != "nan":
                        f.write(f"  {col}: {val}\n")
            f.write("\n")

    logger.info(f"Отчёт сохранён: {txt_path}")
    logger.info(f"Топ-3 модели для {group}: {', '.join(best_models) if best_models else 'нет'}")
    return df, best_models