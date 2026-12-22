"""Показатели активности. Здесь нет ML и нет предположений о здоровье семьи."""
from statistics import median

import pandas as pd

def activity_report(samples: list[dict], baseline_frames: int = 5,
                    drop_fraction: float = 0.4, consecutive: int = 3) -> pd.DataFrame:
    """Сигнал после нескольких последовательных кадров ниже базового порога.

    Baseline — медиана первых N измерений одной записи, не популяция улья.
    При нулевой или недостаточной базе сигнал не рассчитывается.
    """
    if baseline_frames < 1 or consecutive < 1 or not 0 < drop_fraction < 1:
        raise ValueError("Некорректные параметры анализа.")
    df = pd.DataFrame(samples, columns=["time_s", "bee_count", "mean_confidence"])
    if df.empty:
        raise ValueError("Нет обработанных кадров.")
    if (df.bee_count < 0).any() or not df.time_s.is_monotonic_increasing:
        raise ValueError("Некорректный временной ряд.")
    df["smooth_count"] = df.bee_count.rolling(3, min_periods=1).mean().round(2)
    base = float(median(df.bee_count.iloc[:baseline_frames])) if len(df) >= baseline_frames else None
    usable = base is not None and base > 0
    df["baseline"] = base if usable else float("nan")
    threshold = base * (1 - drop_fraction) if usable else float("nan")
    df["drop_threshold"] = threshold
    streak = 0
    signals = []
    for index, count in enumerate(df.bee_count):
        # Калибровочный участок не может быть аномалией.
        streak = streak + 1 if usable and index >= baseline_frames and count < threshold else 0
        signals.append(streak >= consecutive)
    df["low_activity"] = signals
    return df
