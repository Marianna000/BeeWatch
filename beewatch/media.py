"""Декодирование исходных изображений и равномерная выборка видео."""
from pathlib import Path
from math import ceil, isfinite
import cv2
import numpy as np

def load_image(raw: bytes) -> np.ndarray:
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Не удалось прочитать изображение.")
    return frame

def video_samples(path: Path, period_s: float = 1, max_samples: int = 240):
    """Выбираем кадры по FPS. Длинные записи автоматически прореживаются."""
    if period_s <= 0 or max_samples < 1:
        raise ValueError("Неверный интервал или лимит.")
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("Видео не удалось открыть. Попробуйте MP4/H.264.")
        fps, total = capture.get(cv2.CAP_PROP_FPS), int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not isfinite(fps) or fps <= 0:
            raise ValueError("Не удалось определить FPS видео.")
        step = max(1, round(fps * period_s), ceil(total / max_samples))
        # grab() читает последовательность без декодирования каждого кадра.
        index = 0
        yielded = 0
        while yielded < max_samples and capture.grab():
            if index % step == 0:
                ok, frame = capture.retrieve()
                if not ok:
                    break
                yield index / fps, frame
                yielded += 1
            index += 1
        if not yielded:
            raise ValueError("В видео нет доступных кадров.")
    finally:
        capture.release()

def analyze_samples(samples, detector, confidence: float, progress=None):
    """Сохраняем только измерения и несколько кадров предпросмотра."""
    from .detector import annotate
    records, previews = [], []
    for time_s, frame in samples:
        detections = detector.detect(frame, confidence)
        records.append({
            "time_s": round(time_s, 3),
            "bee_count": len(detections),
            "mean_confidence": round(float(np.mean([d.confidence for d in detections])), 3) if detections else None
        })
        if len(previews) < 6:
            previews.append((time_s, annotate(frame, detections)))
        if progress:
            progress(len(records))
    return records, previews
