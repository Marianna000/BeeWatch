"""Инференс предобученной одно-классовой YOLO-модели в формате TFLite."""
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

@dataclass(frozen=True)
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float

def letterbox(frame: np.ndarray, size: int = 640):
    """Сохраняем пропорции, дополняем серыми полями; BGR -> RGB, [0,1]."""
    h, w = frame.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    left, top = (size - nw) // 2, (size - nh) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return rgb[None].astype(np.float32) / 255.0, scale, left, top

def decode(output, original_shape, scale, left, top, confidence=0.35, iou=0.45):
    """Преобразуем [1,5,8400] (cx,cy,w,h,score), удаляем повторы NMS."""
    if output.shape != (1, 5, 8400):
        raise ValueError(f"Неожиданная форма выхода: {output.shape}")
    rows = output[0].T
    rows = rows[np.isfinite(rows).all(axis=1) & (rows[:, 4] >= confidence)]
    if not len(rows):
        return []
    # Координаты TFLite нормированы относительно входа 640x640.
    cx, cy, bw, bh, scores = rows.T
    h, w = original_shape[:2]
    boxes = np.stack([
        ((cx - bw / 2) * 640 - left) / scale,
        ((cy - bh / 2) * 640 - top) / scale,
        ((cx + bw / 2) * 640 - left) / scale,
        ((cy + bh / 2) * 640 - top) / scale
    ], axis=1)
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w - 1)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h - 1)
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes, scores = boxes[valid], scores[valid]
    if not len(boxes):
        return []
    xywh = boxes.copy()
    xywh[:, 2:] -= xywh[:, :2]
    keep = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), confidence, iou)
    return [Detection(*map(int, np.rint(boxes[i])), float(scores[i]))
            for i in np.asarray(keep).reshape(-1).astype(int)]

class BeeDetector:
    """Локальный TFLite-интерпретатор; потокобезопасен при вызове из Streamlit."""
    def __init__(self, path: Path):
        # LiteRT не требует PyTorch и GPU. TensorFlow — резерв для платформ,
        # на которых LiteRT не публикует колесо.
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite import Interpreter
        self.model = Interpreter(model_path=str(path), num_threads=2)
        self.model.allocate_tensors()
        self.input = self.model.get_input_details()[0]
        self.output = self.model.get_output_details()[0]
        if tuple(self.input["shape"]) != (1, 640, 640, 3) or self.input["dtype"] != np.float32:
            raise ValueError("Модель имеет несовместимый вход.")
        self.lock = Lock()

    def detect(self, frame: np.ndarray, confidence=0.35) -> list[Detection]:
        if not (0 < confidence < 1):
            raise ValueError("confidence должен быть в интервале (0, 1)")
        tensor, scale, left, top = letterbox(frame)
        with self.lock:
            self.model.set_tensor(self.input["index"], tensor)
            self.model.invoke()
            raw = self.model.get_tensor(self.output["index"])
        return decode(raw, frame.shape, scale, left, top, confidence)

def annotate(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Рисуем рамки на копии кадра: оригинал не изменяется."""
    result = frame.copy()
    thickness = max(1, round(result.shape[1] / 650))
    for d in detections:
        cv2.rectangle(result, (d.x1, d.y1), (d.x2, d.y2), (36, 206, 255), thickness)
    cv2.rectangle(result, (8, 8), (225, 46), (30, 45, 28), -1)
    cv2.putText(result, f"Bees: {len(detections)}", (17, 34),
                cv2.FONT_HERSHEY_SIMPLEX, .75, (255, 255, 255), 2)
    return result
