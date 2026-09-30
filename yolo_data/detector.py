"""Çalışma zamanı tespit: bir Ultralytics YOLO modelini `Detection` mesajlarına çevirir.

    detector = Detector()                       # common.config.DetectionConfig ile ayarlanır
    detections = detector.detect(frame, timestamp)   # frame: BGR uint8 HxWx3

Model dışarıdan verilebilir (`model=`): testlerde sahte model, ileride OpenVINO/ONNX dışa aktarımı.
Model dosyası yoksa anlaşılır bir hata verilir; yalnızca dizin içermeyen adlar (ör. `yolo11s.pt`)
Ultralytics'in otomatik indirmesine bırakılır.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from common.config import DetectionConfig
from common.messages import Detection


class _YoloLike(Protocol):
    """Ultralytics `YOLO` nesnesinin kullandığımız kısmı."""

    def predict(self, source: Any, **kwargs: Any) -> Sequence[Any]: ...


def _load_model(model_path: str) -> _YoloLike:
    path = Path(model_path)
    if path.parent != Path() and not path.is_file():
        raise FileNotFoundError(f"model dosyası bulunamadı: {model_path}")
    from ultralytics.models import YOLO  # ağır bir import; yalnızca gerçek model yüklenirken

    return cast("_YoloLike", YOLO(model_path))


def _check_frame(frame: NDArray[Any]) -> None:
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8 or frame.size == 0:
        raise ValueError(f"kare HxWx3 uint8 (BGR) olmalı, gelen: {frame.shape} {frame.dtype}")


class Detector:
    """Kare başına hedef tespiti (yer istasyonunda çalışır)."""

    def __init__(
        self, config: DetectionConfig | None = None, model: _YoloLike | None = None
    ) -> None:
        self._cfg = config if config is not None else DetectionConfig()
        self._model = model if model is not None else _load_model(self._cfg.model_path)

    def _infer(self, frame: NDArray[np.uint8]) -> Sequence[Any]:
        cfg = self._cfg
        return self._model.predict(
            frame,
            imgsz=cfg.imgsz_px,
            conf=cfg.conf_threshold,
            iou=cfg.iou_threshold,
            device=cfg.device,
            verbose=False,
        )

    def warmup(self, frame_shape: tuple[int, int] = (480, 640)) -> None:
        """Boş karede bir çıkarım yapar: ilk çağrının yavaşlığı gerçek kareleri geciktirmesin."""
        self._infer(np.zeros((*frame_shape, 3), dtype=np.uint8))

    def detect(self, frame: NDArray[np.uint8], timestamp: float) -> list[Detection]:
        """BGR karede hedefleri bulur; en güvenilirden başlayarak sıralı döner.

        `timestamp` karenin yakalanma zamanıdır ve mesajlara aynen geçer. Hedef sınıflarının
        dışındaki tespitler ve tamamen kare dışında kalan kutular atılır, kutular kareye kırpılır.
        """
        _check_frame(frame)
        results = self._infer(frame)
        boxes = results[0].boxes if results else None
        if boxes is None or len(boxes) == 0:
            return []
        corners = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)

        height, width = frame.shape[:2]
        detections = []
        for (x1, y1, x2, y2), conf, class_id in zip(corners, confidences, classes, strict=True):
            if int(class_id) not in self._cfg.target_class_ids:
                continue
            left, right = (float(v) for v in np.clip((x1, x2), 0.0, width))
            top, bottom = (float(v) for v in np.clip((y1, y2), 0.0, height))
            if right <= left or bottom <= top:
                continue  # tamamen kare dışında
            detections.append(
                Detection(
                    (left, top, right, bottom),
                    float(np.clip(conf, 0.0, 1.0)),
                    int(class_id),
                    timestamp,
                )
            )
        detections.sort(key=lambda d: d.conf, reverse=True)
        return detections
