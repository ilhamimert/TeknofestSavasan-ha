from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from common.config import DetectionConfig
from common.messages import Detection
from yolo_data.detector import Detector

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)


class _Tensor:
    """Ultralytics tensörlerinin cpu().numpy() arayüzünü taklit eder."""

    def __init__(self, values: Any) -> None:
        self._values = np.asarray(values, dtype=float)

    def cpu(self) -> "_Tensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._values

    def __len__(self) -> int:
        return len(self._values)


@dataclass
class _Boxes:
    xyxy: _Tensor
    conf: _Tensor
    cls: _Tensor

    def __len__(self):
        return len(self.conf)


@dataclass
class _Result:
    boxes: _Boxes | None


class FakeModel:
    """predict çağrılarını kaydeden ve hazır sonuç döndüren sahte model."""

    def __init__(self, boxes: Any = (), confs: Any = (), classes: Any = ()) -> None:
        self.calls: list[dict[str, Any]] = []
        corners = _Tensor(np.reshape(boxes, (-1, 4)))
        self._result = _Result(_Boxes(corners, _Tensor(confs), _Tensor(classes)))

    def predict(self, source: Any, **kwargs: Any) -> list[_Result]:
        self.calls.append({"source_shape": source.shape, **kwargs})
        return [self._result]


def test_detections_are_converted_to_messages_with_the_frame_timestamp():
    model = FakeModel(boxes=[[100, 120, 180, 160]], confs=[0.9], classes=[0])
    detections = Detector(DetectionConfig(), model=model).detect(FRAME, timestamp=12.5)
    assert detections == [Detection((100.0, 120.0, 180.0, 160.0), 0.9, 0, 12.5)]


def test_inference_uses_the_configured_thresholds_size_and_device():
    model = FakeModel()
    config = DetectionConfig(conf_threshold=0.4, iou_threshold=0.6, imgsz_px=512, device="cpu")
    Detector(config, model=model).detect(FRAME, timestamp=0.0)
    call = model.calls[0]
    assert (call["conf"], call["iou"], call["imgsz"], call["device"]) == (0.4, 0.6, 512, "cpu")
    assert call["verbose"] is False
    assert call["source_shape"] == FRAME.shape


def test_only_target_classes_are_returned_sorted_by_confidence():
    model = FakeModel(
        boxes=[[0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50]],
        confs=[0.5, 0.95, 0.7],
        classes=[0, 0, 1],
    )
    detections = Detector(DetectionConfig(target_class_ids=(0,)), model=model).detect(FRAME, 1.0)
    assert [d.conf for d in detections] == [0.95, 0.5]
    assert all(d.class_id == 0 for d in detections)


def test_boxes_are_clipped_to_the_frame_and_degenerate_ones_are_dropped():
    model = FakeModel(
        boxes=[[-20, -5, 50, 40], [600, 450, 700, 520], [700, 100, 720, 120]],
        confs=[0.9, 0.8, 0.7],
        classes=[0, 0, 0],
    )
    detections = Detector(DetectionConfig(), model=model).detect(FRAME, 0.0)
    assert detections[0].bbox == (0.0, 0.0, 50.0, 40.0)
    assert detections[1].bbox == (600.0, 450.0, 640.0, 480.0)
    assert len(detections) == 2  # tamamen karenin dışındaki kutu atıldı


def test_no_detections_gives_an_empty_list_even_when_boxes_is_none():
    assert Detector(DetectionConfig(), model=FakeModel()).detect(FRAME, 0.0) == []
    model = FakeModel()
    model._result = _Result(None)
    assert Detector(DetectionConfig(), model=model).detect(FRAME, 0.0) == []


@pytest.mark.parametrize(
    "frame",
    [
        np.zeros((480, 640), dtype=np.uint8),  # gri
        np.zeros((480, 640, 3), dtype=np.float32),  # yanlış tür
        np.zeros((0, 640, 3), dtype=np.uint8),  # boş
    ],
)
def test_invalid_frames_are_rejected(frame):
    with pytest.raises(ValueError, match="kare"):
        Detector(DetectionConfig(), model=FakeModel()).detect(frame, 0.0)


def test_warmup_runs_one_inference_without_returning_anything():
    model = FakeModel()
    detector = Detector(DetectionConfig(), model=model)
    detector.warmup((480, 640))
    assert len(model.calls) == 1
    assert model.calls[0]["source_shape"] == (480, 640, 3)


def test_missing_model_file_gives_a_clear_error(tmp_path):
    config = DetectionConfig(model_path=str(tmp_path / "yok.pt"))
    with pytest.raises(FileNotFoundError, match="model"):
        Detector(config)
