from pathlib import Path
from typing import Any

import numpy as np
import pytest

from common.messages import Detection
from yolo_data.dataset import YoloBox
from yolo_data.evaluation import (
    Prediction,
    Sample,
    detector_predictor,
    evaluate_predictor,
    evaluate_robustness,
    format_report,
    iou,
    main,
)
from yolo_data.images import write_image

W, H = 320, 240


def _sample(tmp_path: Path, name: str, rects: list[tuple[int, int, int, int]]) -> Sample:
    """Siyah zeminde beyaz dikdörtgen(ler); gerçek kutular dikdörtgenlerle aynıdır."""
    image = np.zeros((H, W, 3), dtype=np.uint8)
    boxes = []
    for x0, y0, x1, y1 in rects:
        image[y0:y1, x0:x1] = 255
        boxes.append(YoloBox(0, (x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H))
    path = tmp_path / f"{name}.png"
    write_image(path, image)
    return Sample(path, tuple(boxes))


def rectangle_predictor(min_area: int = 1, max_midtone_pixels: int = 10**9):
    """Beyaz bölgeyi bulan basit sahte tahminci; çok sayıda orta ton (gürültü) varsa vazgeçer."""

    def predict(image: np.ndarray) -> list[Prediction]:
        brightest = image.max(axis=2)
        if int(((brightest > 20) & (brightest < 235)).sum()) > max_midtone_pixels:
            return []
        mask = brightest > 200
        if mask.sum() < min_area:
            return []
        ys, xs = np.nonzero(mask)
        height, width = image.shape[:2]
        box = (xs.min() / width, ys.min() / height, (xs.max() + 1) / width, (ys.max() + 1) / height)
        return [Prediction(box, 0.9)]

    return predict


# ---------------------------------------------------------------- IoU


def test_iou_of_identical_disjoint_and_half_overlapping_boxes():
    assert iou((0.1, 0.1, 0.5, 0.5), (0.1, 0.1, 0.5, 0.5)) == pytest.approx(1.0)
    assert iou((0.0, 0.0, 0.2, 0.2), (0.5, 0.5, 0.9, 0.9)) == 0.0
    assert iou((0.0, 0.0, 0.2, 0.2), (0.1, 0.0, 0.3, 0.2)) == pytest.approx(1 / 3)


def test_iou_of_degenerate_boxes_is_zero():
    assert iou((0.3, 0.3, 0.3, 0.3), (0.3, 0.3, 0.3, 0.3)) == 0.0


# ---------------------------------------------------------------- değerlendirme


def test_a_perfect_predictor_scores_perfectly(tmp_path: Path):
    samples = [_sample(tmp_path, f"a{i}", [(40 + i * 10, 50, 120 + i * 10, 110)]) for i in range(4)]
    report = evaluate_predictor(samples, rectangle_predictor())
    assert (report.true_positives, report.false_positives, report.false_negatives) == (4, 0, 0)
    assert report.precision == pytest.approx(1.0)
    assert report.recall == pytest.approx(1.0)
    assert report.f1 == pytest.approx(1.0)
    assert (report.images, report.ground_truth) == (4, 4)


def test_recall_is_reported_per_target_size_bucket(tmp_path: Path):
    """Tahminci yalnızca büyük hedefleri buluyor (alan eşiği): küçük kovalarda recall 0 olmalı."""
    samples = [
        _sample(tmp_path, "kucuk", [(10, 10, 16, 16)]),  # genişlik %1,9 -> "<%2"
        _sample(tmp_path, "orta", [(10, 10, 26, 22)]),  # %5 -> "%5-10"
        _sample(tmp_path, "buyuk", [(10, 10, 110, 90)]),  # %31 -> ">%10"
    ]
    report = evaluate_predictor(samples, rectangle_predictor(min_area=500))
    by_label = {b.label: (b.ground_truth, b.detected) for b in report.by_size}
    assert by_label["<%2"] == (1, 0)
    assert by_label["%5-10"] == (1, 0)
    assert by_label[">%10"] == (1, 1)
    assert report.size_recall(">%10") == pytest.approx(1.0)
    assert report.size_recall("<%2") == 0.0


def test_duplicate_and_poorly_overlapping_predictions_count_as_false_positives(tmp_path: Path):
    sample = _sample(tmp_path, "a", [(40, 40, 120, 100)])

    def predict(_image: np.ndarray) -> list[Prediction]:
        return [
            Prediction((40 / W, 40 / H, 120 / W, 100 / H), 0.95),  # doğru
            Prediction((41 / W, 41 / H, 121 / W, 101 / H), 0.90),  # aynı hedef için yinelenen
            Prediction((200 / W, 150 / H, 260 / W, 200 / H), 0.80),  # boşluğa
        ]

    report = evaluate_predictor([sample], predict)
    assert (report.true_positives, report.false_positives, report.false_negatives) == (1, 2, 0)
    assert report.precision == pytest.approx(1 / 3)


def test_low_confidence_predictions_are_ignored(tmp_path: Path):
    sample = _sample(tmp_path, "a", [(40, 40, 120, 100)])

    def predict(_image: np.ndarray) -> list[Prediction]:
        return [Prediction((40 / W, 40 / H, 120 / W, 100 / H), 0.1)]

    assert evaluate_predictor([sample], predict, conf_threshold=0.25).true_positives == 0
    assert evaluate_predictor([sample], predict, conf_threshold=0.05).true_positives == 1


def test_false_alarms_on_target_free_images_are_counted_separately(tmp_path: Path):
    negative = _sample(tmp_path, "bos", [])
    positive = _sample(tmp_path, "var", [(40, 40, 120, 100)])

    def predict(image: np.ndarray) -> list[Prediction]:
        return (
            [Prediction((0.1, 0.1, 0.3, 0.3), 0.9)]
            if image.max() == 0
            else rectangle_predictor()(image)
        )

    report = evaluate_predictor([negative, positive], predict)
    assert report.negatives == 1
    assert report.false_alarm_images == 1
    assert report.false_positives == 1


def test_latency_statistics_cover_every_image(tmp_path: Path):
    samples = [_sample(tmp_path, f"a{i}", [(40, 40, 120, 100)]) for i in range(5)]
    report = evaluate_predictor(samples, rectangle_predictor())
    assert report.mean_latency_ms >= 0.0
    assert report.p95_latency_ms >= report.mean_latency_ms * 0.0
    assert len(report.latencies_ms) == 5


def test_empty_sample_list_and_unreadable_images_are_errors(tmp_path: Path):
    with pytest.raises(ValueError, match="örnek"):
        evaluate_predictor([], rectangle_predictor())
    missing = Sample(tmp_path / "yok.png", ())
    with pytest.raises(ValueError, match="okunamadı"):
        evaluate_predictor([missing], rectangle_predictor())


# ---------------------------------------------------------------- dayanıklılık


def test_robustness_sweep_reports_each_degradation_and_the_clean_baseline_first(tmp_path: Path):
    samples = [_sample(tmp_path, f"a{i}", [(40, 40, 120, 100)]) for i in range(3)]
    predictor = rectangle_predictor(max_midtone_pixels=8000)  # güçlü kar eklenince vazgeçer
    sweep = evaluate_robustness(samples, predictor, seed=0)
    names = [name for name, _ in sweep]
    assert names[0] == "temiz"
    assert len(names) >= 5
    by_name = dict(sweep)
    assert by_name["temiz"].recall == pytest.approx(1.0)
    assert by_name["kar (güçlü)"].recall < by_name["temiz"].recall  # duyarsız tahminci çöküyor


def test_robustness_sweep_is_reproducible_for_a_seed(tmp_path: Path):
    samples = [_sample(tmp_path, f"a{i}", [(40, 40, 120, 100)]) for i in range(2)]
    a = evaluate_robustness(samples, rectangle_predictor(), seed=3)
    b = evaluate_robustness(samples, rectangle_predictor(), seed=3)
    assert [(n, r.true_positives, r.false_positives) for n, r in a] == [
        (n, r.true_positives, r.false_positives) for n, r in b
    ]


# ---------------------------------------------------------- Detector uyarlayıcısı, komut satırı


class _FakeDetector:
    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def warmup(self, *_args: Any) -> None:
        pass

    def detect(self, frame: np.ndarray, timestamp: float) -> list[Detection]:
        mask = frame.max(axis=2) > 200
        if not mask.any():
            return []
        ys, xs = np.nonzero(mask)
        return [
            Detection(
                (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)),
                0.9,
                0,
                timestamp,
            )
        ]


def test_detector_adapter_normalizes_pixel_boxes(tmp_path: Path):
    sample = _sample(tmp_path, "a", [(40, 50, 120, 110)])
    report = evaluate_predictor([sample], detector_predictor(_FakeDetector()))  # type: ignore[arg-type]
    assert report.true_positives == 1


def _split_dataset(tmp_path: Path) -> Path:
    root = tmp_path / "ds"
    for split, rects in (("val", [(40, 40, 120, 100)]), ("test", [(60, 30, 140, 90)])):
        sample = _sample(root / "images" / split, "kare_000001", rects)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        box = sample.boxes[0]
        (root / "labels" / split / "kare_000001.txt").write_text(
            f"0 {box.cx} {box.cy} {box.width} {box.height}\n", encoding="utf-8"
        )
    return root


def test_format_report_lists_the_key_numbers(tmp_path: Path):
    samples = [_sample(tmp_path, "a", [(40, 40, 120, 100)])]
    text = format_report(evaluate_predictor(samples, rectangle_predictor()))
    for needle in ("precision", "recall", "gecikme", "<%2"):
        assert needle in text


def test_cli_evaluates_the_requested_split_with_an_injected_detector(tmp_path: Path, capsys):
    root = _split_dataset(tmp_path)
    code = main(
        ["--model", "x.pt", "--dataset", str(root), "--split", "test", "--robustness"],
        detector_factory=_FakeDetector,
    )
    text = capsys.readouterr().out
    assert code == 0
    assert "recall" in text
    assert "temiz" in text  # dayanıklılık tablosu


def test_cli_reports_a_missing_split_as_an_error(tmp_path: Path, capsys):
    root = _split_dataset(tmp_path)
    assert (
        main(
            ["--model", "x.pt", "--dataset", str(root), "--split", "yok"],
            detector_factory=_FakeDetector,
        )
        == 1
    )
    assert "hata" in capsys.readouterr().err
