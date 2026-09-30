"""Detektör değerlendirmesi: boyuta göre recall, yanlış alarm, gecikme, bozulma dayanıklılığı.

    python -m yolo_data.evaluation --model model/best.pt --dataset yolo_data/data/dataset
    python -m yolo_data.evaluation --model model/best.pt --dataset ... --robustness

Yarışma için genel mAP'ten çok şu sorular önemlidir:
- **Hedef boyutuna göre recall:** kilit için hedef, kare genişliğinin en az %5'ini (güvenli: %6)
  kaplamalı; uzakta küçük kalan hedefi bulabiliyor muyuz? (kutu genişliği / görüntü genişliği)
- **Yanlış alarm:** hedefsiz karelerde (gökyüzü, bulut, kuş) kutu çıkıyor mu? Yanlış kilit
  eksi puandır.
- **Dayanıklılık:** analog gürültü, satır çizgileri, bulanıklık, JPEG altında recall ne kadar
  düşüyor?
- **Gecikme:** CPU'da kare başına süre (video ~25 FPS).

Eşleştirme: güvenine göre sıralı her tahmin, IoU eşiğini aşan en iyi eşleşmemiş gerçek kutuya
bağlanır (TP); bağlanamayan tahmin FP, bağlanmayan gerçek kutu FN olur. Yinelenen tahmin FP sayılır.
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from common.config import DetectionConfig, load_config
from yolo_data import augment_ops as ops
from yolo_data.dataset import YoloBox, parse_label_file
from yolo_data.detector import Detector
from yolo_data.images import SUPPORTED_SUFFIXES, Image8, read_image

DEFAULT_IOU_THRESHOLD = 0.5
P95 = 95

# (etiket, alt sınır, üst sınır): kutu genişliğinin görüntü genişliğine oranı
SIZE_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("<%2", 0.0, 0.02),
    ("%2-5", 0.02, 0.05),
    ("%5-10", 0.05, 0.10),
    (">%10", 0.10, math.inf),
)

Corners = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class Prediction:
    """Bir tahmin: normalize (0-1) köşe kutusu (x1, y1, x2, y2) ve güven."""

    box: Corners
    conf: float


@dataclass(frozen=True, slots=True)
class Sample:
    """Bir değerlendirme örneği: görüntü dosyası ve gerçek kutular (boş = hedefsiz)."""

    image_path: Path
    boxes: tuple[YoloBox, ...]


Predictor = Callable[[Image8], list[Prediction]]
Degradation = Callable[[Image8, np.random.Generator], Image8]


@dataclass(frozen=True, slots=True)
class BucketStats:
    """Bir boyut kovasındaki gerçek hedef sayısı ve bunların kaçının bulunduğu."""

    label: str
    ground_truth: int
    detected: int

    @property
    def recall(self) -> float:
        return self.detected / self.ground_truth if self.ground_truth else 0.0


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Değerlendirme özeti."""

    images: int
    ground_truth: int
    predictions: int
    true_positives: int
    false_positives: int
    false_negatives: int
    by_size: tuple[BucketStats, ...]
    negatives: int  # hedefsiz görüntü sayısı
    false_alarm_images: int  # bunlardan en az bir yanlış kutu çıkanlar
    latencies_ms: tuple[float, ...]

    @property
    def precision(self) -> float:
        total = self.true_positives + self.false_positives
        return self.true_positives / total if total else 0.0

    @property
    def recall(self) -> float:
        return self.true_positives / self.ground_truth if self.ground_truth else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def mean_latency_ms(self) -> float:
        return statistics.fmean(self.latencies_ms)

    @property
    def p95_latency_ms(self) -> float:
        return float(np.percentile(self.latencies_ms, P95))

    def size_recall(self, label: str) -> float:
        return next(b.recall for b in self.by_size if b.label == label)


def iou(a: Corners, b: Corners) -> float:
    """Normalize köşe kutularının IoU'su (bozuk kutular için 0)."""
    inter_w = min(a[2], b[2]) - max(a[0], b[0])
    inter_h = min(a[3], b[3]) - max(a[1], b[1])
    if inter_w <= 0 or inter_h <= 0:
        return 0.0
    intersection = inter_w * inter_h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def _corners(box: YoloBox) -> Corners:
    return (
        box.cx - box.width / 2,
        box.cy - box.height / 2,
        box.cx + box.width / 2,
        box.cy + box.height / 2,
    )


def _bucket_label(width: float) -> str:
    return next(label for label, low, high in SIZE_BUCKETS if low <= width < high)


def _match(
    predictions: Sequence[Prediction], truth: Sequence[YoloBox], iou_threshold: float
) -> tuple[int, int, list[bool]]:
    """(TP, FP, her gerçek kutunun bulunup bulunmadığı)."""
    corners = [_corners(box) for box in truth]
    matched = [False] * len(corners)
    true_positives = false_positives = 0
    for prediction in sorted(predictions, key=lambda p: -p.conf):
        candidates = [
            (value, index)
            for index, corner in enumerate(corners)
            if not matched[index] and (value := iou(prediction.box, corner)) >= iou_threshold
        ]
        if candidates:
            matched[max(candidates)[1]] = True
            true_positives += 1
        else:
            false_positives += 1
    return true_positives, false_positives, matched


def evaluate_predictor(
    samples: Sequence[Sample],
    predict: Predictor,
    *,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    conf_threshold: float = 0.25,
    transform: Callable[[Image8], Image8] | None = None,
) -> EvaluationReport:
    """Örnekleri tahminciden geçirip ölçütleri hesaplar. `transform` görüntüyü önceden bozar."""
    if not samples:
        raise ValueError("değerlendirilecek örnek yok")
    tp = fp = fn = predicted = negatives = false_alarm_images = ground_truth = 0
    counts = {label: [0, 0] for label, _, _ in SIZE_BUCKETS}
    latencies: list[float] = []
    for sample in samples:
        image = read_image(sample.image_path)
        if image is None:
            raise ValueError(f"görüntü okunamadı: {sample.image_path}")
        if transform is not None:
            image = transform(image)
        start = time.perf_counter()
        raw = predict(image)
        latencies.append((time.perf_counter() - start) * 1000.0)

        kept = [p for p in raw if p.conf >= conf_threshold]
        image_tp, image_fp, matched = _match(kept, sample.boxes, iou_threshold)
        tp, fp, predicted = tp + image_tp, fp + image_fp, predicted + len(kept)
        fn += matched.count(False)
        ground_truth += len(sample.boxes)
        for box, found in zip(sample.boxes, matched, strict=True):
            bucket = counts[_bucket_label(box.width)]
            bucket[0] += 1
            bucket[1] += found
        if not sample.boxes:
            negatives += 1
            false_alarm_images += image_fp > 0
    return EvaluationReport(
        images=len(samples),
        ground_truth=ground_truth,
        predictions=predicted,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        by_size=tuple(BucketStats(label, gt, found) for label, (gt, found) in counts.items()),
        negatives=negatives,
        false_alarm_images=false_alarm_images,
        latencies_ms=tuple(latencies),
    )


def _analog_mix(image: Image8, rng: np.random.Generator) -> Image8:
    mixed = ops.bleed_chroma(image, 3.0)
    mixed = ops.jitter_rows(mixed, 2.0, rng)
    mixed = ops.add_scanline_noise(mixed, 8.0, rng)
    mixed = ops.add_analog_noise(mixed, 15.0, rng)
    return ops.recompress_jpeg(mixed, 50)


DEGRADATIONS: tuple[tuple[str, Degradation], ...] = (
    ("temiz", lambda image, rng: image),
    ("kar (orta)", lambda image, rng: ops.add_analog_noise(image, 10.0, rng)),
    ("kar (güçlü)", lambda image, rng: ops.add_analog_noise(image, 25.0, rng)),
    ("bulanık", lambda image, rng: ops.gaussian_blur(image, 2.0)),
    ("satır gürültüsü", lambda image, rng: ops.add_scanline_noise(image, 12.0, rng)),
    ("JPEG q=30", lambda image, rng: ops.recompress_jpeg(image, 30)),
    ("analog karma", _analog_mix),
)


def _bound(degrade: Degradation, rng: np.random.Generator) -> Callable[[Image8], Image8]:
    def apply(image: Image8) -> Image8:
        return degrade(image, rng)

    return apply


def evaluate_robustness(
    samples: Sequence[Sample], predict: Predictor, *, seed: int = 0, **kwargs: Any
) -> list[tuple[str, EvaluationReport]]:
    """Aynı örnekleri sırayla bozarak tekrar değerlendirir (ilk satır bozulmamış taban çizgisi)."""
    rng = np.random.default_rng(seed)
    return [
        (name, evaluate_predictor(samples, predict, transform=_bound(degrade, rng), **kwargs))
        for name, degrade in DEGRADATIONS
    ]


def detector_predictor(detector: Detector) -> Predictor:
    """`Detector`'ı (piksel kutuları) normalize köşe kutuları döndüren tahmin işlevine uyarlar."""

    def predict(image: Image8) -> list[Prediction]:
        height, width = image.shape[:2]
        return [
            Prediction(
                (d.bbox[0] / width, d.bbox[1] / height, d.bbox[2] / width, d.bbox[3] / height),
                d.conf,
            )
            for d in detector.detect(image, 0.0)
        ]

    return predict


def format_report(report: EvaluationReport, *, iou_threshold: float = DEFAULT_IOU_THRESHOLD) -> str:
    """Raporu okunaklı metne çevirir."""
    fps = 1000.0 / report.mean_latency_ms if report.mean_latency_ms > 0 else math.inf
    lines = [
        f"görüntü: {report.images}, gerçek hedef: {report.ground_truth}, "
        f"tahmin: {report.predictions} (IoU >= {iou_threshold})",
        f"TP/FP/FN: {report.true_positives}/{report.false_positives}/{report.false_negatives} -> "
        f"precision {report.precision:.3f}, recall {report.recall:.3f}, F1 {report.f1:.3f}",
        "hedef boyutuna göre recall (kutu genişliği / görüntü genişliği):",
    ]
    lines += [
        f"  {b.label:<6} {b.detected}/{b.ground_truth}"
        + (f"  ({b.recall:.0%})" if b.ground_truth else "  (örnek yok)")
        for b in report.by_size
    ]
    lines += [
        "hedefsiz görüntülerde yanlış alarm: "
        f"{report.false_alarm_images}/{report.negatives} görüntü",
        f"gecikme: ortalama {report.mean_latency_ms:.0f} ms (~{fps:.1f} FPS), "
        f"p95 {report.p95_latency_ms:.0f} ms",
    ]
    return "\n".join(lines)


def format_robustness(sweep: list[tuple[str, EvaluationReport]]) -> str:
    lines = [f"{'bozulma':<18}{'precision':>10}{'recall':>8}{'F1':>8}"]
    lines += [f"{name:<18}{r.precision:>10.3f}{r.recall:>8.3f}{r.f1:>8.3f}" for name, r in sweep]
    return "\n".join(lines)


def load_split_samples(dataset_dir: Path, split: str, class_count: int) -> list[Sample]:
    """`split` çıktısının örneklerini okur; etiketi eksik görüntü hata verir."""
    images_dir = dataset_dir / "images" / split
    labels_dir = dataset_dir / "labels" / split
    if not images_dir.is_dir():
        raise FileNotFoundError(f"bölme klasörü yok: {images_dir}")
    samples = []
    for image in sorted(p for p in images_dir.iterdir() if p.suffix.lower() in SUPPORTED_SUFFIXES):
        label = labels_dir / f"{image.stem}.txt"
        if not label.is_file():
            raise ValueError(f"etiket dosyası yok: {label}")
        boxes, problems = parse_label_file(label, class_count)
        if problems:
            raise ValueError(f"etiket sorunu: {problems[0]}")
        samples.append(Sample(image, tuple(boxes)))
    return samples


def main(
    argv: Sequence[str] | None = None,
    detector_factory: Callable[[DetectionConfig], Any] = Detector,
) -> int:
    parser = argparse.ArgumentParser(description="Detektörü bir veri seti bölmesinde değerlendir")
    parser.add_argument("--model", required=True, help="model dosyası (ör. model/best.pt)")
    parser.add_argument("--dataset", type=Path, required=True, help="`split` çıktısı klasörü")
    parser.add_argument("--split", default="test", help="train/val/test (varsayılan: test)")
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument(
        "--iou", type=float, default=DEFAULT_IOU_THRESHOLD, help="eşleştirme IoU eşiği"
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--robustness", action="store_true", help="bozulma taraması da yap")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    base = load_config().detection
    config = DetectionConfig(
        model_path=args.model,
        conf_threshold=args.conf if args.conf is not None else base.conf_threshold,
        iou_threshold=base.iou_threshold,
        imgsz_px=args.imgsz if args.imgsz is not None else base.imgsz_px,
        device=args.device if args.device is not None else base.device,
        target_class_ids=base.target_class_ids,
        class_names=base.class_names,
    )
    try:
        samples = load_split_samples(args.dataset, args.split, len(config.class_names))
        detector = detector_factory(config)
        if hasattr(detector, "warmup"):
            detector.warmup()
        predict = detector_predictor(detector)
        options = {"iou_threshold": args.iou, "conf_threshold": config.conf_threshold}
        print(
            format_report(evaluate_predictor(samples, predict, **options), iou_threshold=args.iou)
        )
        if args.robustness:
            print("\nbozulma taraması:")
            print(
                format_robustness(evaluate_robustness(samples, predict, seed=args.seed, **options))
            )
    except (FileNotFoundError, ValueError) as exc:
        print(f"hata: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
