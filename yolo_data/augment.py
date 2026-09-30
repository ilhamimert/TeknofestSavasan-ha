"""Eğitim verisi augmentation: analog video bozulmaları + uzaklaştırma (kutular korunur).

    python -m yolo_data.augment --dataset yolo_data/data/dataset --target 2000
    python -m yolo_data.augment --dataset yolo_data/data/dataset --preview onizleme.jpg

Yalnızca **train** bölmesine yeni görüntüler eklenir; val ve test dokunulmaz kalır, yoksa
değerlendirme sahte olurdu. `--target`, veri setinin (train+val+test) augmentation sonrası toplam
görüntü sayısıdır. Üretilen dosyalar `<ad>_aug01.jpg` biçimindedir; bu ön-işleme çıktısı yeniden
bölünmemelidir (ardışık benzer kareler bölmeler arasında sızar).

Ultralytics eğitimde kendi augmentation'ını (mozaik, ölçek, HSV, çevirme) zaten uygular; buradaki
asıl değer, onda olmayan analog video bozulmalarıdır (bkz. augment_ops).
"""

from __future__ import annotations

import argparse
import dataclasses
import re
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import cv2
import numpy as np

from common.config import load_config
from yolo_data import augment_ops as ops
from yolo_data.dataset import YoloBox, parse_label_file
from yolo_data.images import SUPPORTED_SUFFIXES, Image8, read_image, write_image

DEFAULT_TARGET_TOTAL = 2000
PREVIEW_CELL_SIZE = (320, 240)  # (genişlik, yükseklik)
BOX_COLOR_BGR = (0, 220, 0)
_AUGMENTED = re.compile(r"_aug\d+$")
_FALLBACK_NOISE_SIGMA = 10.0

FloatRange = tuple[float, float]
IntRange = tuple[int, int]


@dataclass(frozen=True, slots=True)
class AugmentConfig:
    """Hangi işlem hangi olasılıkla ve hangi aralıkta uygulanır. Varsayılanlar ılımlıdır."""

    flip_probability: float = 0.5
    shrink_probability: float = 0.5  # hedefi küçültüp başka yere yapıştır (uzak hedef)
    shrink_scale: FloatRange = (0.3, 0.8)  # 1'e yakın = az küçültme; küçük = daha uzak
    brightness_contrast_probability: float = 0.8
    contrast_range: FloatRange = (0.6, 1.4)
    brightness_range: FloatRange = (-40.0, 40.0)
    blur_probability: float = 0.3
    blur_sigma: FloatRange = (0.5, 2.5)
    motion_blur_probability: float = 0.1
    motion_blur_length: IntRange = (5, 15)
    noise_probability: float = 0.7
    noise_sigma: FloatRange = (3.0, 25.0)
    scanline_probability: float = 0.4
    scanline_strength: FloatRange = (2.0, 12.0)
    jitter_probability: float = 0.25
    jitter_shift: FloatRange = (1.0, 4.0)
    chroma_bleed_probability: float = 0.3
    chroma_bleed_sigma: FloatRange = (2.0, 6.0)
    dropout_probability: float = 0.15
    dropout_bands: IntRange = (1, 3)
    dropout_band_height: IntRange = (2, 8)
    jpeg_probability: float = 0.5
    jpeg_quality: IntRange = (25, 75)

    def __post_init__(self) -> None:
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if field.name.endswith("_probability"):
                if not 0.0 <= value <= 1.0:
                    raise ValueError(f"{field.name} 0-1 arasında olmalı, gelen: {value}")
            elif isinstance(value, tuple) and value[0] > value[1]:
                raise ValueError(f"{field.name} (alt, üst) olmalı ve alt <= üst, gelen: {value}")
        low, high = self.shrink_scale
        if not (low > 0.0 and high <= 1.0):
            raise ValueError(f"shrink_scale (0, 1] içinde olmalı, gelen: {self.shrink_scale}")
        low_q, high_q = self.jpeg_quality
        if not (low_q >= 1 and high_q <= 100):
            raise ValueError(f"jpeg_quality 1-100 içinde olmalı, gelen: {self.jpeg_quality}")
        if self.dropout_bands[0] < 1 or self.dropout_band_height[0] < 1:
            raise ValueError("dropout_bands ve dropout_band_height en az 1 olmalı")


@dataclass(frozen=True, slots=True)
class Augmented:
    """Bir örneğin augmentation sonucu: yeni görüntü, kutular ve uygulanan işlemlerin adları."""

    image: Image8
    boxes: tuple[YoloBox, ...]
    applied: tuple[str, ...]


def augment_sample(
    image: Image8, boxes: Sequence[YoloBox], rng: np.random.Generator, config: AugmentConfig
) -> Augmented:
    """Tek görüntüye rastgele bir işlem zinciri uygular. Girdiyi değiştirmez.

    Sıra gerçek görüntü hattını izler: geometri → parlaklık → odak → analog bozulmalar →
    gürültü/kopma → JPEG. Hiç işlem seçilmezse, kopya üretmemek için analog gürültü uygulanır.
    """
    current, current_boxes = image, list(boxes)
    applied: list[str] = []

    def chance(probability: float) -> bool:
        return bool(rng.random() < probability)

    def between(bounds: FloatRange) -> float:
        return float(rng.uniform(*bounds))

    def integer(bounds: IntRange) -> int:
        return int(rng.integers(bounds[0], bounds[1] + 1))

    if chance(config.flip_probability):
        current, current_boxes = ops.flip_horizontal(current, current_boxes)
        applied.append("flip")
    if len(current_boxes) == 1 and chance(config.shrink_probability):
        scale = between(config.shrink_scale)
        current, current_boxes = ops.shrink_target(
            current, current_boxes, scale, rng.random(), rng.random()
        )
        applied.append("shrink_target")
    if chance(config.brightness_contrast_probability):
        current = ops.adjust_brightness_contrast(
            current, between(config.contrast_range), between(config.brightness_range)
        )
        applied.append("brightness_contrast")
    if chance(config.blur_probability):
        current = ops.gaussian_blur(current, between(config.blur_sigma))
        applied.append("blur")
    elif chance(config.motion_blur_probability):
        current = ops.motion_blur(
            current, integer(config.motion_blur_length), between((-15.0, 15.0))
        )
        applied.append("motion_blur")
    if chance(config.chroma_bleed_probability):
        current = ops.bleed_chroma(current, between(config.chroma_bleed_sigma))
        applied.append("chroma_bleed")
    if chance(config.jitter_probability):
        current = ops.jitter_rows(current, between(config.jitter_shift), rng)
        applied.append("row_jitter")
    if chance(config.scanline_probability):
        current = ops.add_scanline_noise(current, between(config.scanline_strength), rng)
        applied.append("scanline_noise")
    if chance(config.noise_probability):
        current = ops.add_analog_noise(current, between(config.noise_sigma), rng)
        applied.append("analog_noise")
    if chance(config.dropout_probability):
        current = ops.add_signal_dropout(
            current, integer(config.dropout_bands), integer(config.dropout_band_height), rng
        )
        applied.append("signal_dropout")
    if chance(config.jpeg_probability):
        current = ops.recompress_jpeg(current, integer(config.jpeg_quality))
        applied.append("jpeg")

    if not applied:
        current = ops.add_analog_noise(current, _FALLBACK_NOISE_SIGMA, rng)
        applied.append("analog_noise")
    return Augmented(current, tuple(current_boxes), tuple(applied))


@dataclass(frozen=True, slots=True)
class AugmentReport:
    """Veri seti augmentation'ının özeti."""

    original_train: int
    generated: int
    train_total: int
    dataset_total: int
    transforms: tuple[tuple[str, int], ...]  # (işlem adı, kaç üretimde kullanıldı)


def _split_images(dataset_dir: Path, split: str) -> list[Path]:
    folder = dataset_dir / "images" / split
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED_SUFFIXES)


def _train_sources(dataset_dir: Path) -> list[Path]:
    """Etiketi olan, daha önce üretilmemiş train görüntüleri."""
    labels = dataset_dir / "labels" / "train"
    return [
        p
        for p in _split_images(dataset_dir, "train")
        if not _AUGMENTED.search(p.stem) and (labels / f"{p.stem}.txt").is_file()
    ]


def _format_label(boxes: Sequence[YoloBox]) -> str:
    return "".join(
        f"{b.class_id} {b.cx:.6f} {b.cy:.6f} {b.width:.6f} {b.height:.6f}\n" for b in boxes
    )


def _load_sample(
    image_path: Path, label_path: Path, class_count: int
) -> tuple[Image8, list[YoloBox]]:
    image = read_image(image_path)
    if image is None:
        raise ValueError(f"görüntü okunamadı: {image_path}")
    boxes, problems = parse_label_file(label_path, class_count)
    if problems:
        raise ValueError(f"etiket sorunu, augmentation yapılmaz: {problems[0]}")
    return image, boxes


def remove_augmented(dataset_dir: Path) -> int:
    """Önceki augmentation'ın ürettiği görüntü ve etiketleri siler; silinen dosya sayısını döner."""
    removed = 0
    for kind in ("images", "labels"):
        folder = dataset_dir / kind / "train"
        if folder.is_dir():
            for path in folder.iterdir():
                if path.is_file() and _AUGMENTED.search(path.stem):
                    path.unlink()
                    removed += 1
    return removed


def augment_dataset(
    dataset_dir: Path,
    class_count: int,
    *,
    target_total: int = DEFAULT_TARGET_TOTAL,
    seed: int = 0,
    config: AugmentConfig | None = None,
) -> AugmentReport:
    """Train bölmesine, veri seti toplamı `target_total` olana dek augmentation görüntüsü ekler."""
    cfg = config if config is not None else AugmentConfig()
    sources = _train_sources(dataset_dir)
    if not sources:
        raise ValueError(f"etiketli train görüntüsü bulunamadı: {dataset_dir / 'images' / 'train'}")
    if any(_AUGMENTED.search(p.stem) for p in _split_images(dataset_dir, "train")):
        raise FileExistsError("önceki augmentation dosyaları var; `--clean` ile silin")

    dataset_total = sum(len(_split_images(dataset_dir, s)) for s in ("train", "val", "test"))
    need = max(0, target_total - dataset_total)
    order = np.random.default_rng(seed).permutation(len(sources))
    used: Counter[str] = Counter()
    for i in range(need):
        source = sources[int(order[i % len(sources)])]
        variant = i // len(sources) + 1
        label_path = dataset_dir / "labels" / "train" / f"{source.stem}.txt"
        image, boxes = _load_sample(source, label_path, class_count)
        result = augment_sample(image, boxes, np.random.default_rng([seed, i]), cfg)
        stem = f"{source.stem}_aug{variant:02d}"
        write_image(source.with_name(f"{stem}.jpg"), result.image)
        (dataset_dir / "labels" / "train" / f"{stem}.txt").write_text(
            _format_label(result.boxes), encoding="utf-8"
        )
        used.update(result.applied)
    return AugmentReport(
        original_train=len(sources),
        generated=need,
        train_total=len(sources) + need,
        dataset_total=dataset_total + need,
        transforms=tuple(sorted(used.items())),
    )


def _draw(image: Image8, boxes: Sequence[YoloBox], caption: str | None = None) -> Image8:
    cell = cv2.resize(image, PREVIEW_CELL_SIZE, interpolation=cv2.INTER_AREA)
    width, height = PREVIEW_CELL_SIZE
    for box in boxes:
        corner1 = (
            round((box.cx - box.width / 2) * width),
            round((box.cy - box.height / 2) * height),
        )
        corner2 = (
            round((box.cx + box.width / 2) * width),
            round((box.cy + box.height / 2) * height),
        )
        cv2.rectangle(cell, corner1, corner2, BOX_COLOR_BGR, 1)
    if caption:
        cv2.putText(
            cell, caption, (4, height - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1
        )
    return cast("Image8", cell)


def make_preview(
    dataset_dir: Path,
    path: Path,
    *,
    count: int = 6,
    seed: int = 0,
    config: AugmentConfig | None = None,
) -> None:
    """Orijinal | augmentation yan yana bir önizleme sayfası yazar (kutular yeşil çizilir)."""
    cfg = config if config is not None else AugmentConfig()
    sources = _train_sources(dataset_dir)
    if not sources:
        raise ValueError(f"etiketli train görüntüsü bulunamadı: {dataset_dir / 'images' / 'train'}")
    order = np.random.default_rng(seed).permutation(len(sources))[:count]
    rows = []
    for k, index in enumerate(order):
        source = sources[int(index)]
        label_path = dataset_dir / "labels" / "train" / f"{source.stem}.txt"
        image, boxes = _load_sample(source, label_path, class_count=_PREVIEW_MAX_CLASSES)
        result = augment_sample(image, boxes, np.random.default_rng([seed, k]), cfg)
        caption = ", ".join(result.applied)
        rows.append(np.hstack([_draw(image, boxes), _draw(result.image, result.boxes, caption)]))
    write_image(path, np.vstack(rows))


_PREVIEW_MAX_CLASSES = 1000  # önizleme sınıf sayısını doğrulamaz, yalnızca kutuları çizer


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train bölmesine augmentation görüntüleri ekler")
    parser.add_argument(
        "--dataset", type=Path, required=True, help="`split` çıktısı (images/train ...)"
    )
    parser.add_argument(
        "--target", type=int, default=DEFAULT_TARGET_TOTAL, help="veri seti toplam görüntü hedefi"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--clean", action="store_true", help="önceki augmentation'ı silip yeniden üret"
    )
    parser.add_argument(
        "--preview", type=Path, default=None, help="veri setini değiştirmeden önizleme yaz"
    )
    parser.add_argument(
        "--classes", nargs="+", default=None, help="sınıf adları (varsayılan: ayarlardan)"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    class_count = len(args.classes) if args.classes else len(load_config().detection.class_names)
    try:
        if args.preview is not None:
            make_preview(args.dataset, args.preview, seed=args.seed)
            print(f"önizleme yazıldı: {args.preview}")
            return 0
        if args.clean:
            print(f"önceki augmentation silindi: {remove_augmented(args.dataset)} dosya")
        report = augment_dataset(
            args.dataset, class_count, target_total=args.target, seed=args.seed
        )
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"hata: {exc}", file=sys.stderr)
        return 1
    usage = ", ".join(f"{name} {count}" for name, count in report.transforms)
    print(
        f"{report.generated} görüntü üretildi (train {report.original_train} -> "
        f"{report.train_total}, veri seti toplamı {report.dataset_total}); "
        f"işlemler: {usage or 'yok'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
