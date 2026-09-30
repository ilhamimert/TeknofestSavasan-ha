"""YOLO veri seti doğrulama, bölme ve `data.yaml` üretimi.

Beklenen biçim (LabelImg "YOLO" modu): her görüntünün yanında aynı adlı `.txt`; her satır
`sınıf cx cy genişlik yükseklik` ve değerler görüntü boyutuna oranlanmış (0-1). Boş `.txt`
"içinde hedef yok" (negatif örnek) demektir. LabelImg ayrıca sınıf sırasını `classes.txt`'e yazar.

Bölme **sızıntısızdır**: bir videodan çıkarılan ardışık kareler birbirine çok benzer; rastgele
bölünürse aynı sahne hem eğitimde hem doğrulamada olur ve mAP olduğundan yüksek çıkar. Bu yüzden
`<önek>_<6 haneli no>` adlı kareler (bkz. frames.py) tek grup sayılır ve bir grup tek bölmeye girer.
"""

from __future__ import annotations

import math
import re
import shutil
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from yolo_data.images import SUPPORTED_SUFFIXES, image_size

SMALL_BOX_WIDTH = 0.05  # şartnamedeki %5 kilit eşiği: bundan dar kutular kilit için yetersiz
BOUNDS_TOLERANCE = 1e-3  # etiket aracının yuvarlama taşmaları (ör. 1.0000002) kabul edilir
WIDTH_PERCENTILES = (5, 25, 50, 75, 95)
MIN_RECOMMENDED_IMAGES = 100
CLASS_IMBALANCE_RATIO = 0.1
SPLIT_NAMES = ("train", "val", "test")
IGNORED_TEXT_FILES = frozenset({"classes.txt"})
MAX_LISTED_EXAMPLES = 3
RATIO_TOLERANCE = 1e-6

_GROUP_PATTERN = re.compile(r"^(?P<group>.+)_\d{6}$")


@dataclass(frozen=True, slots=True)
class YoloBox:
    """Normalize (0-1) YOLO kutusu: merkez, genişlik, yükseklik."""

    class_id: int
    cx: float
    cy: float
    width: float
    height: float


def _parse_line(line: str, class_count: int) -> YoloBox | str:
    """Geçerli kutu ya da sorun açıklaması döndürür."""
    parts = line.split()
    if len(parts) != 5:
        return f"5 değer olmalı (sınıf cx cy genişlik yükseklik), gelen: {len(parts)}"
    try:
        class_id = int(parts[0])
        values = [float(p) for p in parts[1:]]
    except ValueError:
        return f"sınıf numarası tam, diğerleri sayı olmalı: {line!r}"
    if not all(math.isfinite(v) for v in values):
        return "koordinatlar sonlu sayı olmalı"
    if not 0 <= class_id < class_count:
        return f"sınıf {class_id} geçersiz (0-{class_count - 1} olmalı)"
    cx, cy, width, height = values
    if not all(0.0 <= v <= 1.0 for v in values):
        return "değerler [0, 1] aralığında olmalı (piksel değil, oran)"
    if width <= 0.0 or height <= 0.0:
        return "genişlik ve yükseklik pozitif olmalı"
    half_w, half_h = width / 2.0, height / 2.0
    if (
        min(cx - half_w, cy - half_h) < -BOUNDS_TOLERANCE
        or max(cx + half_w, cy + half_h) > 1.0 + BOUNDS_TOLERANCE
    ):
        return "kutu görüntüden taşıyor"
    return YoloBox(class_id, cx, cy, width, height)


def parse_label_file(path: Path, class_count: int) -> tuple[list[YoloBox], list[str]]:
    """Etiket dosyasını okur: (geçerli kutular, "dosya:satır: açıklama" biçiminde sorunlar)."""
    boxes: list[YoloBox] = []
    problems: list[str] = []
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parsed = _parse_line(line, class_count)
        if isinstance(parsed, YoloBox):
            boxes.append(parsed)
        else:
            problems.append(f"{path.name}:{number}: {parsed}")
    return boxes, problems


@dataclass(frozen=True, slots=True)
class DatasetReport:
    """Veri seti taramasının özeti. `problems` düzeltilmeli, `warnings` bilgilendirir."""

    images: int
    labeled: int  # etiket dosyası olan görüntü (boş dahil)
    negatives: int  # etiket dosyası boş (hedef yok) olan görüntü
    missing_labels: int
    orphan_labels: int
    invalid_lines: int
    boxes: int
    boxes_per_class: tuple[int, ...]
    width_percentiles: tuple[float, ...]  # kutu genişliğinin görüntüye oranı: p5,p25,p50,p75,p95
    small_box_fraction: float  # genişliği SMALL_BOX_WIDTH'ten dar kutuların oranı
    problems: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.problems


def _list_images(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )


def _classes_file_problem(labels_dir: Path, class_names: Sequence[str]) -> str | None:
    """LabelImg'in yazdığı classes.txt beklenen sınıf sırasıyla uyuşuyor mu."""
    path = labels_dir / "classes.txt"
    if not path.is_file():
        return None
    found = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if found == list(class_names):
        return None
    expected = list(class_names)
    return (
        f"classes.txt sınıfları {found}, beklenen {expected} ile uyuşmuyor (sınıf sırası bozulur)"
    )


def _size_warning(images: list[Path], problems: list[str]) -> str | None:
    sizes: Counter[tuple[int, int]] = Counter()
    for image in images:
        try:
            sizes[image_size(image)] += 1
        except ValueError:
            problems.append(f"{image.name}: görüntü okunamadı")
    if len(sizes) <= 1:
        return None
    listing = ", ".join(f"{w}x{h} ({n})" for (w, h), n in sizes.most_common(MAX_LISTED_EXAMPLES))
    return f"{len(sizes)} farklı görüntü boyutu var: {listing}"


def _examples(names: list[str]) -> str:
    extra = (
        f" ve {len(names) - MAX_LISTED_EXAMPLES} tane daha"
        if len(names) > MAX_LISTED_EXAMPLES
        else ""
    )
    return ", ".join(names[:MAX_LISTED_EXAMPLES]) + extra


def scan_dataset(
    images_dir: Path, class_names: Sequence[str], labels_dir: Path | None = None
) -> DatasetReport:
    """Görüntü ve etiketleri tarar; bozuk etiketleri, yetim dosyaları ve istatistikleri raporlar."""
    if not images_dir.is_dir():
        raise FileNotFoundError(images_dir)
    labels_dir = labels_dir if labels_dir is not None else images_dir
    images = _list_images(images_dir)
    problems: list[str] = []
    warnings: list[str] = []
    if not images:
        problems.append(f"görüntü bulunamadı: {images_dir}")
    if (mismatch := _classes_file_problem(labels_dir, class_names)) is not None:
        problems.append(mismatch)

    boxes: list[YoloBox] = []
    missing: list[str] = []
    negatives = labeled = invalid = 0
    for image in images:
        label = labels_dir / f"{image.stem}.txt"
        if not label.is_file():
            missing.append(image.name)
            continue
        labeled += 1
        found, issues = parse_label_file(label, len(class_names))
        boxes += found
        problems += issues
        invalid += len(issues)
        negatives += not found and not issues

    stems = {image.stem for image in images}
    orphans = sorted(
        p.name
        for p in labels_dir.glob("*.txt")
        if p.name not in IGNORED_TEXT_FILES and p.stem not in stems
    )
    problems += [f"{name}: bu etiketin görüntüsü yok" for name in orphans]
    if missing:
        warnings.append(
            f"{len(missing)} görüntünün etiketi yok (arka plan sayılır): {_examples(missing)}"
        )
    if (size_note := _size_warning(images, problems)) is not None:
        warnings.append(size_note)
    widths = np.array([b.width for b in boxes])
    per_class = tuple(sum(b.class_id == i for b in boxes) for i in range(len(class_names)))
    warnings += _statistics_warnings(labeled, per_class)

    return DatasetReport(
        images=len(images),
        labeled=labeled,
        negatives=negatives,
        missing_labels=len(missing),
        orphan_labels=len(orphans),
        invalid_lines=invalid,
        boxes=len(boxes),
        boxes_per_class=per_class,
        width_percentiles=tuple(float(v) for v in np.percentile(widths, WIDTH_PERCENTILES))
        if widths.size
        else (),
        small_box_fraction=float(np.mean(widths < SMALL_BOX_WIDTH)) if widths.size else 0.0,
        problems=tuple(problems),
        warnings=tuple(warnings),
    )


def _statistics_warnings(labeled: int, per_class: tuple[int, ...]) -> list[str]:
    notes = []
    if 0 < labeled < MIN_RECOMMENDED_IMAGES:
        notes.append(
            f"yalnızca {labeled} etiketli görüntü var; güvenilir eğitim için "
            f"en az {MIN_RECOMMENDED_IMAGES}+ önerilir"
        )
    if sum(per_class) == 0 and labeled:
        notes.append("hiç kutu yok: bütün etiketler boş")
    if (
        len(per_class) > 1
        and max(per_class) > 0
        and min(per_class) / max(per_class) < CLASS_IMBALANCE_RATIO
    ):
        notes.append(f"sınıflar dengesiz: {per_class}")
    return notes


def group_of(stem: str) -> str:
    """Bölme grubu: `<önek>_<6 hane>` adlı kareler önekle gruplanır, diğerleri tek başınadır."""
    match = _GROUP_PATTERN.match(stem)
    return match.group("group") if match else stem


@dataclass(frozen=True, slots=True)
class SplitReport:
    """Bölmenin özeti. splits: (ad, görüntü sayısı, grup sayısı)."""

    splits: tuple[tuple[str, int, int], ...]
    total_images: int
    unlabeled_excluded: int
    warnings: tuple[str, ...]
    negatives_added: int = 0


def _validate_ratios(ratios: Sequence[float]) -> tuple[float, float, float]:
    if len(ratios) != len(SPLIT_NAMES) or any(r < 0 for r in ratios):
        raise ValueError(
            f"bölme oranları {len(SPLIT_NAMES)} negatif olmayan sayı olmalı, gelen: {tuple(ratios)}"
        )
    if abs(sum(ratios) - 1.0) > RATIO_TOLERANCE or ratios[0] <= 0:
        raise ValueError(
            f"bölme oranlarının toplamı 1 olmalı ve train oranı > 0 olmalı, gelen: {tuple(ratios)}"
        )
    return ratios[0], ratios[1], ratios[2]


def _assign_groups(
    groups: dict[str, list[tuple[Path, Path | None]]], ratios: tuple[float, float, float], seed: int
) -> dict[str, list[str]]:
    """Grupları, hedef orandan en çok geride kalan bölmeye atar (büyük gruplar önce)."""
    names = sorted(groups)
    order = np.random.default_rng(seed).permutation(len(names))
    shuffled = [names[i] for i in order]
    shuffled.sort(
        key=lambda name: -len(groups[name])
    )  # kararlı sıralama: eşitlikte rastgele sıra korunur
    total = sum(len(pairs) for pairs in groups.values())
    active = [i for i, ratio in enumerate(ratios) if ratio > 0]
    counts = [0, 0, 0]
    assignment: dict[str, list[str]] = {name: [] for name in SPLIT_NAMES}
    for name in shuffled:
        target = max(active, key=lambda i: ratios[i] * total - counts[i])
        assignment[SPLIT_NAMES[target]].append(name)
        counts[target] += len(groups[name])
    return assignment


def _copy_pair(image: Path, label: Path | None, out_dir: Path, split: str) -> None:
    """Görüntüyü ve etiketini YOLO düzenine kopyalar; etiket yoksa boş etiket yazar (negatif)."""
    image_target = out_dir / "images" / split / image.name
    label_target = out_dir / "labels" / split / f"{image.stem}.txt"
    image_target.parent.mkdir(parents=True, exist_ok=True)
    label_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image, image_target)
    if label is None:
        label_target.write_text("", encoding="utf-8")
    else:
        shutil.copy2(label, label_target)


def split_dataset(
    images_dir: Path,
    out_dir: Path,
    *,
    ratios: Sequence[float] = (0.7, 0.2, 0.1),
    seed: int = 0,
    labels_dir: Path | None = None,
    unlabeled_as_negative: bool = False,
) -> SplitReport:
    """Etiketli görüntüleri sızıntısız olarak train/val/test'e böler (YOLO klasör düzeni).

    `unlabeled_as_negative` açıksa etiket dosyası olmayan görüntüler hedefsiz (negatif) örnek olarak
    boş etiketle eklenir; kapalıyken unutulmuş etiketler yanlışlıkla negatife dönmesin diye atlanır.
    """
    parsed = _validate_ratios(ratios)
    labels_dir = labels_dir if labels_dir is not None else images_dir
    pairs: list[tuple[Path, Path | None]] = []
    unlabeled = negatives = 0
    for image in _list_images(images_dir):
        label = labels_dir / f"{image.stem}.txt"
        if label.is_file():
            pairs.append((image, label))
        elif unlabeled_as_negative:
            pairs.append((image, None))
            negatives += 1
        else:
            unlabeled += 1
    if not pairs:
        raise ValueError(f"etiketli görüntü bulunamadı: {images_dir}")
    if (out_dir / "images").exists():
        raise FileExistsError(f"çıktı klasörü zaten dolu (üzerine yazılmaz): {out_dir}")

    groups: dict[str, list[tuple[Path, Path | None]]] = {}
    for image, label_file in pairs:
        groups.setdefault(group_of(image.stem), []).append((image, label_file))
    assignment = _assign_groups(groups, parsed, seed)
    if parsed[1] > 0 and not assignment["val"]:
        raise ValueError(
            f"val bölmesi boş kalıyor ({len(groups)} grup var): daha fazla görüntü/video ekleyin "
            "ya da --ratios ile val oranını 0 yapıp yalnızca train kullanın"
        )

    summary, warnings = [], []
    for split, ratio in zip(SPLIT_NAMES, parsed, strict=True):
        if ratio <= 0:
            continue
        members = [pair for name in assignment[split] for pair in groups[name]]
        for image, label_file in members:
            _copy_pair(image, label_file, out_dir, split)
        summary.append((split, len(members), len(assignment[split])))
        if not members:
            warnings.append(f"{split} bölmesi boş: veri çok az ya da gruplar çok büyük")
    return SplitReport(tuple(summary), len(pairs), unlabeled, tuple(warnings), negatives)


def write_data_yaml(path: Path, class_names: Sequence[str], *, with_test: bool = True) -> None:
    """Ultralytics `data.yaml` yazar. Yollar dosyanın bulunduğu klasöre göredir (taşınabilir)."""
    if not class_names:
        raise ValueError("en az bir sınıf adı gerekli")
    data: dict[str, object] = {"train": "images/train", "val": "images/val"}
    if with_test:
        data["test"] = "images/test"
    data["nc"] = len(class_names)
    data["names"] = dict(enumerate(class_names))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
