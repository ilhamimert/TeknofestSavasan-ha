"""Veri seti hazırlık aracı: video → kare, etiket doğrulama, sızıntısız bölme.

    python -m yolo_data.prepare extract video1.mp4 video2.mp4 --out yolo_data/data/raw --every 30
    # kareleri LabelImg ile etiketleyin (YOLO biçimi, sınıf: talon), sonra:
    python -m yolo_data.prepare check --images yolo_data/data/raw
    python -m yolo_data.prepare split --images yolo_data/data/raw --out yolo_data/data/dataset

`split`, etiketlerde sorun varsa çalışmaz (bozuk etiketle bölmek, sorunu eğitime taşır).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from common.config import load_config
from yolo_data.dataset import (
    SMALL_BOX_WIDTH,
    DatasetReport,
    scan_dataset,
    split_dataset,
    write_data_yaml,
)
from yolo_data.frames import (
    DEFAULT_EVERY_N,
    DEFAULT_JPEG_QUALITY,
    DEFAULT_MIN_DIFFERENCE,
    DEFAULT_MIN_SHARPNESS,
    extract_frames,
)

MAX_PRINTED_PROBLEMS = 20
PERCENTILE_LABELS = ("p5", "p25", "medyan", "p75", "p95")


def format_dataset_report(report: DatasetReport, class_names: Sequence[str]) -> str:
    """Tarama raporunu okunaklı metne çevirir."""
    classes = ", ".join(
        f"{name}: {count}" for name, count in zip(class_names, report.boxes_per_class, strict=True)
    )
    lines = [
        f"görüntü: {report.images} (etiketli {report.labeled}, negatif {report.negatives}, "
        f"etiketsiz {report.missing_labels})",
        f"kutu: {report.boxes} ({classes})",
    ]
    if report.width_percentiles:
        shares = ", ".join(
            f"{label} {value:.1%}"
            for label, value in zip(PERCENTILE_LABELS, report.width_percentiles, strict=True)
        )
        lines.append(f"kutu genişliği (görüntüye oran): {shares}")
        lines.append(
            f"şartname kilit eşiği (%{SMALL_BOX_WIDTH:.0%}) altında dar kutu oranı: "
            f"{report.small_box_fraction:.0%}"
        )
    lines += [f"uyarı: {warning}" for warning in report.warnings]
    lines += [f"SORUN: {problem}" for problem in report.problems[:MAX_PRINTED_PROBLEMS]]
    hidden = len(report.problems) - MAX_PRINTED_PROBLEMS
    if hidden > 0:
        lines.append(f"... ve {hidden} sorun daha")
    lines.append(
        "sonuç: sorun yok" if report.ok else f"sonuç: {len(report.problems)} sorun bulundu"
    )
    return "\n".join(lines)


def _class_names(args: argparse.Namespace) -> tuple[str, ...]:
    return tuple(args.classes) if args.classes else load_config().detection.class_names


def _run_extract(args: argparse.Namespace) -> int:
    for video in args.videos:
        report = extract_frames(
            video,
            args.out,
            every_n=args.every,
            min_sharpness=args.min_sharpness,
            min_difference=args.min_difference,
            max_frames=args.max_frames,
            jpeg_quality=args.quality,
        )
        skipped = f"bulanık {report.skipped_blurry}, tekrar {report.skipped_static} atlandı"
        print(
            f"{video.name}: {report.frames_read} kare okundu, {len(report.saved)} kare kaydedildi "
            f"({skipped}) -> {args.out}"
        )
    return 0


def _run_check(args: argparse.Namespace) -> int:
    names = _class_names(args)
    report = scan_dataset(args.images, names, args.labels)
    print(format_dataset_report(report, names))
    return 0 if report.ok else 1


def _run_split(args: argparse.Namespace) -> int:
    names = _class_names(args)
    report = scan_dataset(args.images, names, args.labels)
    if not report.ok:
        raise ValueError(
            "etiketlerde sorun var; önce `check` ile düzeltin:\n" + "\n".join(report.problems[:5])
        )
    result = split_dataset(
        args.images,
        args.out,
        ratios=args.ratios,
        seed=args.seed,
        labels_dir=args.labels,
        unlabeled_as_negative=args.unlabeled_as_negative,
    )
    has_test = any(name == "test" and count > 0 for name, count, _ in result.splits)
    write_data_yaml(args.out / "data.yaml", names, with_test=has_test)
    shares = ", ".join(
        f"{name} {count} görüntü ({groups} grup)" for name, count, groups in result.splits
    )
    print(
        f"bölme (seed {args.seed}): {shares}; toplam {result.total_images}, "
        f"etiketsiz hariç {result.unlabeled_excluded}"
    )
    if result.negatives_added:
        print(f"etiketsiz görüntüler negatif olarak eklendi: {result.negatives_added}")
    for warning in result.warnings:
        print(f"uyarı: {warning}")
    print(f"data.yaml: {args.out / 'data.yaml'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Veri seti hazırlık aracı")
    commands = parser.add_subparsers(dest="command", required=True)

    extract = commands.add_parser("extract", help="videodan kare çıkar")
    extract.add_argument("videos", nargs="+", type=Path)
    extract.add_argument("--out", type=Path, required=True, help="karelerin yazılacağı klasör")
    extract.add_argument("--every", type=int, default=DEFAULT_EVERY_N, help="her N karede bir")
    extract.add_argument(
        "--min-sharpness", type=float, default=DEFAULT_MIN_SHARPNESS, help="0 = kapalı"
    )
    extract.add_argument(
        "--min-difference", type=float, default=DEFAULT_MIN_DIFFERENCE, help="0 = kapalı"
    )
    extract.add_argument("--max-frames", type=int, default=None, help="video başına en çok kare")
    extract.add_argument(
        "--quality", type=int, default=DEFAULT_JPEG_QUALITY, help="JPEG kalitesi 1-100"
    )
    extract.set_defaults(handler=_run_extract)

    check = commands.add_parser("check", help="görüntü ve etiketleri doğrula")
    split = commands.add_parser("split", help="sızıntısız train/val/test bölmesi ve data.yaml")
    for sub in (check, split):
        sub.add_argument("--images", type=Path, required=True, help="görüntü klasörü")
        sub.add_argument(
            "--labels",
            type=Path,
            default=None,
            help="etiket klasörü (varsayılan: görüntülerle aynı)",
        )
        sub.add_argument(
            "--classes", nargs="+", default=None, help="sınıf adları (varsayılan: ayarlardan)"
        )
    check.set_defaults(handler=_run_check)
    split.add_argument(
        "--out", type=Path, required=True, help="bölünmüş veri setinin yazılacağı klasör"
    )
    split.add_argument(
        "--ratios", nargs=3, type=float, default=(0.7, 0.2, 0.1), metavar=("TRAIN", "VAL", "TEST")
    )
    split.add_argument("--seed", type=int, default=0)
    split.add_argument(
        "--unlabeled-as-negative",
        action="store_true",
        help="etiket dosyası olmayan görüntüleri hedefsiz (negatif) örnek say",
    )
    split.set_defaults(handler=_run_split)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.handler(args))
    except (FileNotFoundError, FileExistsError, RuntimeError, ValueError) as exc:
        print(f"hata: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
