"""Eğitim: Ultralytics YOLO ince ayarı, eğitim öncesi veri doğrulaması ve model dışa aktarma.

    python -m yolo_data.train --data yolo_data/data/dataset/data.yaml --epochs 100

CPU'da çok yavaştır (bu makinede yolo11s çıkarımı bile 640'ta 4,4 FPS); eğitimi GPU'lu bir ortamda
(Colab/Kaggle) çalıştırın, bkz. docs/egitim-colab.md. Betik şunları garanti eder:

- Eğitimden önce veri seti doğrulanır (bozuk etiketle saatlerce GPU yakılmaz).
- `best.pt`, eğitim ayarlarını/metrikleri/veri sayılarını/sürümleri yazan `best.json` ile birlikte
  `model/`'e kopyalanır; önceki model ezilmez, zaman damgalı yedeğe alınır.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from yolo_data.dataset import scan_dataset
from yolo_data.images import SUPPORTED_SUFFIXES

logger = logging.getLogger(__name__)

DEVICE_PATTERN = re.compile(r"^\d+(,\d+)*$")
MAX_REPORTED_PROBLEMS = 3
GIT_TIMEOUT_S = 5
REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Eğitim ayarları. `batch = -1` Ultralytics'in otomatik batch seçimidir."""

    data: Path
    model: str = "yolo11s.pt"
    epochs: int = 100
    imgsz: int = 640
    batch: int = 16
    device: str = "auto"
    workers: int = 4
    patience: int = 30
    seed: int = 0
    project: Path = Path("runs/train")
    name: str = "talon"
    export_dir: Path | None = Path("model")
    plots: bool = True

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.imgsz < 1:
            raise ValueError("epochs ve imgsz >= 1 olmalı")
        if self.batch == 0 or self.batch < -1:
            raise ValueError("batch >= 1 ya da -1 (otomatik) olmalı")
        if self.workers < 0 or self.patience < 0:
            raise ValueError("workers ve patience >= 0 olmalı")


@dataclass(frozen=True, slots=True)
class DatasetCheck:
    """`data.yaml` ve veri seti doğrulamasının sonucu."""

    train_images: int
    val_images: int
    class_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TrainResult:
    """Eğitimin çıktıları."""

    best_weights: Path
    exported: Path | None
    metrics: dict[str, float]
    device: str


def resolve_device(device: str, *, cuda_available: bool) -> str:
    """`auto` -> GPU varsa "0", yoksa "cpu"; "cpu" ve "0", "0,1" gibi GPU listeleri aynen geçer."""
    if device == "auto":
        return "0" if cuda_available else "cpu"
    if device == "cpu" or DEVICE_PATTERN.match(device):
        return device
    raise ValueError(f"bilinmeyen cihaz: {device!r} (auto, cpu, 0, 0,1 ...)")


def _class_names(spec: dict[str, Any]) -> tuple[str, ...]:
    names = spec.get("names")
    if isinstance(names, dict):
        return tuple(str(names[key]) for key in sorted(names))
    if isinstance(names, list):
        return tuple(str(name) for name in names)
    raise ValueError("data.yaml: `names` (sınıf adları) eksik")


def _labels_dir_for(images_dir: Path, split: str) -> Path:
    """Ultralytics gibi: yoldaki son `images` parçasını `labels` ile değiştirir."""
    parts = list(images_dir.parts)
    indexes = [i for i, part in enumerate(parts) if part == "images"]
    if not indexes:
        raise ValueError(
            f"data.yaml: {split} yolunda `images` klasörü yok; Ultralytics etiketleri "
            f"`images` -> `labels` değiştirerek arar: {images_dir}"
        )
    parts[indexes[-1]] = "labels"
    return Path(*parts)


def _split_images_dir(data: Path, spec: dict[str, Any], split: str) -> Path:
    """Bölmenin görüntü klasörü; Ultralytics gibi varsa `path` anahtarına göre çözülür."""
    if split not in spec:
        raise ValueError(f"data.yaml: `{split}` yolu yok")
    entry = spec[split]
    if not isinstance(entry, str):
        raise ValueError(f"data.yaml: `{split}` bir klasör yolu olmalı (liste ya da dosya değil)")
    root = (data.parent / str(spec["path"])) if spec.get("path") else data.parent
    return (root / entry).resolve()


def _check_split(images_dir: Path, split: str, class_names: tuple[str, ...]) -> int:
    """Bölmenin görüntülerini ve etiketlerini doğrular; görüntü sayısını döndürür."""
    images = (
        [p for p in images_dir.iterdir() if p.suffix.lower() in SUPPORTED_SUFFIXES]
        if images_dir.is_dir()
        else []
    )
    if not images:
        raise ValueError(f"data.yaml: {split} bölmesi boş ya da yok: {images_dir}")
    report = scan_dataset(images_dir, class_names, _labels_dir_for(images_dir, split))
    if not report.ok:
        first = "; ".join(report.problems[:MAX_REPORTED_PROBLEMS])
        raise ValueError(f"{split} bölmesinde etiket sorunu ({len(report.problems)}): {first}")
    return len(images)


def check_dataset_yaml(data: Path) -> DatasetCheck:
    """data.yaml'ı ve train/val bölmelerini doğrular; sorun varsa eğitimden önce hata verir."""
    if not data.is_file():
        raise FileNotFoundError(f"data.yaml bulunamadı: {data}")
    spec = yaml.safe_load(data.read_text(encoding="utf-8")) or {}
    names = _class_names(spec)
    if spec.get("nc") is not None and spec["nc"] != len(names):
        raise ValueError(f"data.yaml: nc={spec['nc']} ama {len(names)} sınıf adı var")
    counts = {
        split: _check_split(_split_images_dir(data, spec, split), split, names)
        for split in ("train", "val")
    }
    return DatasetCheck(counts["train"], counts["val"], names)


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _default_factory(weights: str) -> Any:
    from ultralytics.models import YOLO  # ağır import: yalnızca gerçek eğitimde

    return YOLO(weights)


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
            check=True,
            cwd=REPO_ROOT,  # komutun çalıştığı klasör değil, modeli üreten kodun deposu
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _back_up(path: Path) -> None:
    """Var olan dosyayı değiştirme zamanlı bir yedeğe taşır; yedekler birbirini ezmez."""
    if not path.exists():
        return
    stamp = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y%m%d-%H%M%S")
    backup = path.with_name(f"{path.stem}.{stamp}{path.suffix}")
    copy_number = 0
    while backup.exists():
        copy_number += 1
        backup = path.with_name(f"{path.stem}.{stamp}-{copy_number}{path.suffix}")
    path.rename(backup)


def _export(
    best: Path, config: TrainConfig, check: DatasetCheck, metrics: dict[str, float], device: str
) -> Path:
    export_dir = config.export_dir
    assert export_dir is not None
    export_dir.mkdir(parents=True, exist_ok=True)
    target, meta_path = export_dir / "best.pt", export_dir / "best.json"
    _back_up(meta_path)
    _back_up(target)
    shutil.copy2(best, target)
    metadata = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "base_model": config.model,
        "epochs": config.epochs,
        "imgsz": config.imgsz,
        "batch": config.batch,
        "device": device,
        "seed": config.seed,
        "class_names": list(check.class_names),
        "dataset": {"train_images": check.train_images, "val_images": check.val_images},
        "metrics": metrics,
        "versions": {
            "ultralytics": _package_version("ultralytics"),
            "torch": _package_version("torch"),
        },
        "git_commit": _git_commit(),
    }
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def _metrics_of(results: Any) -> dict[str, float]:
    """Ultralytics çoklu GPU (DDP) eğitiminde metrik döndürmeyebilir: boş sözlükle devam edilir."""
    if results is None:
        logger.warning("Ultralytics metrik döndürmedi; best.json'daki metrikler boş kalacak")
        return {}
    return {key: float(value) for key, value in dict(results.results_dict).items()}


def train(config: TrainConfig, *, yolo_factory: Callable[[str], Any] | None = None) -> TrainResult:
    """Veri setini doğrular, eğitir ve en iyi ağırlığı `export_dir`'e (varsa) kopyalar."""
    check = check_dataset_yaml(config.data)
    device = resolve_device(config.device, cuda_available=_cuda_available())
    if device == "cpu":
        logger.warning("CPU'da eğitim çok yavaştır; GPU'lu ortam (Colab/Kaggle) önerilir")
    model = (yolo_factory or _default_factory)(config.model)
    results = model.train(
        data=str(config.data),
        epochs=config.epochs,
        imgsz=config.imgsz,
        batch=config.batch,
        device=device,
        workers=config.workers,
        patience=config.patience,
        seed=config.seed,
        project=str(config.project),
        name=config.name,
        plots=config.plots,
    )
    best = Path(model.trainer.best)
    if not best.is_file():  # mevcut model/best.pt'ye dokunmadan önce
        raise FileNotFoundError(f"eğitim best.pt üretmedi: {best}")
    metrics = _metrics_of(results)
    exported = _export(best, config, check, metrics, device) if config.export_dir else None
    return TrainResult(best, exported, metrics, device)


def _build_parser() -> argparse.ArgumentParser:
    # `slots=True` sınıf özniteliklerini varsayılan değil tanımlayıcı yapar: varsayılanlar örnekten.
    defaults = TrainConfig(data=Path())
    parser = argparse.ArgumentParser(description="YOLO eğitimi (veri seti doğrulamalı)")
    parser.add_argument("--data", type=Path, required=True, help="data.yaml (split çıktısı)")
    parser.add_argument("--model", default=defaults.model, help="başlangıç ağırlığı")
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--imgsz", type=int, default=defaults.imgsz)
    parser.add_argument("--batch", type=int, default=defaults.batch, help="-1 = otomatik")
    parser.add_argument("--device", default=defaults.device, help="auto, cpu, 0, 0,1")
    parser.add_argument("--workers", type=int, default=defaults.workers)
    parser.add_argument("--patience", type=int, default=defaults.patience)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--project", type=Path, default=defaults.project)
    parser.add_argument("--name", default=defaults.name)
    parser.add_argument(
        "--export-dir", type=Path, default=defaults.export_dir, help="best.pt klasörü"
    )
    parser.add_argument(
        "--no-export", action="store_true", help="best.pt'yi model/ altına kopyalama"
    )
    parser.add_argument("--no-plots", action="store_true")
    return parser


def main(
    argv: Sequence[str] | None = None, yolo_factory: Callable[[str], Any] | None = None
) -> int:
    args = _build_parser().parse_args(argv)
    try:
        config = TrainConfig(
            data=args.data,
            model=args.model,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            patience=args.patience,
            seed=args.seed,
            project=args.project,
            name=args.name,
            export_dir=None if args.no_export else args.export_dir,
            plots=not args.no_plots,
        )
        result = train(config, yolo_factory=yolo_factory)
    except (FileNotFoundError, ValueError) as exc:
        print(f"hata: {exc}", file=sys.stderr)
        return 1
    shown = ", ".join(f"{key} {value:.3f}" for key, value in result.metrics.items())
    print(
        f"eğitim bitti (cihaz {result.device}); ağırlık: {result.best_weights}; metrikler: {shown}"
    )
    if result.exported is not None:
        print(f"model kopyalandı: {result.exported} (+ best.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
