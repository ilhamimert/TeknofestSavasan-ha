"""Ortam kontrolü: python -m common.env_check

Sürümleri ve CUDA durumunu yazar, sentetik görüntüde küçük bir YOLO çıkarımı dener, en sonda
sürümleri tek blokta özetler. Model indirilemezse o adım ATLANDI olur, script çökmez.
Bir paket import edilemezse çıkış kodu 1.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import platform
import sys
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from common.config import load_config

if TYPE_CHECKING:
    from ultralytics.engine.results import Results

# (ad, import adı, pip adı)
PACKAGES: tuple[tuple[str, str, str], ...] = (
    ("ultralytics", "ultralytics", "ultralytics"),
    ("torch", "torch", "torch"),
    ("opencv", "cv2", "opencv-python"),
    ("filterpy", "filterpy", "filterpy"),
    ("pymavlink", "pymavlink", "pymavlink"),
    ("numpy", "numpy", "numpy"),
)

SYNTHETIC_IMAGE_SIZE_PX = 640
NOT_AVAILABLE = "YOK"


@dataclass(frozen=True)
class StepResult:
    """Bir kontrol adımının sonucu: `ok` ise tamam, değilse `detail` nedeni açıklar."""

    name: str
    ok: bool
    detail: str


def _first_line(exc: BaseException) -> str:
    text = str(exc).strip().splitlines()
    return f"{type(exc).__name__}: {text[0] if text else ''}".rstrip(": ")


def check_package(label: str, module: str, dist: str) -> StepResult:
    """Paketi gerçekten import eder (kurulu ama bozuk paketleri de yakalar) ve sürümünü okur."""
    try:
        importlib.import_module(module)
        version = importlib.metadata.version(dist)
    except Exception as exc:
        return StepResult(label, False, f"import edilemedi -> {_first_line(exc)}")
    return StepResult(label, True, version)


def check_cuda() -> StepResult:
    """CUDA var/yok bilgisi. Yok olması hata değildir (CPU ile devam edilir)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return StepResult("cuda", True, f"YOK (CPU modu; torch derlemesi: {torch.__version__})")
        name = torch.cuda.get_device_name(0)
        return StepResult("cuda", True, f"VAR ({name}; CUDA {torch.version.cuda})")
    except Exception as exc:
        return StepResult("cuda", False, f"kontrol edilemedi -> {_first_line(exc)}")


def _pick_device(cuda_result: StepResult, configured: str) -> str:
    return configured if cuda_result.detail.startswith("VAR") else "cpu"


def check_yolo_inference(device: str) -> StepResult:
    """Sentetik bir görüntüde YOLO çıkarımı. Model indirilemezse ATLANDI döner."""
    cfg = load_config().detection
    try:
        import cv2
        import numpy as np
        from ultralytics.models import YOLO

        rng = np.random.default_rng(0)
        size = SYNTHETIC_IMAGE_SIZE_PX
        image = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
        cv2.rectangle(image, (200, 200), (440, 440), (255, 255, 255), thickness=-1)

        model = YOLO(cfg.model_path)  # yoksa indirir (internet gerekir)
        start = time.perf_counter()
        results = model.predict(image, imgsz=cfg.imgsz_px, device=device, verbose=False)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
    except Exception as exc:
        hint = (
            f"{cfg.model_path} indirilemedi veya çalıştırılamadı; internet bağlantısını "
            "kontrol edin ya da dosyayı elle proje köküne koyun"
        )
        return StepResult("yolo", False, f"ATLANDI ({hint}) -> {_first_line(exc)}")
    boxes = cast("Results", next(iter(results))).boxes
    count = 0 if boxes is None else len(boxes)
    return StepResult(
        "yolo",
        True,
        f"{cfg.model_path} @ {device}: {count} tespit, {elapsed_ms:.0f} ms (sentetik görüntü)",
    )


def _print_step(result: StepResult) -> None:
    mark = "OK   " if result.ok else "HATA "
    if result.name == "yolo" and not result.ok:
        mark = "ATLA "
    print(f"  [{mark}] {result.name:<12} {result.detail}")


def _print_summary(packages: list[StepResult], cuda: StepResult, yolo: StepResult) -> None:
    print("\n" + "=" * 60)
    print("SÜRÜM ÖZETİ (bu bloğu ekiple paylaşın)")
    print("=" * 60)
    print(f"python      {platform.python_version()} ({platform.system()} {platform.machine()})")
    for result in packages:
        print(f"{result.name:<11} {result.detail if result.ok else NOT_AVAILABLE}")
    print(f"cuda        {cuda.detail}")
    print(f"yolo test   {'gecti' if yolo.ok else 'atlandi'}")
    print("=" * 60)


def main() -> int:
    print(f"Python {sys.version.split()[0]} - {sys.executable}\n\nPaketler:")
    packages = [check_package(*entry) for entry in PACKAGES]
    for result in packages:
        _print_step(result)

    print("\nCUDA:")
    cuda = check_cuda()
    _print_step(cuda)

    print("\nYOLO çıkarım testi:")
    yolo = check_yolo_inference(_pick_device(cuda, load_config().detection.device))
    _print_step(yolo)

    _print_summary(packages, cuda, yolo)
    return 0 if all(r.ok for r in packages) else 1


if __name__ == "__main__":
    raise SystemExit(main())
