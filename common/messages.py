"""Modüller arası mesajlar. Ekibin ortak sözleşmesi, tablo hali docs/interfaces.md'de.

Kabuller:
- Mesajlar frozen; değiştirmek için dataclasses.replace.
- timestamp saniye cinsinden UNIX epoch (time.time()). Karenin yakalandığı anı taşır,
  işlendiği anı değil.
- Görüntü koordinatı piksel, orijin sol üst, y aşağı doğru artar.
- Dünya koordinatı NED (kuzey, doğu, aşağı), metre ve m/s.
- Açılar radyan. Roll sağ kanat aşağı +, pitch burun yukarı +, yaw kuzeyden saat yönünde +.
- Geçersiz alan ValueError fırlatır.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

BBox = tuple[float, float, float, float]  # x1, y1, x2, y2 [px]
Vec3 = tuple[float, float, float]  # north, east, down
Covariance6 = tuple[tuple[float, ...], ...]  # 6x6, sıra: pn pe pd vn ve vd

COV_DIM = 6


def _check_bbox(bbox: BBox) -> None:
    if len(bbox) != 4 or not all(math.isfinite(v) for v in bbox):
        raise ValueError(f"bbox 4 sonlu sayı olmalı, gelen: {bbox!r}")
    x1, y1, x2, y2 = bbox
    if x2 < x1 or y2 < y1:
        raise ValueError(f"bbox için x2>=x1 ve y2>=y1 gerekir, gelen: {bbox!r}")


def _check_finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} sonlu bir sayı olmalı, gelen: {value}")


def _check_conf(conf: float) -> None:
    if not 0.0 <= conf <= 1.0:
        raise ValueError(f"conf 0-1 arasında olmalı, gelen: {conf}")


def _check_vec3(name: str, vec: Vec3) -> None:
    if len(vec) != 3 or not all(math.isfinite(v) for v in vec):
        raise ValueError(f"{name} 3 sonlu sayı olmalı, gelen: {vec!r}")


def _bbox_center(bbox: BBox) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2, (y1 + y2) / 2


def _bbox_size(bbox: BBox) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return x2 - x1, y2 - y1


@dataclass(frozen=True, slots=True)
class Detection:
    """yolo_data -> tracking. bbox (x1, y1, x2, y2) [px], conf 0-1, class_id model sınıfı."""

    bbox: BBox
    conf: float
    class_id: int
    timestamp: float

    def __post_init__(self) -> None:
        _check_bbox(self.bbox)
        _check_conf(self.conf)
        _check_finite("timestamp", self.timestamp)

    @property
    def center_px(self) -> tuple[float, float]:
        return _bbox_center(self.bbox)

    @property
    def size_px(self) -> tuple[float, float]:
        return _bbox_size(self.bbox)


@dataclass(frozen=True, slots=True)
class Track:
    """tracking -> state_est / yki. Detection gibi, ek olarak kareler arası sabit track_id (>= 0)."""

    track_id: int
    bbox: BBox
    conf: float
    class_id: int
    timestamp: float

    def __post_init__(self) -> None:
        if self.track_id < 0:
            raise ValueError(f"track_id >= 0 olmalı, gelen: {self.track_id}")
        _check_bbox(self.bbox)
        _check_conf(self.conf)
        _check_finite("timestamp", self.timestamp)

    @property
    def center_px(self) -> tuple[float, float]:
        return _bbox_center(self.bbox)

    @property
    def size_px(self) -> tuple[float, float]:
        return _bbox_size(self.bbox)


@dataclass(frozen=True, slots=True)
class TargetState:
    """state_est -> guidance / yki.

    Konum ve hız bizim uçağa göre göreli, NED eksenlerinde (eksenler gövdeyle dönmez).
    position_ned_m: hedefin konumu [m], down > 0 hedef bizden aşağıda demek.
    velocity_ned_mps: hedefin yer eksenine göre hızı [m/s].
    covariance: 6x6, sıra [pn, pe, pd, vn, ve, vd]; bilinmiyorsa None.
    track_id: dayanılan Track'in kimliği, yoksa None.
    """

    position_ned_m: Vec3
    velocity_ned_mps: Vec3
    timestamp: float
    covariance: Covariance6 | None = None
    track_id: int | None = None

    def __post_init__(self) -> None:
        _check_vec3("position_ned_m", self.position_ned_m)
        _check_vec3("velocity_ned_mps", self.velocity_ned_mps)
        _check_finite("timestamp", self.timestamp)
        cov = self.covariance
        if cov is not None and (len(cov) != COV_DIM or any(len(r) != COV_DIM for r in cov)):
            raise ValueError(f"covariance {COV_DIM}x{COV_DIM} olmalı")

    @property
    def range_m(self) -> float:
        return math.dist((0.0, 0.0, 0.0), self.position_ned_m)


class CommandMode(str, Enum):
    ATTITUDE = "attitude"
    VELOCITY = "velocity"


@dataclass(frozen=True, slots=True)
class GuidanceCommand:
    """guidance -> yki / uçak.

    ATTITUDE modunda roll_rad, pitch_rad, yaw_rad (heading) ve throttle (0-1) dolu olmalı.
    VELOCITY modunda vn_mps, ve_mps, vd_mps (NED, vd aşağı +) dolu olmalı.
    Oluşturmak için attitude() / velocity() kısayolları var.
    """

    mode: CommandMode
    timestamp: float
    roll_rad: float | None = None
    pitch_rad: float | None = None
    yaw_rad: float | None = None
    throttle: float | None = None
    vn_mps: float | None = None
    ve_mps: float | None = None
    vd_mps: float | None = None

    def __post_init__(self) -> None:
        if self.mode is CommandMode.ATTITUDE:
            needed = ("roll_rad", "pitch_rad", "yaw_rad", "throttle")
        else:
            needed = ("vn_mps", "ve_mps", "vd_mps")
        missing = [name for name in needed if getattr(self, name) is None]
        if missing:
            raise ValueError(f"{self.mode.value} modunda eksik alan: {missing}")
        _check_finite("timestamp", self.timestamp)
        for name in needed:
            _check_finite(name, getattr(self, name))
        if self.throttle is not None and not 0.0 <= self.throttle <= 1.0:
            raise ValueError(f"throttle 0-1 arasında olmalı, gelen: {self.throttle}")

    @classmethod
    def attitude(
        cls, *, timestamp: float, roll_rad: float, pitch_rad: float, yaw_rad: float, throttle: float
    ) -> GuidanceCommand:
        return cls(
            CommandMode.ATTITUDE,
            timestamp,
            roll_rad=roll_rad,
            pitch_rad=pitch_rad,
            yaw_rad=yaw_rad,
            throttle=throttle,
        )

    @classmethod
    def velocity(
        cls, *, timestamp: float, vn_mps: float, ve_mps: float, vd_mps: float
    ) -> GuidanceCommand:
        return cls(CommandMode.VELOCITY, timestamp, vn_mps=vn_mps, ve_mps=ve_mps, vd_mps=vd_mps)
