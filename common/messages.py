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


class MissionPhase(str, Enum):
    """Görev akışı (şartname 6.1). Video ve telemetride hangi aşamada olunduğu görünmeli."""

    IDLE = "idle"
    SEARCH_GNSS = "search_gnss"  # bozuk hedef GNSS'iyle hedef bölgesine gidiş
    TRACK_VISUAL = "track_visual"  # görüntüyle takip, hedef konumu için GNSS kullanılmaz
    ENGAGE = "engage"  # angajman


@dataclass(frozen=True, slots=True)
class TargetGnss:
    """Sunucudan gelen hedef İHA GNSS ölçümü. Kasıtlı bozuk: sıçrama, gürültü, kayıp olabilir.

    Kayıp paket mesaj olarak gelmez (hiç mesaj yok). Pakette hız vektörü yok, sadece skaler hız.
    timestamp: ölçümün geldiği an [s, UNIX epoch].
    """

    lat_deg: float
    lon_deg: float
    alt_m: float
    speed_mps: float
    timestamp: float

    def __post_init__(self) -> None:
        if not -90.0 <= self.lat_deg <= 90.0:
            raise ValueError(f"lat_deg -90..90 olmalı, gelen: {self.lat_deg}")
        if not -180.0 <= self.lon_deg <= 180.0:
            raise ValueError(f"lon_deg -180..180 olmalı, gelen: {self.lon_deg}")
        for name in ("alt_m", "speed_mps", "timestamp"):
            _check_finite(name, getattr(self, name))


@dataclass(frozen=True, slots=True)
class OwnTelemetry:
    """Bizim drone'un telemetrisi (GPS, yer hızı, duruş). Bizim GNSS'imiz bozulmuyor.

    Telemetri hızı TX'teki telemetry ratio'ya bağlı (yaklaşık 3-50 Hz), sabit varsayma.
    """

    lat_deg: float
    lon_deg: float
    alt_m: float
    groundspeed_mps: float
    roll_rad: float
    pitch_rad: float
    yaw_rad: float
    timestamp: float

    def __post_init__(self) -> None:
        if not -90.0 <= self.lat_deg <= 90.0:
            raise ValueError(f"lat_deg -90..90 olmalı, gelen: {self.lat_deg}")
        if not -180.0 <= self.lon_deg <= 180.0:
            raise ValueError(f"lon_deg -180..180 olmalı, gelen: {self.lon_deg}")
        for name in ("alt_m", "groundspeed_mps", "roll_rad", "pitch_rad", "yaw_rad", "timestamp"):
            _check_finite(name, getattr(self, name))


@dataclass(frozen=True, slots=True)
class LockStatus:
    """Kilitlenme durumu (şartname 6.1.4). Sunucuya bildirilen ve videoda çizilen dörtgen.

    rect: kilitlenme dörtgeni (x1, y1, x2, y2) [px]; is_locked ise zorunlu.
    Hedef kaplama, %5 boyut, vuruş alanı gibi eşiklerin kontrolü tracking/yki tarafında yapılır,
    değerler common/config.py'deki LockConfig'te.
    """

    is_locked: bool
    timestamp: float
    rect: BBox | None = None
    track_id: int | None = None

    def __post_init__(self) -> None:
        _check_finite("timestamp", self.timestamp)
        if self.is_locked and self.rect is None:
            raise ValueError("is_locked iken rect gerekli")
        if self.rect is not None:
            _check_bbox(self.rect)


MAX_ANGLE_RAD = math.radians(60.0)  # Angle modda yatış/dikilme limiti (drone bilgilendirme dokümanı)


@dataclass(frozen=True, slots=True)
class GuidanceCommand:
    """guidance -> yki / uçak. Drone Angle modda uçuyor: roll/pitch açı, yaw ise hız girilir.

    roll_rad: hedef yatış, sağ kanat aşağı +.
    pitch_rad: hedef dikilme, burun yukarı +.
    yaw_rate_rps: yaw hızı [rad/s], saat yönü +.
    throttle: gaz, 0-1.
    phase: o an hangi görev aşamasında üretildi.
    Roll/pitch en fazla 60 derece olabilir; guidance daha dar limitlerle (config) kırpmalı.
    """

    timestamp: float
    roll_rad: float
    pitch_rad: float
    yaw_rate_rps: float
    throttle: float
    phase: MissionPhase = MissionPhase.IDLE

    def __post_init__(self) -> None:
        for name in ("timestamp", "roll_rad", "pitch_rad", "yaw_rate_rps", "throttle"):
            _check_finite(name, getattr(self, name))
        if abs(self.roll_rad) > MAX_ANGLE_RAD or abs(self.pitch_rad) > MAX_ANGLE_RAD:
            raise ValueError("roll/pitch 60 dereceyi aşamaz")
        if not 0.0 <= self.throttle <= 1.0:
            raise ValueError(f"throttle 0-1 arasında olmalı, gelen: {self.throttle}")
