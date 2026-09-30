"""Tek merkezden ayarlar. Varsayılanlar burada; bir TOML dosyasıyla ezilebilir:

    cfg = load_config("config.local.toml")   # ya da SAVASAN_CONFIG ortam değişkeni

Birim son ekleri: _px, _m, _mps, _s, _deg (derece sadece burada, mesajlar radyan).
"""

from __future__ import annotations

import dataclasses
import math
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

_T = TypeVar("_T", bound="DataclassInstance")

CONFIG_ENV_VAR = "SAVASAN_CONFIG"


@dataclass(frozen=True, slots=True)
class CameraConfig:
    """Analog FPV kamera (1500 TVL, 125 derece FOV, öne 25 derece yukarı eğimli).

    Yakalama kartından gelen gerçek çözünürlük ve FPS test edilince güncellenecek;
    şartnameye göre görüntü oranı 4:3, 5:4 ya da 16:9 olmalı.
    """

    width_px: int = 640
    height_px: int = 480
    fps: float = 25.0
    fov_deg: float = 125.0  # şartname sadece "125 derece FOV" diyor, yatay mı çapraz mı belli değil
    tilt_up_deg: float = 25.0  # kameranın gövdeye göre yukarı eğimi


@dataclass(frozen=True, slots=True)
class LockConfig:
    """Kilitlenme kuralları (şartname 6.1.4). Şartname değeri ya da önerilen güvenli değer."""

    min_target_fraction: float = 0.06  # şartname 0.05, %6+ öneriliyor (tolerans payı)
    strike_area_h_fraction: float = 0.50  # vuruş alanı: ekran genişliğinin ortadaki %50'si
    strike_area_v_fraction: float = 0.80  # ekran yüksekliğinin ortadaki %80'i
    min_box_coverage: float = 0.90  # dörtgen hedefin en az %90'ını içermeli
    window_s: float = 10.0  # değerlendirme penceresi
    required_lock_s: float = 5.0  # pencerede toplam kilit süresi
    frame_loss_tolerance_s: float = 0.2  # 5 sn'lik kilitte izin verilen eksik/hatalı kare süresi
    rect_color_bgr: tuple[int, int, int] = (0, 0, 255)  # #FF0000 (BGR)
    rect_thickness_px: int = 2  # en fazla 3


@dataclass(frozen=True, slots=True)
class DetectionConfig:
    """yolo_data."""

    model_path: str = "yolo11s.pt"  # eğitim sonrası model/best.pt ile değiştirilecek
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    imgsz_px: int = 640
    device: str = "cpu"  # "cpu" | "cuda:0"
    target_class_ids: tuple[int, ...] = (0,)
    class_names: tuple[str, ...] = ("talon",)  # sınıf sırası etiketleme aracındakiyle aynı olmalı


@dataclass(frozen=True, slots=True)
class TrackingConfig:
    """tracking (ByteTrack parametreleri)."""

    track_high_thresh: float = 0.5
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.6
    track_buffer_frames: int = 30
    match_thresh: float = 0.8


@dataclass(frozen=True, slots=True)
class StateEstConfig:
    """state_est: hedef GNSS'i için IMM (çoklu hareket modeli) Kalman filtresi, yerel NED.

    Filtre birkaç hareket modelini yarıştırır: sakin düz uçuş, manevralı düz uçuş ve sabit hızla
    dönüş (sağ/sol). Hangi modelin veriye uyduğunu olasılıklarla kendisi izler.

    Varsayılanlar simülasyonda ayarlandı (state_est.evaluate); gerçek GNSS verisi ve hedef
    uçuş profili görülünce yeniden ayarlanmalı (bkz. state_est.replay).
    """

    quiet_accel_mps2: float = 0.5  # sakin (düz) model: yatay ivme belirsizliği (1 sigma) [m/s²]
    maneuver_accel_mps2: float = 8.0  # manevra modeli: geniş belirsizlik [m/s²]; 0 = model yok
    turn_rates_rps: tuple[float, ...] = (0.15,)  # her değer için +ω ve -ω dönüş modeli; () = yok
    turn_accel_mps2: float = 1.0  # dönüş modellerinin ivme belirsizliği [m/s²]
    model_dwell_time_s: float = 12.0  # hedef bir modelde ortalama bu kadar kalır [s]
    process_noise_vertical_accel_mps2: float = 0.5  # dikey ivme belirsizliği [m/s²]
    measurement_noise_pos_m: float = 5.0  # GNSS yatay konum gürültüsü (1 sigma) [m]
    measurement_noise_alt_m: float = 8.0  # GNSS irtifa gürültüsü (1 sigma) [m]
    initial_velocity_sigma_mps: float = 15.0  # ilk ölçümde hız belirsizliği [m/s]
    gate_probability: float = 0.999  # innovation kapısı: bu olasılığın dışı aykırı sayılır
    max_consecutive_rejections: int = 3  # bu kadar art arda ret gelirse filtre yeniden başlar
    max_prediction_age_s: float = 10.0  # son kabul edilen ölçümden sonra kestirimin geçerli süresi
    max_own_telemetry_age_s: float = 1.5  # bizim telemetri bundan eskiyse göreli konum üretilmez

    def __post_init__(self) -> None:
        positive = (
            "quiet_accel_mps2",
            "turn_accel_mps2",
            "model_dwell_time_s",
            "process_noise_vertical_accel_mps2",
            "measurement_noise_pos_m",
            "measurement_noise_alt_m",
            "initial_velocity_sigma_mps",
            "max_prediction_age_s",
            "max_own_telemetry_age_s",
        )
        for name in positive:
            value = getattr(self, name)
            if not value > 0.0:  # NaN de burada elenir
                raise ValueError(f"state_est.{name} pozitif olmalı, gelen: {value}")
        if not self.maneuver_accel_mps2 >= 0.0:
            raise ValueError(
                f"state_est.maneuver_accel_mps2 >= 0 olmalı: {self.maneuver_accel_mps2}"
            )
        if not all(rate > 0.0 and math.isfinite(rate) for rate in self.turn_rates_rps):
            raise ValueError(
                f"state_est.turn_rates_rps pozitif sayılar olmalı: {self.turn_rates_rps}"
            )
        if not 0.0 < self.gate_probability < 1.0:
            raise ValueError(
                f"state_est.gate_probability 0-1 arasında olmalı: {self.gate_probability}"
            )
        if self.max_consecutive_rejections < 1:
            raise ValueError("state_est.max_consecutive_rejections >= 1 olmalı")


@dataclass(frozen=True, slots=True)
class GuidanceConfig:
    """guidance (PID ve limitler)."""

    kp: float = 1.0
    ki: float = 0.0
    kd: float = 0.0
    max_roll_deg: float = 45.0  # donanım limiti 60
    max_pitch_deg: float = 30.0  # donanım limiti 60
    max_yaw_rate_dps: float = 90.0  # [derece/s]


@dataclass(frozen=True, slots=True)
class CommsConfig:
    """Yarışma sunucusu ve drone bağlantısı. Haberleşme dokümanı yayınlanınca doldurulacak."""

    server_rate_hz: float = 2.0  # sunucuya telemetri/kilit paketi hızı, şartname: 1-5 Hz
    server_host: str = ""
    server_port: int = 0


@dataclass(frozen=True, slots=True)
class YkiConfig:
    """yki arayüzü."""

    window_name: str = "Savasan IHA - YKI"
    video_source: str = ""  # "" = sentetik kare; dosya yolu veya kamera indeksi ("0")
    max_display_fps: float = 30.0
    record_dir: str = ""  # doluysa değerlendirme videosu buraya yazılır
    match_no: int = 1  # video adı için müsabaka numarası
    team_name: str = "Takim"  # video adı için, ASCII olmalı


@dataclass(frozen=True, slots=True)
class Config:
    """Tüm ayarların kökü."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    state_est: StateEstConfig = field(default_factory=StateEstConfig)
    guidance: GuidanceConfig = field(default_factory=GuidanceConfig)
    lock: LockConfig = field(default_factory=LockConfig)
    comms: CommsConfig = field(default_factory=CommsConfig)
    yki: YkiConfig = field(default_factory=YkiConfig)


def _merge(section: _T, overrides: dict[str, Any], path: str) -> _T:
    """section'ın overrides uygulanmış kopyasını döndürür."""
    known = {f.name: f for f in dataclasses.fields(section)}
    changes: dict[str, Any] = {}
    for key, value in overrides.items():
        if key not in known:
            raise ValueError(f"Bilinmeyen ayar: {path}{key}")
        current = getattr(section, key)
        if dataclasses.is_dataclass(current) and not isinstance(current, type):
            if not isinstance(value, dict):
                raise ValueError(f"{path}{key} bir tablo olmalı")
            changes[key] = _merge(current, value, f"{path}{key}.")
        elif isinstance(current, tuple):
            changes[key] = tuple(value)
        else:
            changes[key] = value
    return dataclasses.replace(section, **changes)


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    """Varsayılan ayarlar; path ya da SAVASAN_CONFIG verilmişse TOML ile ezilmiş hali."""
    chosen = path if path is not None else os.environ.get(CONFIG_ENV_VAR)
    if not chosen:
        return Config()
    file = Path(chosen)
    if not file.is_file():
        raise FileNotFoundError(f"Ayar dosyası bulunamadı: {file}")
    with file.open("rb") as fh:
        overrides = tomllib.load(fh)
    return _merge(Config(), overrides, "")
