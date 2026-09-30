"""Tek merkezden ayarlar. Varsayılanlar burada; bir TOML dosyasıyla ezilebilir:

    cfg = load_config("config.local.toml")   # ya da SAVASAN_CONFIG ortam değişkeni

Birim son ekleri: _px, _m, _mps, _s, _deg (derece sadece burada, mesajlar radyan).
"""
from __future__ import annotations

import dataclasses
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CONFIG_ENV_VAR = "SAVASAN_CONFIG"


@dataclass(frozen=True, slots=True)
class CameraConfig:
    """Kamera. Gerçek kamera netleşince güncellenecek."""

    width_px: int = 1280
    height_px: int = 720
    fps: float = 30.0
    hfov_deg: float = 90.0  # yatay görüş açısı [derece]


@dataclass(frozen=True, slots=True)
class DetectionConfig:
    """yolo_data."""

    model_path: str = "yolo11s.pt"  # eğitim sonrası model/best.pt ile değiştirilecek
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    imgsz_px: int = 640
    device: str = "cpu"  # "cpu" | "cuda:0"
    target_class_ids: tuple[int, ...] = (0,)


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
    """state_est (Kalman)."""

    process_noise_accel_mps2: float = 2.0
    measurement_noise_pos_m: float = 3.0
    max_prediction_age_s: float = 1.0  # bu süreden uzun ölçüm gelmezse durum geçersiz


@dataclass(frozen=True, slots=True)
class GuidanceConfig:
    """guidance (PID ve limitler)."""

    kp: float = 1.0
    ki: float = 0.0
    kd: float = 0.0
    max_roll_deg: float = 45.0
    max_pitch_deg: float = 20.0
    max_speed_mps: float = 20.0


@dataclass(frozen=True, slots=True)
class MavlinkConfig:
    """Uçak/simülasyon bağlantısı (pymavlink)."""

    connection_string: str = "udpin:0.0.0.0:14550"
    heartbeat_timeout_s: float = 5.0


@dataclass(frozen=True, slots=True)
class YkiConfig:
    """yki arayüzü."""

    window_name: str = "Savasan IHA - YKI"
    video_source: str = ""  # "" = sentetik kare; dosya yolu veya kamera indeksi ("0")
    max_display_fps: float = 30.0


@dataclass(frozen=True, slots=True)
class Config:
    """Tüm ayarların kökü."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    state_est: StateEstConfig = field(default_factory=StateEstConfig)
    guidance: GuidanceConfig = field(default_factory=GuidanceConfig)
    mavlink: MavlinkConfig = field(default_factory=MavlinkConfig)
    yki: YkiConfig = field(default_factory=YkiConfig)


def _merge(section: Any, overrides: dict[str, Any], path: str) -> Any:
    """section'ın overrides uygulanmış kopyasını döndürür."""
    known = {f.name: f for f in dataclasses.fields(section)}
    changes: dict[str, Any] = {}
    for key, value in overrides.items():
        if key not in known:
            raise ValueError(f"Bilinmeyen ayar: {path}{key}")
        current = getattr(section, key)
        if dataclasses.is_dataclass(current):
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
