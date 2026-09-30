"""Hedef İHA'nın gerçek (doğru) yörüngeleri. Simülasyon ve doğrulamada "gerçek değer" kaynağıdır.

Koordinatlar yerel NED çerçevesindedir (bkz. geo.LocalFrame); konum [m], hız [m/s].
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from common.messages import Vec3


@dataclass(frozen=True, slots=True)
class KinematicState:
    """Bir andaki gerçek konum ve hız (yerel NED)."""

    position_ned_m: Vec3
    velocity_ned_mps: Vec3


class Trajectory(Protocol):
    """Zamanın fonksiyonu olarak gerçek kinematik durum."""

    def at(self, t: float) -> KinematicState: ...


@dataclass(frozen=True, slots=True)
class StraightTrajectory:
    """Sabit hızla düz uçuş."""

    start_ned_m: Vec3
    velocity_ned_mps: Vec3

    def at(self, t: float) -> KinematicState:
        n0, e0, d0 = self.start_ned_m
        vn, ve, vd = self.velocity_ned_mps
        return KinematicState((n0 + vn * t, e0 + ve * t, d0 + vd * t), self.velocity_ned_mps)


@dataclass(frozen=True, slots=True)
class OrbitTrajectory:
    """Sabit irtifada, sabit hızla daire (bekleme/loiter) uçuşu.

    Konum: merkezden `start_bearing_rad` yönünde (kuzeyden doğuya ölçülen açı) `radius_m`
    uzaklıktan başlar. `clockwise` üstten bakışta saat yönüdür. Merkezcil ivme v²/r kadardır
    (ör. 20 m/s ve 150 m için ~2,7 m/s²), yani hedef filtre için manevra yapar.

    altitude_m: çerçeve orijinine göre irtifa, yukarı pozitif (NED'de aşağı = -irtifa).
    """

    center_ned_m: tuple[float, float]
    radius_m: float
    speed_mps: float
    altitude_m: float
    clockwise: bool = True
    start_bearing_rad: float = 0.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.radius_m) and self.radius_m > 0.0):
            raise ValueError(f"radius_m pozitif olmalı, gelen: {self.radius_m}")
        if not (math.isfinite(self.speed_mps) and self.speed_mps >= 0.0):
            raise ValueError(f"speed_mps negatif olamaz, gelen: {self.speed_mps}")

    @property
    def angular_rate_rps(self) -> float:
        """Açısal hız [rad/s]; saat yönü pozitif."""
        rate = self.speed_mps / self.radius_m
        return rate if self.clockwise else -rate

    def at(self, t: float) -> KinematicState:
        bearing = self.start_bearing_rad + self.angular_rate_rps * t
        north = self.center_ned_m[0] + self.radius_m * math.cos(bearing)
        east = self.center_ned_m[1] + self.radius_m * math.sin(bearing)
        v_north = -self.radius_m * math.sin(bearing) * self.angular_rate_rps
        v_east = self.radius_m * math.cos(bearing) * self.angular_rate_rps
        return KinematicState((north, east, -self.altitude_m), (v_north, v_east, 0.0))
