"""Hedefin hareket modelleri (IMM filtresinin "model takımı").

Durum (yerel NED): x = [pn, pe, pd, vn, ve, vd]; konum [m], hız [m/s].

Her model, dt süre sonraki durumu öngören bir geçiş matrisi F(dt) ve bu öngörünün belirsizliğini
taşıyan süreç gürültüsü Q(dt) tanımlar:

- Düz model (`turn_rate_rps = 0`): sabit hız. Manevrayı yalnızca ivme belirsizliği (σa)
  karşılar.
  Küçük σa "sakin", büyük σa "manevralı" uçuşu temsil eder.
- Dönüş modeli (`turn_rate_rps = ω`): yatay düzlemde sabit hız büyüklüğüyle sabit açısal hızla
  dönüş (ω > 0 saat yönü). Hız vektörü her saniye ω radyan döner; konum dairesel yay üzerinde
  ilerler. Dikey eksen sabit hızdır.

Q, her eksende ivmenin dt boyunca sabit ve N(0, σa²) olduğu "parçalı sabit ivme" (DWNA) modelidir:
    Q_eksen = σa² · [[dt⁴/4, dt³/2], [dt³/2, dt²]]     (konum, hız çifti için)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from common.config import StateEstConfig

POS_DIM = 3
STATE_DIM = 6
_HORIZONTAL_AXES = (0, 1)
_SMALL_ANGLE_RAD = 1e-6  # bunun altında sin/cos oranları seri açılımla hesaplanır
_CACHE_SIZE = 1024


@dataclass(frozen=True, slots=True)
class MotionModel:
    """Tek bir hareket modeli. Yatay ivme belirsizliği σa, dikey için ayrı σ."""

    name: str
    accel_sigma_mps2: float
    vertical_accel_sigma_mps2: float
    turn_rate_rps: float = 0.0

    def __post_init__(self) -> None:
        for field in ("accel_sigma_mps2", "vertical_accel_sigma_mps2"):
            value = getattr(self, field)
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{field} pozitif ve sonlu olmalı, gelen: {value}")
        if not math.isfinite(self.turn_rate_rps):
            raise ValueError(f"turn_rate_rps sonlu olmalı, gelen: {self.turn_rate_rps}")

    def transition(self, dt: float) -> NDArray[np.float64]:
        """dt sonraki durumu öngören F matrisi (6x6, salt okunur)."""
        return _transition(self, dt)

    def process_noise(self, dt: float) -> NDArray[np.float64]:
        """dt için süreç gürültüsü Q (6x6, salt okunur): eksen başına DWNA bloğu."""
        return _process_noise(self, dt)


def _sin_over_rate_and_one_minus_cos_over_rate(rate: float, dt: float) -> tuple[float, float]:
    """sin(ωdt)/ω ve (1-cos(ωdt))/ω; ω→0 sınırında sıfıra bölmesin diye küçük açıda seri açılım."""
    angle = rate * dt
    if abs(angle) < _SMALL_ANGLE_RAD:
        return dt * (1.0 - angle**2 / 6.0), dt * angle / 2.0
    return math.sin(angle) / rate, (1.0 - math.cos(angle)) / rate


@lru_cache(maxsize=_CACHE_SIZE)
def _transition(model: MotionModel, dt: float) -> NDArray[np.float64]:
    f = np.eye(STATE_DIM)
    f[:POS_DIM, POS_DIM:] = dt * np.eye(POS_DIM)
    if model.turn_rate_rps != 0.0:
        angle = model.turn_rate_rps * dt
        sin_angle, cos_angle = math.sin(angle), math.cos(angle)
        s_over_w, c_over_w = _sin_over_rate_and_one_minus_cos_over_rate(model.turn_rate_rps, dt)
        f[0, 3], f[0, 4] = s_over_w, -c_over_w
        f[1, 3], f[1, 4] = c_over_w, s_over_w
        f[3, 3], f[3, 4] = cos_angle, -sin_angle
        f[4, 3], f[4, 4] = sin_angle, cos_angle
    f.flags.writeable = False
    return f


@lru_cache(maxsize=_CACHE_SIZE)
def _process_noise(model: MotionModel, dt: float) -> NDArray[np.float64]:
    q = np.zeros((STATE_DIM, STATE_DIM))
    for axis in range(POS_DIM):
        horizontal = axis in _HORIZONTAL_AXES
        sigma = model.accel_sigma_mps2 if horizontal else model.vertical_accel_sigma_mps2
        q[axis, axis] = sigma**2 * dt**4 / 4.0
        q[axis, axis + POS_DIM] = q[axis + POS_DIM, axis] = sigma**2 * dt**3 / 2.0
        q[axis + POS_DIM, axis + POS_DIM] = sigma**2 * dt**2
    q.flags.writeable = False
    return q


def build_motion_models(config: StateEstConfig) -> tuple[MotionModel, ...]:
    """Ayarlardan model takımını kurar: sakin, (varsa) manevra ve her dönüş hızı için ±ω."""
    vertical = config.process_noise_vertical_accel_mps2
    models = [MotionModel("quiet", config.quiet_accel_mps2, vertical)]
    if config.maneuver_accel_mps2 > 0.0:
        models.append(MotionModel("maneuver", config.maneuver_accel_mps2, vertical))
    for rate in config.turn_rates_rps:
        for sign in (1.0, -1.0):
            name = f"turn{sign * rate:+.2f}"
            models.append(MotionModel(name, config.turn_accel_mps2, vertical, sign * rate))
    return tuple(models)
