"""Bozuk hedef GNSS'i simülatörü.

Şartname: hedef İHA'nın GNSS verisi kasıtlı olarak bozuk gelir (konum/hız hatası, anlık sıçrama,
aralıklı veri kaybı). Bu modül gerçek yörüngeden (trajectories) böyle bir ölçüm akışı üretir;
filtreyi gerçek veri gelmeden önce denemek ve doğrulamak için kullanılır.

Modellenen bozukluklar:
- Gauss gürültüsü: yatayda `horizontal_noise_std_m`, dikeyde `vertical_noise_std_m`, hızda
  `speed_noise_std_mps`.
- Sıçrama: rastgele yönde, [jump_min_m, jump_max_m] büyüklüğünde ofset; `jump_duration_samples`
  örnek boyunca sabit kalır (1 = tek örneklik sapma, daha uzun = kalıcı ofset gibi sahtecilik).
  Süre, veri kaybı olan örnekleri de sayar.
- Veri kaybı: iki durumlu Markov zinciri (Gilbert-Elliott). Kayıplar patlamalar halinde gelir;
  ortalama patlama uzunluğu `dropout_mean_length_samples`.
- Gecikme: `latency_s` saniye eski konum, güncel zaman damgasıyla teslim edilir (bayat veri).

Tekrarlanabilirlik: her `observe` çağrısında bütün rastgele sayılar koşulsuz çekilir. Aynı
`seed` ile arıza ayarları değiştiğinde gürültü gerçeklemesi aynı kalır; böylece iki ayar adil
karşılaştırılabilir.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Flag, auto

import numpy as np
from numpy.typing import NDArray

from common.messages import TargetGnss, Vec3
from state_est.geo import LocalFrame
from state_est.trajectories import Trajectory

_EPSILON = 1e-12


class Fault(Flag):
    """Bir örneğe uygulanan bozukluklar (değerlendirmede gerçek değer olarak kullanılır)."""

    NONE = 0
    DROPOUT = auto()
    JUMP = auto()
    STALE = auto()


@dataclass(frozen=True, slots=True)
class TimeWindow:
    """[start_s, end_s) aralığı, simülasyon zamanı [s]."""

    start_s: float
    end_s: float

    def __post_init__(self) -> None:
        if not self.end_s > self.start_s:
            raise ValueError(f"end_s > start_s olmalı, gelen: {(self.start_s, self.end_s)}")

    def contains(self, t: float) -> bool:
        return self.start_s <= t < self.end_s


@dataclass(frozen=True, slots=True)
class ScriptedJump:
    """Belirli bir zaman aralığında sabit NED ofseti ekler (deterministik senaryolar için)."""

    start_s: float
    duration_s: float
    offset_ned_m: Vec3

    def __post_init__(self) -> None:
        if not self.duration_s > 0.0:
            raise ValueError(f"duration_s pozitif olmalı, gelen: {self.duration_s}")

    def is_active(self, t: float) -> bool:
        return self.start_s <= t < self.start_s + self.duration_s


@dataclass(frozen=True, slots=True)
class GnssFaultConfig:
    """Arıza parametreleri. Olasılıklar örnek başınadır."""

    horizontal_noise_std_m: float = 5.0
    vertical_noise_std_m: float = 8.0
    speed_noise_std_mps: float = 1.0
    jump_probability: float = 0.02
    jump_min_m: float = 50.0
    jump_max_m: float = 300.0
    jump_duration_samples: int = 1
    dropout_start_probability: float = 0.03
    dropout_mean_length_samples: float = 3.0
    latency_s: float = 0.0
    scripted_jumps: tuple[ScriptedJump, ...] = ()
    scripted_dropouts: tuple[TimeWindow, ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "horizontal_noise_std_m",
            "vertical_noise_std_m",
            "speed_noise_std_mps",
            "jump_min_m",
            "latency_s",
        ):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} sonlu ve >= 0 olmalı, gelen: {value}")
        for name in ("jump_probability", "dropout_start_probability"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} 0-1 arasında olmalı, gelen: {value}")
        if self.jump_max_m < self.jump_min_m:
            raise ValueError("jump_max_m >= jump_min_m olmalı")
        if self.jump_duration_samples < 1:
            raise ValueError("jump_duration_samples >= 1 olmalı")
        if not self.dropout_mean_length_samples >= 1.0:
            raise ValueError("dropout_mean_length_samples >= 1 olmalı")


@dataclass(frozen=True, slots=True)
class GnssObservation:
    """Simülatörün bir örnek çıktısı: teslim edilen ölçüm (kayıpsa None) ve gerçek arıza bilgisi."""

    timestamp: float
    fix: TargetGnss | None
    faults: Fault


class GnssFaultSimulator:
    """Gerçek yörüngeden bozuk GNSS ölçümü üretir. Durumludur (patlama sayaçları)."""

    def __init__(self, config: GnssFaultConfig, frame: LocalFrame, seed: int | None = None) -> None:
        self._config = config
        self._frame = frame
        self._rng = np.random.default_rng(seed)
        self._in_dropout = False
        self._jump_remaining = 0
        self._jump_offset: NDArray[np.float64] = np.zeros(3)

    def observe(self, trajectory: Trajectory, t: float) -> GnssObservation:
        """`t` anındaki ölçümü üretir (kayıpsa `fix=None`). Zamanlar artan sırada verilmelidir."""
        cfg = self._config
        # Bütün rastgele sayılar koşulsuz çekilir (bkz. modül açıklaması).
        u_dropout, u_jump, u_magnitude = self._rng.random(3)
        direction = self._rng.normal(size=3)
        noise = self._rng.normal(size=4)

        # Zincirler teslimattan bağımsız ilerler: sıçrama süresi kayıp örneklerde de akar.
        self._advance_dropout(u_dropout)
        self._advance_jump(u_jump, u_magnitude, direction)
        offset = self._consume_jump_offset(t)

        if self._in_dropout or any(w.contains(t) for w in cfg.scripted_dropouts):
            return GnssObservation(t, None, Fault.DROPOUT)

        faults = Fault.NONE
        truth = trajectory.at(t - cfg.latency_s)
        if cfg.latency_s > 0.0:
            faults |= Fault.STALE
        if offset is not None:
            faults |= Fault.JUMP

        sigma = np.array([cfg.horizontal_noise_std_m] * 2 + [cfg.vertical_noise_std_m])
        position = np.asarray(truth.position_ned_m) + sigma * noise[:3]
        if offset is not None:
            position = position + offset
        speed = float(np.linalg.norm(truth.velocity_ned_mps)) + cfg.speed_noise_std_mps * noise[3]

        lat, lon, alt = self._frame.to_geodetic((position[0], position[1], position[2]))
        fix = TargetGnss(lat, lon, alt, max(0.0, speed), timestamp=t)
        return GnssObservation(t, fix, faults)

    def _advance_dropout(self, u: float) -> None:
        """Markov zinciri: kayıptaysa 1/L olasılıkla çıkar, değilse p olasılıkla girer."""
        cfg = self._config
        if self._in_dropout:
            self._in_dropout = u >= 1.0 / cfg.dropout_mean_length_samples
        else:
            self._in_dropout = u < cfg.dropout_start_probability

    def _advance_jump(self, u: float, u_magnitude: float, direction: NDArray[np.float64]) -> None:
        """Devam eden sıçrama yoksa olasılıkla yenisini başlatır."""
        cfg = self._config
        if self._jump_remaining == 0 and u < cfg.jump_probability:
            magnitude = cfg.jump_min_m + u_magnitude * (cfg.jump_max_m - cfg.jump_min_m)
            unit = direction / max(float(np.linalg.norm(direction)), _EPSILON)
            self._jump_offset = magnitude * unit
            self._jump_remaining = cfg.jump_duration_samples

    def _consume_jump_offset(self, t: float) -> NDArray[np.float64] | None:
        """Bu örneğin toplam sıçrama ofseti (yoksa None); patlama sayacını ilerletir."""
        total = np.zeros(3)
        active = False
        if self._jump_remaining > 0:
            total += self._jump_offset
            self._jump_remaining -= 1
            active = True
        for jump in self._config.scripted_jumps:
            if jump.is_active(t):
                total += np.asarray(jump.offset_ned_m)
                active = True
        return total if active else None
