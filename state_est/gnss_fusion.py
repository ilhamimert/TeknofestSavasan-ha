"""Bozuk hedef GNSS'i için gürbüz Kalman filtresi.

Model (yerel NED, bkz. geo.LocalFrame). Durum: x = [pn, pe, pd, vn, ve, vd] (m, m/s), sıra
common.messages.TargetState kovaryansıyla aynıdır.

    Tahmin:   x⁻ = F x,           P⁻ = F P Fᵀ + Q          F = [[I, dt·I], [0, I]]
    Ölçüm:    z = H x + gürültü,  H = [I 0]   (yalnız konum), R = diag(σh², σh², σv²)

Q "parçalı sabit ivme" (DWNA) modelidir: her eksende ivme dt boyunca sabit ve N(0, σa²) olan
bağımsız bir rastgele değişkendir. Hedefin manevrası (ör. dönüş) bu belirsizlikle karşılanır.

Gürbüzlük (şartname: GNSS kasıtlı olarak bozuk):
- Kapı: ölçüm, filtre tahminine göre Mahalanobis uzaklığının karesi d² = yᵀS⁻¹y ile sınanır
  (y = z - H x⁻, S = H P⁻ Hᵀ + R). d², ki-kare(3) dağılımının `gate_probability` kantilini
  aşarsa ölçüm aykırıdır ve kullanılmaz; filtre yalnızca tahminle ilerler (coast).
- Sıfırlama: art arda `max_consecutive_rejections` ölçüm reddedilirse ofset kalıcı sayılır
  (ör. uzun sapma, uzun kayıp sonrası gerçek manevra); konum yeni ölçüme çekilir, hız korunur ama
  belirsizliği açılır. Kalıcı bir ofsetin gerçek mi sahte mi olduğu GNSS'ten ayırt edilemez;
  bunu görüntü tabanlı takip çözer.
- Kayıp: ölçüm gelmediğinde `estimate(t)` modeli ileri taşır; kovaryans büyür. Son kabul edilen
  ölçümden `max_prediction_age_s` fazla geçmişse durum geçersizdir (None).

Filtre mekaniği (predict/update, Joseph formu) filterpy'dan gelir; bu sınıf zamanlama, Q/F
kurulumu, kapı ve sıfırlama mantığını ekler.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from filterpy.common import Q_discrete_white_noise
from filterpy.kalman import KalmanFilter
from numpy.typing import NDArray
from scipy.stats import chi2

from common.config import StateEstConfig
from common.messages import Covariance6, Vec3

logger = logging.getLogger(__name__)

POS_DIM = 3
STATE_DIM = 6


class FusionStatus(StrEnum):
    """Bir ölçümün filtre tarafından nasıl işlendiği."""

    INITIALIZED = "initialized"
    ACCEPTED = "accepted"
    REJECTED_OUTLIER = "rejected_outlier"
    REJECTED_OUT_OF_ORDER = "rejected_out_of_order"
    REINITIALIZED = "reinitialized"


@dataclass(frozen=True, slots=True)
class FusionResult:
    """`update` sonucu. mahalanobis_sq: normalize edilmiş innovation (ilk ölçümde None)."""

    status: FusionStatus
    timestamp: float
    mahalanobis_sq: float | None = None

    @property
    def is_accepted(self) -> bool:
        """Ölçüm duruma girdi mi (ilk, normal ya da sıfırlayan ölçüm)."""
        return self.status in (
            FusionStatus.INITIALIZED,
            FusionStatus.ACCEPTED,
            FusionStatus.REINITIALIZED,
        )


@dataclass(frozen=True, slots=True)
class KinematicEstimate:
    """Filtrenin yerel NED çerçevesindeki kestirimi.

    age_s: son *kabul edilen* ölçümden bu yana geçen süre (belirsizliği yorumlamak için).
    """

    timestamp: float
    position_ned_m: Vec3
    velocity_ned_mps: Vec3
    covariance: Covariance6
    age_s: float


def _vec3(values: NDArray[np.float64]) -> Vec3:
    return (float(values[0]), float(values[1]), float(values[2]))


class TargetGnssFilter:
    """Hedefin yerel NED konumu için kapılı Kalman filtresi (durumludur)."""

    def __init__(self, config: StateEstConfig | None = None) -> None:
        self._cfg = config if config is not None else StateEstConfig()
        cfg = self._cfg
        self._gate = float(chi2.ppf(cfg.gate_probability, df=POS_DIM))
        self._r = np.diag([cfg.measurement_noise_pos_m**2] * 2 + [cfg.measurement_noise_alt_m**2])
        self._accel_sigmas = (
            cfg.process_noise_accel_mps2,
            cfg.process_noise_accel_mps2,
            cfg.process_noise_vertical_accel_mps2,
        )
        self._kf = KalmanFilter(dim_x=STATE_DIM, dim_z=POS_DIM)
        self._kf.H = np.hstack([np.eye(POS_DIM), np.zeros((POS_DIM, POS_DIM))])
        self._kf.R = self._r.copy()
        self._time: float | None = None  # durumun geçerli olduğu an (son tahmin/ölçüm)
        self._last_accepted_time: float | None = None
        self._rejections = 0

    @property
    def gate_threshold(self) -> float:
        """Kapı eşiği: d² bunu aşarsa ölçüm aykırıdır."""
        return self._gate

    @property
    def is_initialized(self) -> bool:
        return self._time is not None

    def reset(self) -> None:
        """Filtreyi ilk ölçüm öncesi haline döndürür."""
        self._time = None
        self._last_accepted_time = None
        self._rejections = 0

    def update(self, timestamp: float, position_ned_m: Vec3) -> FusionResult:
        """Bir konum ölçümünü (yerel NED, [m]) işler. Zamanlar artan sırada verilmelidir."""
        z = np.asarray(position_ned_m, dtype=float)
        if not (math.isfinite(timestamp) and np.all(np.isfinite(z)) and z.shape == (POS_DIM,)):
            raise ValueError(f"ölçüm sonlu ve 3 boyutlu olmalı: {(timestamp, position_ned_m)}")

        if self._time is None:
            self._initialize(timestamp, z)
            return FusionResult(FusionStatus.INITIALIZED, timestamp)
        if timestamp < self._time:
            return FusionResult(FusionStatus.REJECTED_OUT_OF_ORDER, timestamp)

        f, q = self._dynamics(timestamp - self._time)
        self._kf.predict(F=f, Q=q)  # tahmin her zaman işlenir; ret = sadece güncelleme yok
        self._time = timestamp

        distance_sq = self._innovation_distance_sq(z)
        if distance_sq > self._gate:
            return self._handle_outlier(timestamp, z, distance_sq)

        self._kf.update(z)
        self._kf.P = (self._kf.P + self._kf.P.T) / 2.0  # yuvarlama asimetrisini temizle
        self._rejections = 0
        self._last_accepted_time = timestamp
        return FusionResult(FusionStatus.ACCEPTED, timestamp, distance_sq)

    def estimate(self, timestamp: float) -> KinematicEstimate | None:
        """`timestamp` anındaki kestirim (modeli ileri taşır; filtre durumunu değiştirmez).

        Son durum zamanından önceki bir an istenirse durum zamanındaki kestirim döner.
        Son kabul edilen ölçümden `max_prediction_age_s` fazla geçmişse None döner.
        """
        if self._time is None or self._last_accepted_time is None:
            return None
        at = max(timestamp, self._time)
        age = at - self._last_accepted_time
        if age > self._cfg.max_prediction_age_s:
            return None
        f, q = self._dynamics(at - self._time)
        mean = f @ self._kf.x[:, 0]
        cov = f @ self._kf.P @ f.T + q
        return KinematicEstimate(
            timestamp=at,
            position_ned_m=_vec3(mean[:POS_DIM]),
            velocity_ned_mps=_vec3(mean[POS_DIM:]),
            covariance=tuple(tuple(float(v) for v in row) for row in cov),
            age_s=age,
        )

    def _dynamics(self, dt: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """dt için geçiş matrisi F ve süreç gürültüsü Q (eksen başına DWNA bloğu)."""
        f = np.eye(STATE_DIM)
        f[:POS_DIM, POS_DIM:] = dt * np.eye(POS_DIM)
        q = np.zeros((STATE_DIM, STATE_DIM))
        for axis, sigma in enumerate(self._accel_sigmas):
            idx = np.ix_([axis, axis + POS_DIM], [axis, axis + POS_DIM])
            q[idx] = Q_discrete_white_noise(dim=2, dt=dt, var=sigma**2)
        return f, q

    def _innovation_distance_sq(self, z: NDArray[np.float64]) -> float:
        """Tahmine göre Mahalanobis uzaklığının karesi: d² = yᵀ S⁻¹ y."""
        h, p = self._kf.H, self._kf.P
        innovation = z - h @ self._kf.x[:, 0]
        s = h @ p @ h.T + self._r
        return float(innovation @ np.linalg.solve(s, innovation))

    def _handle_outlier(
        self, timestamp: float, z: NDArray[np.float64], distance_sq: float
    ) -> FusionResult:
        self._rejections += 1
        if self._rejections >= self._cfg.max_consecutive_rejections:
            logger.warning(
                "GNSS: %d ölçüm art arda reddedildi (d²=%.1f), filtre yeni konuma çekiliyor",
                self._rejections,
                distance_sq,
            )
            self._reinitialize(timestamp, z)
            return FusionResult(FusionStatus.REINITIALIZED, timestamp, distance_sq)
        logger.debug("GNSS aykırı ölçüm: d²=%.1f > kapı=%.1f", distance_sq, self._gate)
        return FusionResult(FusionStatus.REJECTED_OUTLIER, timestamp, distance_sq)

    def _position_covariance(self) -> NDArray[np.float64]:
        return self._r.copy()

    def _velocity_covariance(self) -> NDArray[np.float64]:
        return np.eye(POS_DIM) * self._cfg.initial_velocity_sigma_mps**2

    def _set_state(
        self,
        position: NDArray[np.float64],
        velocity: NDArray[np.float64],
        timestamp: float,
    ) -> None:
        """Konumu ölçüme, hızı verilen değere kurar; belirsizlikleri başlangıç değerlerine açar."""
        self._kf.x = np.concatenate([position, velocity]).reshape(STATE_DIM, 1)
        cov = np.zeros((STATE_DIM, STATE_DIM))
        cov[:POS_DIM, :POS_DIM] = self._position_covariance()
        cov[POS_DIM:, POS_DIM:] = self._velocity_covariance()
        self._kf.P = cov
        self._time = timestamp
        self._last_accepted_time = timestamp
        self._rejections = 0

    def _initialize(self, timestamp: float, z: NDArray[np.float64]) -> None:
        self._set_state(z, np.zeros(POS_DIM), timestamp)

    def _reinitialize(self, timestamp: float, z: NDArray[np.float64]) -> None:
        self._set_state(z, self._kf.x[POS_DIM:, 0].copy(), timestamp)
