"""Bozuk hedef GNSS'i için gürbüz IMM Kalman filtresi.

Durum (yerel NED, bkz. geo.LocalFrame): x = [pn, pe, pd, vn, ve, vd] [m, m/s]; sıra
common.messages.TargetState kovaryansıyla aynıdır. Ölçüm yalnızca konumdur:

    z = H x + gürültü,   H = [I 0],   R = diag(σh², σh², σv²)

Hareket: hedefin tek bir modele uyduğu varsayılmaz. `motion_models` sakin düz, manevralı düz ve
dönüş (sağ/sol) modellerini tanımlar; `imm` bunları olasılıklarla yarıştırır. Böylece düz giden
hedefte filtre düzgün (sakin model), manevrada duyarlı (manevra/dönüş modeli) olur ve hedefin
manevra şiddeti önceden bilinmek zorunda kalmaz.

Gürbüzlük (şartname: GNSS kasıtlı olarak bozuk):
- Kapı: ölçüm, modellerin birleşik öngörüsüne göre Mahalanobis uzaklığının karesi
  d² = yᵀS⁻¹y ile sınanır (y = z - H x⁻, S = H P⁻ Hᵀ + R). d², ki-kare(3) dağılımının
  `gate_probability` kantilini aşarsa ölçüm aykırıdır ve kullanılmaz; filtre yalnızca öngörüyle
  ilerler (coast).
- Sıfırlama: art arda `max_consecutive_rejections` ölçüm reddedilirse ofset kalıcı sayılır
  (ör. uzun sapma, uzun kayıp sonrası gerçek manevra); konum yeni ölçüme çekilir, hız korunur ama
  belirsizliği açılır. Kalıcı bir ofsetin gerçek mi sahte mi olduğu GNSS'ten ayırt edilemez;
  bunu görüntü tabanlı takip çözer.
- Kayıp: ölçüm gelmediğinde `estimate(t)` modelleri ileri taşır; kovaryans büyür. Son kabul
  edilen ölçümden `max_prediction_age_s` fazla geçmişse durum geçersizdir (None).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray
from scipy.stats import chi2

from common.config import StateEstConfig
from common.messages import Covariance6, Vec3
from state_est.imm import ModelBank, collapse, correct, predict, propagate
from state_est.motion_models import POS_DIM, STATE_DIM, build_motion_models

logger = logging.getLogger(__name__)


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
    model_probabilities: (model adı, olasılık) çiftleri; hangi hareket modelinin baskın olduğu
        (ör. "turn+0.15" baskınsa hedef sağa dönüyor).
    """

    timestamp: float
    position_ned_m: Vec3
    velocity_ned_mps: Vec3
    covariance: Covariance6
    age_s: float
    model_probabilities: tuple[tuple[str, float], ...] = ()


def _vec3(values: NDArray[np.float64]) -> Vec3:
    return (float(values[0]), float(values[1]), float(values[2]))


class TargetGnssFilter:
    """Hedefin yerel NED konumu için kapılı IMM Kalman filtresi (durumludur)."""

    def __init__(self, config: StateEstConfig | None = None) -> None:
        self._cfg = config if config is not None else StateEstConfig()
        cfg = self._cfg
        self._models = build_motion_models(cfg)
        self._gate = float(chi2.ppf(cfg.gate_probability, df=POS_DIM))
        self._h = np.hstack([np.eye(POS_DIM), np.zeros((POS_DIM, POS_DIM))])
        self._r = np.diag([cfg.measurement_noise_pos_m**2] * 2 + [cfg.measurement_noise_alt_m**2])
        self._bank: ModelBank | None = None
        self._time: float | None = None  # durumun geçerli olduğu an (son öngörü/ölçüm)
        self._last_accepted_time: float | None = None
        self._rejections = 0

    @property
    def gate_threshold(self) -> float:
        """Kapı eşiği: d² bunu aşarsa ölçüm aykırıdır."""
        return self._gate

    @property
    def model_names(self) -> tuple[str, ...]:
        """Kullanılan hareket modellerinin adları (olasılık sırasıyla aynı)."""
        return tuple(model.name for model in self._models)

    @property
    def is_initialized(self) -> bool:
        return self._bank is not None

    def reset(self) -> None:
        """Filtreyi ilk ölçüm öncesi haline döndürür."""
        self._bank = None
        self._time = None
        self._last_accepted_time = None
        self._rejections = 0

    def update(self, timestamp: float, position_ned_m: Vec3) -> FusionResult:
        """Bir konum ölçümünü (yerel NED, [m]) işler. Zamanlar artan sırada verilmelidir."""
        z = np.asarray(position_ned_m, dtype=float)
        if not (math.isfinite(timestamp) and np.all(np.isfinite(z)) and z.shape == (POS_DIM,)):
            raise ValueError(f"ölçüm sonlu ve 3 boyutlu olmalı: {(timestamp, position_ned_m)}")

        if self._bank is None or self._time is None:
            self._start(timestamp, z, np.zeros(POS_DIM))
            return FusionResult(FusionStatus.INITIALIZED, timestamp)
        if timestamp < self._time:
            return FusionResult(FusionStatus.REJECTED_OUT_OF_ORDER, timestamp)

        # Öngörü her zaman işlenir; ret = yalnızca güncelleme yapılmaması demektir.
        prior = predict(
            self._bank, self._models, timestamp - self._time, self._cfg.model_dwell_time_s
        )
        self._time = timestamp
        distance_sq = self._innovation_distance_sq(prior, z)
        if distance_sq > self._gate:
            return self._handle_outlier(timestamp, z, prior, distance_sq)

        self._bank = correct(prior, z, self._h, self._r)
        self._rejections = 0
        self._last_accepted_time = timestamp
        return FusionResult(FusionStatus.ACCEPTED, timestamp, distance_sq)

    def estimate(self, timestamp: float) -> KinematicEstimate | None:
        """`timestamp` anındaki kestirim (modelleri ileri taşır; filtre durumunu değiştirmez).

        Son durum zamanından önceki bir an istenirse durum zamanındaki kestirim döner.
        Son kabul edilen ölçümden `max_prediction_age_s` fazla geçmişse None döner.
        """
        if self._bank is None or self._time is None or self._last_accepted_time is None:
            return None
        at = max(timestamp, self._time)
        age = at - self._last_accepted_time
        if age > self._cfg.max_prediction_age_s:
            return None
        moved = propagate(self._bank, self._models, at - self._time)
        mean, cov = collapse(moved)
        return KinematicEstimate(
            timestamp=at,
            position_ned_m=_vec3(mean[:POS_DIM]),
            velocity_ned_mps=_vec3(mean[POS_DIM:]),
            covariance=tuple(tuple(float(v) for v in row) for row in cov),
            age_s=age,
            model_probabilities=tuple(
                (model.name, float(p)) for model, p in zip(self._models, moved.probs, strict=True)
            ),
        )

    def _innovation_distance_sq(self, prior: ModelBank, z: NDArray[np.float64]) -> float:
        """Birleşik öngörüye göre Mahalanobis uzaklığının karesi: d² = yᵀ S⁻¹ y."""
        mean, cov = collapse(prior)
        innovation = z - self._h @ mean
        s = self._h @ cov @ self._h.T + self._r
        return float(innovation @ np.linalg.solve(s, innovation))

    def _handle_outlier(
        self, timestamp: float, z: NDArray[np.float64], prior: ModelBank, distance_sq: float
    ) -> FusionResult:
        self._rejections += 1
        if self._rejections >= self._cfg.max_consecutive_rejections:
            logger.warning(
                "GNSS: %d ölçüm art arda reddedildi (d²=%.1f), filtre yeni konuma çekiliyor",
                self._rejections,
                distance_sq,
            )
            self._start(timestamp, z, collapse(prior)[0][POS_DIM:])
            return FusionResult(FusionStatus.REINITIALIZED, timestamp, distance_sq)
        logger.debug("GNSS aykırı ölçüm: d²=%.1f > kapı=%.1f", distance_sq, self._gate)
        self._bank = prior  # ölçüm kullanılmadı, filtre öngörüyle ilerledi
        return FusionResult(FusionStatus.REJECTED_OUTLIER, timestamp, distance_sq)

    def _start(
        self, timestamp: float, position: NDArray[np.float64], velocity: NDArray[np.float64]
    ) -> None:
        """Konumu ölçüme, hızı verilen değere kurar; belirsizlikleri başlangıç değerlerine açar."""
        mean = np.concatenate([position, velocity])
        cov = np.zeros((STATE_DIM, STATE_DIM))
        cov[:POS_DIM, :POS_DIM] = self._r
        cov[POS_DIM:, POS_DIM:] = np.eye(POS_DIM) * self._cfg.initial_velocity_sigma_mps**2
        count = len(self._models)
        self._bank = ModelBank(
            means=np.tile(mean, (count, 1)),
            covs=np.tile(cov, (count, 1, 1)),
            probs=np.full(count, 1.0 / count),
        )
        self._time = timestamp
        self._last_accepted_time = timestamp
        self._rejections = 0
