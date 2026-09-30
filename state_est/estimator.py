"""Hedef durum kestirimcisi: GNSS filtresini mesaj sözleşmesine (TargetState) bağlar.

Görev: sunucudan gelen bozuk hedef GNSS'ini (TargetGnss) ve bizim telemetrimizi (OwnTelemetry)
alıp `TargetState` üretmek: hedefin **bizim uçağa göre** NED konumu ve yer eksenine göre hızı.

Filtre sabit bir yerel çerçevede (ilk hedef ölçümüne oturan LocalFrame) çalışır, çünkü uçak
hareket etse de hedefin hareket modeli yer eksenine göredir. Göreli vektör, çıktı anında bizim
uçağın bulunduğu noktadaki yerel NED'de hesaplanır (sözleşmedeki "uçağa göre NED" tanımı).

Şimdilik yalnızca GNSS kullanılır: `tracks` parametresi kabul edilir ve çıktı zamanını belirler,
ama kestirimi değiştirmez. Görüntü tabanlı kestirim sonraki iştir; şartname gereği görsel takip
başladıktan sonra hedef konumu için GNSS'e güvenilmemelidir (bu karar görev akışındadır,
bu sınıf yalnızca kendisine verilen ölçümü işler).
"""

from __future__ import annotations

import logging

from common.config import StateEstConfig
from common.messages import OwnTelemetry, TargetGnss, TargetState, Track
from state_est.geo import LocalFrame
from state_est.gnss_fusion import FusionResult, TargetGnssFilter

logger = logging.getLogger(__name__)


class StateEstimator:
    """GNSS tabanlı hedef durum kestirimcisi (durumludur)."""

    def __init__(self, config: StateEstConfig | None = None) -> None:
        self._cfg = config if config is not None else StateEstConfig()
        self._filter = TargetGnssFilter(self._cfg)
        self._frame: LocalFrame | None = None
        self._own: OwnTelemetry | None = None
        self._last_fusion: FusionResult | None = None

    @property
    def last_fusion(self) -> FusionResult | None:
        """En son hedef GNSS ölçümünün işlenme sonucu (kabul/ret nedeni); log ve telemetri için."""
        return self._last_fusion

    def reset(self) -> None:
        """Bütün durumu unutur (yeni müsabaka/görev)."""
        self._filter.reset()
        self._frame = None
        self._own = None
        self._last_fusion = None

    def update(
        self,
        tracks: list[Track],
        target_gnss: TargetGnss | None = None,
        own: OwnTelemetry | None = None,
    ) -> TargetState | None:
        """Yeni verileri işler ve en güncel zamandaki hedef durumunu döndürür.

        Çıktı zamanı, verilen girdilerin en yenisidir (kare, telemetri ya da GNSS zamanı).
        Hedef ölçümü hiç gelmediyse, bizim telemetri eskiyse ya da hedef verisi
        `max_prediction_age_s`'den eskiyse None döner.
        """
        self._ingest_own(own)
        self._ingest_target(target_gnss)
        timestamps = [t.timestamp for t in tracks]
        timestamps += [item.timestamp for item in (target_gnss, own) if item is not None]
        if not timestamps:
            return None
        return self._state_at(max(timestamps))

    def _ingest_own(self, own: OwnTelemetry | None) -> None:
        if own is not None and (self._own is None or own.timestamp >= self._own.timestamp):
            self._own = own

    def _ingest_target(self, fix: TargetGnss | None) -> None:
        if fix is None:
            return
        if self._frame is None:
            self._frame = LocalFrame(fix.lat_deg, fix.lon_deg, fix.alt_m)
        ned = self._frame.to_ned(fix.lat_deg, fix.lon_deg, fix.alt_m)
        self._last_fusion = self._filter.update(fix.timestamp, ned)
        logger.debug("hedef GNSS işlendi: %s", self._last_fusion.status.value)

    def _state_at(self, timestamp: float) -> TargetState | None:
        own, frame = self._own, self._frame
        if own is None or frame is None:
            return None
        if timestamp - own.timestamp > self._cfg.max_own_telemetry_age_s:
            return None
        estimate = self._filter.estimate(timestamp)
        if estimate is None:
            return None
        target_geodetic = frame.to_geodetic(estimate.position_ned_m)
        own_frame = LocalFrame(own.lat_deg, own.lon_deg, own.alt_m)
        return TargetState(
            position_ned_m=own_frame.to_ned(*target_geodetic),
            velocity_ned_mps=estimate.velocity_ned_mps,
            timestamp=estimate.timestamp,
            covariance=estimate.covariance,
        )
