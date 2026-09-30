"""Kayıtlı hedef GNSS'ini filtreden geçirir ve filtrenin veriyle tutarlılığını raporlar.

Gerçek yarışmada hedefin gerçek konumu bilinmez, elimizde yalnızca bozuk GNSS vardır. Bu yüzden
gerçek değer gerektirmeyen bir tutarlılık testi kullanılır: **NIS** (normalized innovation squared).
Filtre doğru ayarlıysa her kabul edilen ölçümün d² = yᵀS⁻¹y değeri ki-kare(3) dağılır, ortalaması
≈ 3 olur. Ortalama bunun belirgin üstündeyse filtre fazla güveniyor (gürültü ya da manevra küçük
varsayılmış), çok altındaysa fazla temkinlidir.

    python -m state_est.replay kayit.csv                      # kaydı analiz et
    python -m state_est.replay --simulate ornek.csv           # deneme için sahte kayıt üret

Kayıt biçimi (CSV, başlık satırı zorunlu): timestamp,lat_deg,lon_deg,alt_m[,speed_mps]
Geçersiz satırlar (imkânsız enlem, sayı olmayan alan...) çökertmez, sayılıp raporlanır.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import statistics
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.stats import chi2

from common.config import StateEstConfig, load_config
from common.messages import TargetGnss
from state_est.evaluate import DEFAULT_SCENARIOS, REFERENCE_ORIGIN, Scenario
from state_est.geo import LocalFrame
from state_est.gnss_fusion import FusionStatus, TargetGnssFilter
from state_est.gnss_sim import GnssFaultSimulator

REQUIRED_COLUMNS = ("timestamp", "lat_deg", "lon_deg", "alt_m")
CSV_HEADER = (*REQUIRED_COLUMNS, "speed_mps")

NOMINAL_NIS = 3.0  # ölçüm boyutu (konum: 3) kadar serbestlik derecesi
CONSERVATIVE_NIS_FRACTION = 0.5  # NIS bunun altındaysa filtre fazla temkinli sayılır
UPPER_TAIL_PROBABILITY = 0.975  # "fazla güveniyor" sınırı: ki-kare ortalamasının %97,5 kantili
MIN_ACCEPTED_FOR_NIS = 20
GAP_FACTOR = 3.0  # ortanca aralığın bu katından uzun aralıklar "boşluk" sayılır
HIGH_REJECTION_RATE = 0.02
SEARCH_SCALE_RANGE = (0.05, 20.0)
SEARCH_ITERATIONS = 8
SEARCH_MAX_FIXES = 1500  # ölçek aramasında en çok bu kadar ölçüm kullanılır (süre için)


@dataclass(frozen=True, slots=True)
class ReplayReport:
    """Bir GNSS kaydının filtreyle tekrar oynatılmasının özeti."""

    rows: int
    invalid_rows: int
    accepted: int
    rejected: int
    reinitializations: int
    out_of_order: int
    duration_s: float
    median_interval_s: float
    max_gap_s: float
    gaps: int
    mean_nis: float | None
    nis_lower_bound: float
    nis_upper_bound: float
    model_occupancy: tuple[tuple[str, float], ...]
    measurement_noise_pos_m: float
    measurement_noise_alt_m: float
    suggested_noise_scale: float | None = None

    @property
    def consistent(self) -> bool:
        """NIS kabul aralığında mı (yeterli veri varsa)."""
        return (
            self.mean_nis is not None
            and self.nis_lower_bound <= self.mean_nis <= self.nis_upper_bound
        )


def load_gnss_log(path: Path) -> tuple[list[TargetGnss], int]:
    """CSV'den hedef GNSS ölçümlerini okur. (geçerli ölçümler, geçersiz satır sayısı) döner."""
    fixes: list[TargetGnss] = []
    invalid = 0
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [name for name in REQUIRED_COLUMNS if name not in (reader.fieldnames or ())]
        if missing:
            raise ValueError(
                f"CSV'de zorunlu sütun(lar) yok: {missing}. Beklenen başlık: {','.join(CSV_HEADER)}"
            )
        for row in reader:
            try:
                fixes.append(
                    TargetGnss(
                        lat_deg=float(row["lat_deg"]),
                        lon_deg=float(row["lon_deg"]),
                        alt_m=float(row["alt_m"]),
                        speed_mps=float(row.get("speed_mps") or 0.0),
                        timestamp=float(row["timestamp"]),
                    )
                )
            except (TypeError, ValueError):
                invalid += 1
    return fixes, invalid


def write_simulated_log(path: Path, scenario: Scenario) -> None:
    """Bozuk GNSS simülatöründen örnek bir kayıt dosyası yazar (biçimi denemek için)."""
    simulator = GnssFaultSimulator(
        scenario.faults, LocalFrame(*REFERENCE_ORIGIN), seed=scenario.seed
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_HEADER)
        for k in range(scenario.sample_count):
            fix = simulator.observe(scenario.trajectory, k * scenario.sample_period_s).fix
            if fix is not None:
                writer.writerow([fix.timestamp, fix.lat_deg, fix.lon_deg, fix.alt_m, fix.speed_mps])


@dataclass(frozen=True, slots=True)
class _Pass:
    """Bir tekrar oynatmanın ham sonuçları."""

    statuses: list[FusionStatus]
    nis: list[float]
    occupancy: tuple[tuple[str, float], ...]


def _run_filter(fixes: list[TargetGnss], config: StateEstConfig) -> _Pass:
    frame = LocalFrame(fixes[0].lat_deg, fixes[0].lon_deg, fixes[0].alt_m)
    kalman = TargetGnssFilter(config)
    statuses: list[FusionStatus] = []
    nis: list[float] = []
    probability_sum = np.zeros(len(kalman.model_names))
    for fix in fixes:
        result = kalman.update(fix.timestamp, frame.to_ned(fix.lat_deg, fix.lon_deg, fix.alt_m))
        statuses.append(result.status)
        if result.status is FusionStatus.ACCEPTED and result.mahalanobis_sq is not None:
            nis.append(result.mahalanobis_sq)
        if result.is_accepted and (estimate := kalman.estimate(fix.timestamp)) is not None:
            probability_sum += [p for _, p in estimate.model_probabilities]
    total = probability_sum.sum()
    shares = probability_sum / total if total > 0 else probability_sum
    return _Pass(statuses, nis, tuple(zip(kalman.model_names, map(float, shares), strict=True)))


def _scaled(config: StateEstConfig, scale: float) -> StateEstConfig:
    return dataclasses.replace(
        config,
        measurement_noise_pos_m=config.measurement_noise_pos_m * scale,
        measurement_noise_alt_m=config.measurement_noise_alt_m * scale,
    )


def _mean_nis(fixes: list[TargetGnss], config: StateEstConfig) -> float | None:
    nis = _run_filter(fixes, config).nis
    return float(np.mean(nis)) if len(nis) >= MIN_ACCEPTED_FOR_NIS else None


def _suggest_noise_scale(fixes: list[TargetGnss], config: StateEstConfig) -> float | None:
    """Ortalama NIS'i nominal değere (3) getiren ölçüm gürültüsü ölçeğini ikili aramayla bulur.

    Basit bir sqrt(NIS/3) formülü yanlış olurdu: S içinde gürültüden bağımsız (süreç gürültüsü)
    terimler de vardır. Bu yüzden kayıt, aday ölçeklerle gerçekten tekrar oynatılır.
    """
    subset = fixes[:SEARCH_MAX_FIXES]
    low, high = np.log(SEARCH_SCALE_RANGE[0]), np.log(SEARCH_SCALE_RANGE[1])
    at_low, at_high = (_mean_nis(subset, _scaled(config, float(np.exp(x)))) for x in (low, high))
    if at_low is None or at_high is None or not at_high <= NOMINAL_NIS <= at_low:
        return None  # aralıkta kökü yok: gürültü ayarıyla düzelmeyen bir uyumsuzluk
    for _ in range(SEARCH_ITERATIONS):
        middle = (low + high) / 2.0
        value = _mean_nis(subset, _scaled(config, float(np.exp(middle))))
        if value is None:
            return None
        low, high = (middle, high) if value > NOMINAL_NIS else (low, middle)
    return float(np.exp((low + high) / 2.0))


def _interval_stats(fixes: list[TargetGnss]) -> tuple[float, float, int]:
    intervals = [b.timestamp - a.timestamp for a, b in pairwise(fixes)]
    positive = [dt for dt in intervals if dt > 0.0]
    if not positive:
        return 0.0, 0.0, 0
    median = statistics.median(positive)
    return median, max(positive), sum(dt > GAP_FACTOR * median for dt in positive)


def replay(
    fixes: list[TargetGnss], config: StateEstConfig | None = None, invalid_rows: int = 0
) -> ReplayReport:
    """Ölçüm kaydını filtreden geçirir; tutarlılık (NIS), ret/boşluk sayıları ve öneri üretir."""
    if not fixes:
        raise ValueError("kayıtta geçerli ölçüm yok")
    cfg = config if config is not None else StateEstConfig()
    result = _run_filter(fixes, cfg)
    count = len(result.nis)
    mean_nis = float(np.mean(result.nis)) if count >= MIN_ACCEPTED_FOR_NIS else None
    upper = float(chi2.ppf(UPPER_TAIL_PROBABILITY, NOMINAL_NIS * max(count, 1)) / max(count, 1))
    median_dt, max_gap, gaps = _interval_stats(fixes)

    suggestion = None
    if mean_nis is not None and not (CONSERVATIVE_NIS_FRACTION * NOMINAL_NIS <= mean_nis <= upper):
        suggestion = _suggest_noise_scale(fixes, cfg)
    return ReplayReport(
        rows=len(fixes),
        invalid_rows=invalid_rows,
        accepted=sum(
            s in (FusionStatus.ACCEPTED, FusionStatus.INITIALIZED) for s in result.statuses
        ),
        rejected=result.statuses.count(FusionStatus.REJECTED_OUTLIER),
        reinitializations=result.statuses.count(FusionStatus.REINITIALIZED),
        out_of_order=result.statuses.count(FusionStatus.REJECTED_OUT_OF_ORDER),
        duration_s=fixes[-1].timestamp - fixes[0].timestamp,
        median_interval_s=median_dt,
        max_gap_s=max_gap,
        gaps=gaps,
        mean_nis=mean_nis,
        nis_lower_bound=CONSERVATIVE_NIS_FRACTION * NOMINAL_NIS,
        nis_upper_bound=upper,
        model_occupancy=result.occupancy,
        measurement_noise_pos_m=cfg.measurement_noise_pos_m,
        measurement_noise_alt_m=cfg.measurement_noise_alt_m,
        suggested_noise_scale=suggestion,
    )


def _verdict(report: ReplayReport) -> list[str]:
    """Bulguları ve (varsa) ayar önerilerini kısa cümlelere döker."""
    lines = []
    if report.mean_nis is None:
        lines.append(
            f"yetersiz veri: NIS için en az {MIN_ACCEPTED_FOR_NIS} kabul edilen ölçüm gerekir"
        )
    elif report.mean_nis > report.nis_upper_bound:
        lines.append(
            "TUTARSIZ: filtre gerekenden fazla güveniyor "
            "(ölçüm gürültüsü ya da manevra küçük varsayılmış)"
        )
    elif report.mean_nis < report.nis_lower_bound:
        lines.append("fazla temkinli: gürültü büyük varsayılmış, ölçümlere yeterince güvenilmiyor")
    else:
        lines.append("tutarlı: gürültü varsayımları veriyle uyumlu")

    scale = report.suggested_noise_scale
    if scale is not None:
        pos, alt = report.measurement_noise_pos_m, report.measurement_noise_alt_m
        lines.append(
            f"öneri: measurement_noise_pos_m ≈ {pos * scale:.1f} (şimdi {pos:.1f}), "
            f"measurement_noise_alt_m ≈ {alt * scale:.1f} (şimdi {alt:.1f})"
        )
    elif report.mean_nis is not None and not report.consistent:
        lines.append(
            "gürültü ölçeği tek başına düzeltmiyor: hareket modellerini "
            "(maneuver_accel_mps2) gözden geçirin"
        )

    rejection_rate = report.rejected / max(report.rows, 1)
    if rejection_rate > HIGH_REJECTION_RATE:
        lines.append(
            f"yüksek ret oranı (%{100 * rejection_rate:.1f}): GNSS sıçramalı ya da model yetersiz"
        )
    if report.reinitializations:
        lines.append(
            f"{report.reinitializations} kez yeniden başlatıldı: kalıcı ofset/sahtecilik olabilir"
        )
    return lines


def format_replay_report(report: ReplayReport) -> str:
    """Raporu okunaklı metne çevirir."""
    occupancy = ", ".join(f"{name} {share:.0%}" for name, share in report.model_occupancy)
    nis = "yok" if report.mean_nis is None else f"{report.mean_nis:.2f}"
    lines = [
        f"kayıt: {report.rows} geçerli satır ({report.invalid_rows} geçersiz), "
        f"{report.duration_s:.0f} sn, ortanca aralık {report.median_interval_s:.2f} sn, "
        f"en büyük boşluk {report.max_gap_s:.1f} sn ({report.gaps} boşluk)",
        f"filtre: {report.accepted} kabul, {report.rejected} ret, "
        f"{report.reinitializations} yeniden başlatma, {report.out_of_order} sırasız",
        f"model kullanımı: {occupancy}",
        f"NIS (beklenen ≈ {NOMINAL_NIS:.0f}): ortalama {nis}, kabul aralığı "
        f"{report.nis_lower_bound:.2f}-{report.nis_upper_bound:.2f}",
        *_verdict(report),
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kayıtlı hedef GNSS'ini filtreyle tekrar oynat")
    parser.add_argument("log", nargs="?", type=Path, help="GNSS kaydı (CSV)")
    parser.add_argument("--config", default=None, help="TOML ayar dosyası")
    parser.add_argument("--simulate", type=Path, default=None, help="örnek kayıt dosyası üret")
    parser.add_argument(
        "--scenario", default=DEFAULT_SCENARIOS[0].name, help="--simulate için senaryo"
    )
    args = parser.parse_args(argv)

    if args.simulate is not None:
        scenario = next((s for s in DEFAULT_SCENARIOS if s.name == args.scenario), None)
        if scenario is None:
            parser.error(f"bilinmeyen senaryo: {args.scenario}")
        write_simulated_log(args.simulate, scenario)
        print(f"örnek kayıt yazıldı: {args.simulate}")
        return 0
    if args.log is None or not args.log.is_file():
        parser.error("analiz edilecek kayıt dosyası verilmedi ya da bulunamadı")
    fixes, invalid = load_gnss_log(args.log)
    print(format_replay_report(replay(fixes, load_config(args.config).state_est, invalid)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
