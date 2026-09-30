"""Filtre doğrulaması: bozuk GNSS senaryoları üretir, ham ölçümle filtre çıktısını gerçek
yörüngeye karşı ölçer ve tablo basar.

    python -m state_est.evaluate                 # tüm varsayılan senaryolar, tablo
    python -m state_est.evaluate --plot runs/    # her senaryo için grafik de üretir
    python -m state_est.evaluate --single-model  # karşılaştırma: tek sabit-hız modelli filtre

Ölçütler (hepsi gerçek yörüngeye göre, 3B konum hatası):
- raw_rmse_m: teslim edilen ham GNSS ölçümlerinin RMSE'si (sıçramalar dahil, yani "GNSS'e
  olduğu gibi güvenseydik" hatası).
- filtered_rmse_m: aynı anlarda filtre kestiriminin RMSE'si.
- jumps_rejected / jumps_injected: sıçramalı ölçümlerin kaçı kapıya takıldı.
- false_rejections: hiç bozulmamış ölçümlerden kaçı yanlışlıkla reddedildi.
- max_coast_error_m: veri kaybı anlarında (yalnız tahminle) en büyük konum hatası.
- max_hold_error_m: aynı anlarda "son ölçümü sabit tut" yönteminin en büyük hatası; filtre bundan
  iyi olmalı.
- unavailable: ilk ölçümden sonra filtrenin kestirim veremediği (veri çok eski) adım sayısı.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from common.config import StateEstConfig
from common.messages import Vec3
from state_est.geo import LocalFrame
from state_est.gnss_fusion import FusionStatus, TargetGnssFilter
from state_est.gnss_sim import Fault, GnssFaultConfig, GnssFaultSimulator
from state_est.trajectories import (
    OrbitTrajectory,
    RacetrackTrajectory,
    StraightTrajectory,
    Trajectory,
)

REFERENCE_ORIGIN = (39.9334, 32.8597, 850.0)  # simülasyon çerçevesinin orijini (Ankara civarı)

# Karşılaştırma tabanı: IMM olmadan tek sabit-hız modeli (ilk sürümün varsayılanı).
SINGLE_MODEL_CONFIG = StateEstConfig(
    quiet_accel_mps2=3.0, maneuver_accel_mps2=0.0, turn_rates_rps=()
)


@dataclass(frozen=True, slots=True)
class Scenario:
    """Bir deney: gerçek yörünge + arıza ayarı + süre + tohum."""

    name: str
    trajectory: Trajectory
    faults: GnssFaultConfig
    duration_s: float = 200.0
    sample_period_s: float = 1.0  # sunucu hedef telemetrisini 1 Hz verir
    seed: int = 0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.duration_s) and self.duration_s > 0.0):
            raise ValueError(f"duration_s pozitif olmalı, gelen: {self.duration_s}")
        if not (math.isfinite(self.sample_period_s) and self.sample_period_s > 0.0):
            raise ValueError(f"sample_period_s pozitif olmalı, gelen: {self.sample_period_s}")

    @property
    def sample_count(self) -> int:
        return int(self.duration_s / self.sample_period_s) + 1


@dataclass(frozen=True, slots=True)
class SampleRecord:
    """Bir simülasyon adımı: gerçek değer, teslim edilen ölçüm ve filtre çıktısı (yerel NED, m)."""

    t: float
    faults: Fault
    truth_ned_m: Vec3
    measured_ned_m: Vec3 | None
    estimate_ned_m: Vec3 | None
    status: FusionStatus | None
    model_probabilities: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True, slots=True)
class ScenarioReport:
    """Bir senaryonun özet ölçütleri."""

    name: str
    samples: int
    dropouts: int
    jumps_injected: int
    jumps_rejected: int
    false_rejections: int
    reinitializations: int
    unavailable: int
    raw_rmse_m: float
    filtered_rmse_m: float
    max_coast_error_m: float
    max_hold_error_m: float

    @property
    def improvement(self) -> float:
        """Filtrenin RMSE'yi ham veriye göre ne kadar düşürdüğü (0.6 = %60)."""
        return 1.0 - self.filtered_rmse_m / self.raw_rmse_m if self.raw_rmse_m > 0 else 0.0


def trace_scenario(scenario: Scenario, config: StateEstConfig | None = None) -> list[SampleRecord]:
    """Senaryoyu koşturur; her adım için kayıt döndürür (grafik ve ölçüm için)."""
    frame = LocalFrame(*REFERENCE_ORIGIN)
    simulator = GnssFaultSimulator(scenario.faults, frame, seed=scenario.seed)
    kalman = TargetGnssFilter(config)
    records: list[SampleRecord] = []
    for k in range(scenario.sample_count):
        t = k * scenario.sample_period_s
        observation = simulator.observe(scenario.trajectory, t)
        measured: Vec3 | None = None
        status: FusionStatus | None = None
        if observation.fix is not None:
            fix = observation.fix
            measured = frame.to_ned(fix.lat_deg, fix.lon_deg, fix.alt_m)
            status = kalman.update(t, measured).status
        estimate = kalman.estimate(t)
        records.append(
            SampleRecord(
                t=t,
                faults=observation.faults,
                truth_ned_m=scenario.trajectory.at(t).position_ned_m,
                measured_ned_m=measured,
                estimate_ned_m=None if estimate is None else estimate.position_ned_m,
                status=status,
                model_probabilities=() if estimate is None else estimate.model_probabilities,
            )
        )
    return records


def _errors(records: list[SampleRecord], *, use_estimate: bool) -> np.ndarray:
    """Teslim edilen ölçümlü adımlarda 3B konum hatası; `use_estimate` ise filtre çıktısı."""
    errors = []
    for r in records:
        value = r.estimate_ned_m if use_estimate else r.measured_ned_m
        if r.measured_ned_m is not None and value is not None:
            errors.append(np.linalg.norm(np.subtract(value, r.truth_ned_m)))
    return np.asarray(errors, dtype=float)


def _rmse(errors: np.ndarray) -> float:
    return float(np.sqrt(np.mean(errors**2))) if errors.size else 0.0


def _max_hold_error(records: list[SampleRecord]) -> float:
    """Veri kaybında son teslim edilen ölçümü sabit tutmanın en büyük hatası (taban çizgisi)."""
    last_measured: Vec3 | None = None
    worst = 0.0
    for r in records:
        if r.measured_ned_m is not None:
            last_measured = r.measured_ned_m
        elif Fault.DROPOUT in r.faults and last_measured is not None:
            worst = max(worst, float(np.linalg.norm(np.subtract(last_measured, r.truth_ned_m))))
    return worst


def summarize(name: str, records: list[SampleRecord]) -> ScenarioReport:
    """Kayıtlardan özet ölçütleri hesaplar."""
    delivered = [r for r in records if r.measured_ned_m is not None]
    jumped = [r for r in delivered if Fault.JUMP in r.faults]
    clean = [r for r in delivered if r.faults is Fault.NONE]
    lost = [r for r in records if Fault.DROPOUT in r.faults]
    first_fix = next((i for i, r in enumerate(records) if r.measured_ned_m is not None), None)
    after_init = records[first_fix:] if first_fix is not None else []
    coast = [
        np.linalg.norm(np.subtract(r.estimate_ned_m, r.truth_ned_m))
        for r in lost
        if r.estimate_ned_m is not None
    ]
    return ScenarioReport(
        name=name,
        samples=len(records),
        dropouts=len(lost),
        jumps_injected=len(jumped),
        jumps_rejected=sum(r.status is FusionStatus.REJECTED_OUTLIER for r in jumped),
        false_rejections=sum(r.status is FusionStatus.REJECTED_OUTLIER for r in clean),
        reinitializations=sum(r.status is FusionStatus.REINITIALIZED for r in records),
        unavailable=sum(r.estimate_ned_m is None for r in after_init),
        raw_rmse_m=_rmse(_errors(records, use_estimate=False)),
        filtered_rmse_m=_rmse(_errors(records, use_estimate=True)),
        max_coast_error_m=float(max(coast)) if coast else 0.0,
        max_hold_error_m=_max_hold_error(records),
    )


def run_scenario(scenario: Scenario, config: StateEstConfig | None = None) -> ScenarioReport:
    """Senaryoyu koşturur ve özet ölçütleri döndürür."""
    return summarize(scenario.name, trace_scenario(scenario, config))


_ORBIT = OrbitTrajectory(center_ned_m=(0.0, 0.0), radius_m=150.0, speed_mps=20.0, altitude_m=120.0)
_LINE = StraightTrajectory(start_ned_m=(-900.0, -600.0, -150.0), velocity_ned_mps=(15.0, 10.0, 0.0))
_RACE = RacetrackTrajectory(
    center_ned_m=(0.0, 0.0),
    straight_length_m=600.0,
    turn_radius_m=120.0,
    speed_mps=20.0,
    altitude_m=120.0,
    heading_rad=0.4,
)
_TIGHT_ORBIT = OrbitTrajectory(  # merkezcil ivme ~10 m/s²: sert manevra
    center_ned_m=(0.0, 0.0), radius_m=60.0, speed_mps=25.0, altitude_m=120.0
)
_NOISE_ONLY = GnssFaultConfig(jump_probability=0.0, dropout_start_probability=0.0)

DEFAULT_SCENARIOS: tuple[Scenario, ...] = (
    Scenario("orbit_noise", _ORBIT, _NOISE_ONLY, seed=1),
    Scenario(
        "orbit_jumps",
        _ORBIT,
        replace(_NOISE_ONLY, jump_probability=0.05),
        seed=2,
    ),
    Scenario(
        "orbit_dropouts",
        _ORBIT,
        replace(_NOISE_ONLY, dropout_start_probability=0.08, dropout_mean_length_samples=4.0),
        seed=3,
    ),
    Scenario(
        "orbit_all_faults",
        _ORBIT,
        GnssFaultConfig(
            jump_probability=0.04,
            jump_duration_samples=2,
            dropout_start_probability=0.05,
            latency_s=0.5,
        ),
        seed=4,
    ),
    Scenario("line_all_faults", _LINE, GnssFaultConfig(), seed=5),
    Scenario("race_all_faults", _RACE, GnssFaultConfig(), duration_s=300.0, seed=6),
    Scenario("orbit_aggressive", _TIGHT_ORBIT, _NOISE_ONLY, seed=7),
)


def format_reports(reports: list[ScenarioReport]) -> str:
    """Senaryo sonuçlarını hizalı tablo olarak biçimler."""
    header = (
        f"{'senaryo':<18}{'örnek':>6}{'kayıp':>6}{'sıçrama':>9}{'yanlış ret':>11}"
        f"{'RMSE ham':>10}{'RMSE filtre':>12}{'iyileşme':>9}{'coast':>8}{'hold':>8}{'yok':>5}"
    )
    lines = [header, "-" * len(header)]
    for r in reports:
        jumps = f"{r.jumps_rejected}/{r.jumps_injected}"
        lines.append(
            f"{r.name:<18}{r.samples:>6}{r.dropouts:>6}{jumps:>9}{r.false_rejections:>11}"
            f"{r.raw_rmse_m:>9.1f}m{r.filtered_rmse_m:>11.1f}m{r.improvement:>8.0%}"
            f"{r.max_coast_error_m:>7.0f}m{r.max_hold_error_m:>7.0f}m{r.unavailable:>5}"
        )
    lines.append(
        "sıçrama: reddedilen/enjekte. RMSE: 3B konum hatası. Kayıpta en büyük hata:\n"
        "coast = filtre tahmini, hold = son ölçümü sabit tutma.\n"
        "yok = kestirim verilemeyen adım sayısı."
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bozuk GNSS senaryolarında filtre doğrulaması")
    parser.add_argument("--plot", type=Path, default=None, help="grafiklerin yazılacağı klasör")
    parser.add_argument("--scenario", default=None, help="yalnızca bu adlı senaryo")
    parser.add_argument(
        "--single-model",
        action="store_true",
        help="IMM yerine tek sabit-hız modeli (karşılaştırma)",
    )
    args = parser.parse_args(argv)

    scenarios = [s for s in DEFAULT_SCENARIOS if args.scenario in (None, s.name)]
    if not scenarios:
        parser.error(f"bilinmeyen senaryo: {args.scenario}")
    config = SINGLE_MODEL_CONFIG if args.single_model else None
    traces = {s.name: trace_scenario(s, config) for s in scenarios}
    print(format_reports([summarize(name, records) for name, records in traces.items()]))
    if args.plot is not None:
        from state_est.plotting import plot_trace  # matplotlib yalnız grafik istenince yüklenir

        args.plot.mkdir(parents=True, exist_ok=True)
        for name, records in traces.items():
            plot_trace(name, records, args.plot / f"{name}.png")
        print(f"grafikler: {args.plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
