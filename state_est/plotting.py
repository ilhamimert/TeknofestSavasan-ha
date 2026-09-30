"""Senaryo izinin grafiği (evaluate --plot). matplotlib yalnızca burada kullanılır."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from state_est.evaluate import SampleRecord
from state_est.gnss_sim import Fault

# Okabe-Ito renk körlüğü dostu palet
_TRUTH, _RAW, _JUMP, _FILTER, _LOST = "#000000", "#999999", "#D55E00", "#0072B2", "#E69F00"
_MODEL_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#E69F00")


def _stack(points: list[tuple[float, float, float]]) -> np.ndarray:
    return np.array(points, dtype=float).reshape(-1, 3)


def plot_trace(name: str, records: list[SampleRecord], path: Path) -> None:
    """Üstten görünüm (kuzey-doğu) ve zamana göre konum hatasını PNG olarak yazar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure = Figure(figsize=(10, 11), layout="constrained")
    top, middle, bottom = figure.subplots(3, 1, gridspec_kw={"height_ratios": [3, 2, 1.5]})

    truth = _stack([r.truth_ned_m for r in records])
    measured = [r for r in records if r.measured_ned_m is not None]
    jumped = [r for r in measured if Fault.JUMP in r.faults]
    estimated = [r for r in records if r.estimate_ned_m is not None]

    top.plot(truth[:, 1], truth[:, 0], color=_TRUTH, lw=1.2, label="gerçek yörünge")
    if measured:
        raw = _stack([r.measured_ned_m for r in measured if r.measured_ned_m is not None])
        top.scatter(raw[:, 1], raw[:, 0], s=10, color=_RAW, label="ham GNSS")
    if jumped:
        bad = _stack([r.measured_ned_m for r in jumped if r.measured_ned_m is not None])
        top.scatter(bad[:, 1], bad[:, 0], s=40, marker="x", color=_JUMP, label="sıçrama")
    if estimated:
        est = _stack([r.estimate_ned_m for r in estimated if r.estimate_ned_m is not None])
        top.plot(est[:, 1], est[:, 0], color=_FILTER, lw=1.6, label="filtre kestirimi")
    top.set(xlabel="doğu [m]", ylabel="kuzey [m]", title=f"{name}: üstten görünüm")
    top.set_aspect("equal", adjustable="datalim")
    _legend(top, loc="lower left")
    top.grid(alpha=0.3)

    _plot_error(middle, records)
    _plot_model_probabilities(bottom, records)
    figure.savefig(path, dpi=130)


def _legend(axis: Axes, **options: Any) -> None:
    """Etiketli çizim yoksa legend çağırmaz (matplotlib uyarı verir)."""
    if axis.get_legend_handles_labels()[0]:
        axis.legend(**options)


def _plot_error(axis: Axes, records: list[SampleRecord]) -> None:
    t = np.array([r.t for r in records], dtype=float)
    for r in records:
        if Fault.DROPOUT in r.faults:
            axis.axvspan(r.t - 0.5, r.t + 0.5, color=_LOST, alpha=0.25, lw=0)
    raw_err = [
        (r.t, float(np.linalg.norm(np.subtract(r.measured_ned_m, r.truth_ned_m))))
        for r in records
        if r.measured_ned_m is not None
    ]
    est_err = [
        (r.t, float(np.linalg.norm(np.subtract(r.estimate_ned_m, r.truth_ned_m))))
        for r in records
        if r.estimate_ned_m is not None
    ]
    if raw_err:
        axis.plot(*zip(*raw_err, strict=True), ".", color=_RAW, label="ham GNSS hatası")
    if est_err:
        axis.plot(*zip(*est_err, strict=True), "-", color=_FILTER, label="filtre hatası")
    axis.set(ylabel="3B konum hatası [m]", title="hata (turuncu: veri kaybı)")
    if t.size:
        axis.set_xlim(t[0], t[-1])
    axis.set_yscale("symlog", linthresh=10.0)
    axis.set_ylim(bottom=0.0)
    _legend(axis, loc="upper right", ncol=2)
    axis.grid(alpha=0.3)


def _plot_model_probabilities(axis: Axes, records: list[SampleRecord]) -> None:
    """Filtrenin hangi hareket modeline ne kadar güvendiği (IMM model olasılıkları)."""
    series = [(r.t, dict(r.model_probabilities)) for r in records if r.model_probabilities]
    if series:
        times = [t for t, _ in series]
        for color, name in zip(_MODEL_COLORS, series[0][1], strict=False):
            axis.plot(times, [probs[name] for _, probs in series], color=color, lw=1.4, label=name)
        axis.set_xlim(records[0].t, records[-1].t)
    axis.set(xlabel="zaman [s]", ylabel="model olasılığı", title="IMM: hangi hareket modeli baskın")
    axis.set_ylim(0.0, 1.02)
    _legend(axis, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=4, frameon=False)
    axis.grid(alpha=0.3)
