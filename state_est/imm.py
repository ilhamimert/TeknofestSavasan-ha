"""IMM (Interacting Multiple Model) filtresinin matematiksel çekirdeği.

Fikir: hedef tek bir hareket modeline uymayabilir (düz gider, sonra döner). Birkaç modelin her
biri kendi Kalman filtresini koşturur; hangisinin veriye uyduğu olasılıklarla izlenir. Bir adım:

1. Karıştırma: modeller arası geçiş olasılıklarıyla her modelin başlangıç durumu, diğer
   modellerin durumlarının ağırlıklı ortalaması olarak kurulur.
2. Öngörü: her model kendi F ve Q'suyla ilerler.
3. Düzeltme: her model ölçümle güncellenir; modelin ölçümü ne kadar iyi açıkladığı (olabilirlik)
   model olasılıklarını günceller.
4. Birleştirme: modellerin ağırlıklı ortalaması çıktı olarak verilir (`collapse`).

Bütün fonksiyonlar saftır: girdiyi değiştirmez, yeni `ModelBank` döndürür. Hesaplar modeller
üzerinde toplu (vektörize) yapılır. Kalman denklemleri filterpy'nin `KalmanFilter` ve
`IMMEstimator`'ıyla adım adım karşılaştırılarak sınanır (tests/test_imm.py); çalışma zamanında
filterpy gerekmez.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from state_est.motion_models import STATE_DIM, MotionModel

MIN_MODEL_PROBABILITY = 1e-4  # bir model olasılığı sıfırlanıp bir daha canlanamaz hale gelmesin
_PROBABILITY_TOLERANCE = 1e-6

Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class ModelBank:
    """Her modelin durum ortalaması, kovaryansı ve olasılığı. Diziler salt okunurdur."""

    means: Array  # (m, 6)
    covs: Array  # (m, 6, 6)
    probs: Array  # (m,)

    def __post_init__(self) -> None:
        means = np.array(self.means, dtype=float)
        covs = np.array(self.covs, dtype=float)
        probs = np.array(self.probs, dtype=float)
        count = probs.shape[0] if probs.ndim == 1 else -1
        if means.shape != (count, STATE_DIM) or covs.shape != (count, STATE_DIM, STATE_DIM):
            raise ValueError(f"şekil uyuşmuyor: {means.shape}, {covs.shape}, {probs.shape}")
        if not (np.all(probs >= 0.0) and abs(probs.sum() - 1.0) < _PROBABILITY_TOLERANCE):
            raise ValueError(f"model olasılıkları >= 0 olmalı ve toplamı 1 olmalı: {probs}")
        for array in (means, covs, probs):
            array.flags.writeable = False
        object.__setattr__(self, "means", means)
        object.__setattr__(self, "covs", covs)
        object.__setattr__(self, "probs", probs)


def transition_matrix(count: int, dt: float, dwell_time_s: float) -> Array:
    """dt sonra modeller arası geçiş olasılıkları (satır i -> sütun j).

    Sürekli zamanlı simetrik Markov zinciri: hedef bir modelde ortalama `dwell_time_s` kalır ve
    ayrılınca diğer modellere eşit olasılıkla geçer. Kapalı biçim:
        P(dt) = J/m + (I - J/m) · exp(-κ dt),   κ = m / ((m-1) · dwell_time_s)
    (J tümü bir matris). dt = 0 için birim matris, dt → ∞ için düzgün dağılım olur.
    """
    if count == 1:
        return np.ones((1, 1))
    decay = math.exp(-count / ((count - 1) * dwell_time_s) * dt)
    uniform: Array = np.full((count, count), 1.0 / count)
    matrix: Array = uniform + (np.eye(count) - uniform) * decay
    return matrix


def predict(
    bank: ModelBank, models: Sequence[MotionModel], dt: float, dwell_time_s: float
) -> ModelBank:
    """Karıştırma + model başına öngörü. Dönen bankanın olasılıkları öngörülen olasılıklardır."""
    pi = transition_matrix(len(models), dt, dwell_time_s)
    predicted_probs = pi.T @ bank.probs
    safe = np.where(predicted_probs > 0.0, predicted_probs, 1.0)
    weights = pi * bank.probs[:, None] / safe[None, :]  # weights[i, j]: j modelinde i'den gelen pay

    mixed_means = weights.T @ bank.means
    spread = bank.means[:, None, :] - mixed_means[None, :, :]
    mixed_covs = np.einsum("ij,ikl->jkl", weights, bank.covs)
    mixed_covs += np.einsum("ij,ijk,ijl->jkl", weights, spread, spread)
    return _advance(ModelBank(mixed_means, mixed_covs, predicted_probs), models, dt)


def propagate(bank: ModelBank, models: Sequence[MotionModel], dt: float) -> ModelBank:
    """Her modeli karıştırmadan, olasılıkları değiştirmeden dt ileri taşır (kestirim sorgusu)."""
    return _advance(bank, models, dt)


def _advance(bank: ModelBank, models: Sequence[MotionModel], dt: float) -> ModelBank:
    """Her modelin durumunu kendi F ve Q'suyla dt ileri taşır: x' = F x, P' = F P Fᵀ + Q."""
    f = np.stack([model.transition(dt) for model in models])
    q = np.stack([model.process_noise(dt) for model in models])
    means = np.einsum("mij,mj->mi", f, bank.means)
    covs = f @ bank.covs @ f.transpose(0, 2, 1) + q
    return ModelBank(means, covs, bank.probs)


def collapse(bank: ModelBank) -> tuple[Array, Array]:
    """Modelleri olasılıkla birleştirir: (ortalama, kovaryans). Toplam varyans yasasına uyar."""
    mean = bank.probs @ bank.means
    offsets = bank.means - mean
    cov = np.einsum("j,jkl->kl", bank.probs, bank.covs)
    cov += np.einsum("j,jk,jl->kl", bank.probs, offsets, offsets)
    return mean, cov


def correct(
    bank: ModelBank,
    z: Array,
    h: Array,
    r: Array,
    *,
    min_probability: float = MIN_MODEL_PROBABILITY,
) -> ModelBank:
    """Ölçümle her modeli günceller (Joseph formu) ve model olasılıklarını yeniler.

    Model j'nin olabilirliği N(z; H x_j, S_j), S_j = H P_j Hᵀ + R. Yeni olasılık, öngörülen
    olasılıkla olabilirliğin çarpımıdır; log uzayında softmax ile hesaplanır (taşma olmasın).
    """
    innovation = z - bank.means @ h.T  # (m, 3)
    hp = h @ bank.covs  # (m, 3, 6)
    s = hp @ h.T + r  # (m, 3, 3): H P Hᵀ + R
    gain = np.linalg.solve(s, hp).transpose(0, 2, 1)  # (m, 6, 3): K = P Hᵀ S⁻¹ (S simetrik)
    means = bank.means + np.einsum("mij,mj->mi", gain, innovation)
    i_kh = np.eye(STATE_DIM) - gain @ h
    covs = i_kh @ bank.covs @ i_kh.transpose(0, 2, 1) + gain @ r @ gain.transpose(0, 2, 1)
    covs = (covs + covs.transpose(0, 2, 1)) / 2.0

    mahalanobis = np.einsum(
        "mi,mi->m", innovation, np.linalg.solve(s, innovation[..., None])[..., 0]
    )
    log_likelihood = -0.5 * (mahalanobis + np.linalg.slogdet(2.0 * math.pi * s)[1])
    with np.errstate(divide="ignore"):
        log_posterior = np.log(bank.probs) + log_likelihood
    weights = np.exp(log_posterior - log_posterior.max())
    probs = np.maximum(weights / weights.sum(), min_probability)
    return ModelBank(means, covs, probs / probs.sum())
