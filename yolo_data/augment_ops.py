"""Görüntü augmentation işlemleri: saf fonksiyonlar (OpenCV + NumPy), girdiyi değiştirmez.

Analog FPV videosuna özgü bozulmalar (Ultralytics'in kendi augmentation'ında yoktur):
- `add_analog_noise`: kar (parlaklık gürültüsü) + hafif renk gürültüsü
- `add_scanline_noise`: satır başına sabit parlaklık kayması (yatay çizgiler)
- `jitter_rows`: senkron kararsızlığı, satırların yumuşak yanlamasına kayması
- `bleed_chroma`: renk sınırlarında yatay taşma (parlaklık detayı korunur)
- `add_signal_dropout`: kısa süreli sinyal kopması (gürültü bantları)
- `recompress_jpeg`, bulanıklıklar ve parlaklık/kontrast

Kutu dönüşümü yapan iki işlem var: `flip_horizontal` ve `shrink_target`. `shrink_target`, uzak
(küçük) hedefi taklit eder: hedefin bulunduğu yer silinip doldurulur, küçültülmüş hedef (bağlamıyla,
kenarları yumuşatılarak) karenin başka bir yerine yapıştırılır. Bütün sahneyi küçültmek yerine bunu
seçtik: küçültülmüş sahne "resim içinde resim" görünümü ve keskin bir dikdörtgen sınırı bırakır
(detektöre yapay ipucu); boşluğu yansıtmayla doldurmak hedefi çoğaltıp etiketsiz bırakır, kenar
kopyalamak ise kenardaki hedefi/bulutu şerit gibi uzatır. Üçü de denendi ve dışlandı.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from yolo_data.dataset import YoloBox

Image8 = NDArray[np.uint8]

CHROMA_NOISE_RATIO = 1.0 / 3.0  # renk gürültüsü, parlaklık gürültüsünün üçte biri
JITTER_SMOOTHING_ROWS = 5
JITTER_AMPLITUDE_COMPENSATION = 2.0  # hareketli ortalama genliği düşürür; bunu telafi eder
JITTER_LIMIT_FACTOR = 3.0
MAX_UINT8 = 255
SHRINK_CONTEXT = 0.25  # kırpmaya, hedef kutusunun her yönde bu oranı kadar bağlam eklenir
TARGET_MASK_MARGIN = 0.1  # eski hedef silinirken kutu her yönde %10 genişletilir
INPAINT_RADIUS_PX = 3
FEATHER_PX = 6  # yapıştırılan kırpmanın kenar yumuşatma genişliği


def _to_uint8(values: NDArray[np.floating[Any]]) -> Image8:
    clipped: Image8 = np.clip(np.rint(values), 0, MAX_UINT8).astype(np.uint8)
    return clipped


def flip_horizontal(image: Image8, boxes: list[YoloBox]) -> tuple[Image8, list[YoloBox]]:
    """Yatay çevirir; kutuların merkezi aynalanır."""
    flipped = np.ascontiguousarray(image[:, ::-1])
    return flipped, [dataclasses.replace(box, cx=1.0 - box.cx) for box in boxes]


def _box_pixels(box: YoloBox, width: int, height: int, margin: float) -> tuple[int, int, int, int]:
    """Kutunun `margin` kadar genişletilmiş piksel dikdörtgeni (x0, y0, x1, y1), kareye kırpılı."""
    half_w = box.width * width * (0.5 + margin)
    half_h = box.height * height * (0.5 + margin)
    return (
        max(0, math.floor(box.cx * width - half_w)),
        max(0, math.floor(box.cy * height - half_h)),
        min(width, math.ceil(box.cx * width + half_w)),
        min(height, math.ceil(box.cy * height + half_h)),
    )


def _feather_mask(height: int, width: int, feather: int) -> NDArray[np.float32]:
    """Kenarlarda 0'dan 1'e yükselen, ortası 1 olan (h, w, 1) karışım maskesi."""
    rows = np.arange(height)
    cols = np.arange(width)
    ramp_y = np.minimum(1.0, np.minimum(rows + 1, height - rows) / feather)
    ramp_x = np.minimum(1.0, np.minimum(cols + 1, width - cols) / feather)
    return (ramp_y[:, None] * ramp_x[None, :])[..., None].astype(np.float32)


def shrink_target(
    image: Image8, boxes: list[YoloBox], scale: float, x_fraction: float, y_fraction: float
) -> tuple[Image8, list[YoloBox]]:
    """Tek hedefi `scale` (0-1] oranında küçültüp karenin başka bir yerine yapıştırır.

    Eski hedef yeri silinip doldurulur (iz/kopya kalmaz), kare geri kalanı değişmez.
    x/y_fraction (0-1): yeni konumun, hedefin sığabildiği alan içindeki yeri (0 = sol/üst).
    Tam olarak bir kutu yoksa görüntü ve kutular olduğu gibi (kopya) döner.
    """
    if not 0.0 < scale <= 1.0:
        raise ValueError(f"ölçek (0, 1] aralığında olmalı, gelen: {scale}")
    if len(boxes) != 1:
        return image.copy(), list(boxes)
    box = boxes[0]
    height, width = image.shape[:2]
    x0, y0, x1, y1 = _box_pixels(box, width, height, SHRINK_CONTEXT)
    crop = image[y0:y1, x0:x1]

    mask = np.zeros((height, width), dtype=np.uint8)
    mx0, my0, mx1, my1 = _box_pixels(box, width, height, TARGET_MASK_MARGIN)
    mask[my0:my1, mx0:mx1] = MAX_UINT8
    canvas = cast("Image8", cv2.inpaint(image, mask, INPAINT_RADIUS_PX, cv2.INPAINT_TELEA))

    crop_h, crop_w = crop.shape[:2]
    new_w, new_h = max(2, round(crop_w * scale)), max(2, round(crop_h * scale))
    small = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
    new_x0 = round(float(np.clip(x_fraction, 0.0, 1.0)) * (width - new_w))
    new_y0 = round(float(np.clip(y_fraction, 0.0, 1.0)) * (height - new_h))
    alpha = _feather_mask(new_h, new_w, max(1, min(FEATHER_PX, new_w // 4, new_h // 4)))
    region = canvas[new_y0 : new_y0 + new_h, new_x0 : new_x0 + new_w].astype(np.float32)
    canvas[new_y0 : new_y0 + new_h, new_x0 : new_x0 + new_w] = _to_uint8(
        alpha * small.astype(np.float32) + (1.0 - alpha) * region
    )

    scale_x, scale_y = new_w / crop_w, new_h / crop_h
    moved = YoloBox(
        box.class_id,
        (new_x0 + (box.cx * width - x0) * scale_x) / width,
        (new_y0 + (box.cy * height - y0) * scale_y) / height,
        box.width * scale_x,
        box.height * scale_y,
    )
    return canvas, [moved]


def adjust_brightness_contrast(image: Image8, alpha: float, beta: float) -> Image8:
    """piksel' = alpha · piksel + beta (0-255'e doyurulur)."""
    return _to_uint8(image.astype(np.float32) * alpha + beta)


def gaussian_blur(image: Image8, sigma: float) -> Image8:
    """Gauss bulanıklığı (odak kaybı)."""
    return cast("Image8", cv2.GaussianBlur(image, (0, 0), sigmaX=sigma))


def motion_blur(image: Image8, length: int, angle_deg: float) -> Image8:
    """`length` pikseli bulaşık hareket bulanıklığı; 0° yatay."""
    kernel = np.zeros((length, length), dtype=np.float32)
    kernel[length // 2, :] = 1.0
    center = ((length - 1) / 2.0, (length - 1) / 2.0)
    rotation = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    rotated = cast("NDArray[np.float32]", cv2.warpAffine(kernel, rotation, (length, length)))
    rotated /= rotated.sum()
    return cast("Image8", cv2.filter2D(image, -1, rotated, borderType=cv2.BORDER_REPLICATE))


def add_analog_noise(image: Image8, sigma: float, rng: np.random.Generator) -> Image8:
    """Analog "kar": bütün kanallara ortak parlaklık gürültüsü (σ) + hafif renk gürültüsü (σ/3)."""
    luma = rng.normal(0.0, sigma, (*image.shape[:2], 1))
    chroma = rng.normal(0.0, sigma * CHROMA_NOISE_RATIO, image.shape)
    return _to_uint8(image.astype(np.float32) + luma + chroma)


def add_scanline_noise(image: Image8, strength: float, rng: np.random.Generator) -> Image8:
    """Her satıra tüm piksellerde aynı, satırdan satıra değişen parlaklık kayması ekler."""
    offsets = rng.normal(0.0, strength, (image.shape[0], 1, 1))
    return _to_uint8(image.astype(np.float32) + offsets)


def jitter_rows(image: Image8, max_shift_px: float, rng: np.random.Generator) -> Image8:
    """Satırları yumuşak rastgele miktarda yanlamasına kaydırır (senkron kararsızlığı)."""
    height, width = image.shape[:2]
    raw = rng.normal(0.0, max_shift_px * JITTER_AMPLITUDE_COMPENSATION, size=(height,))
    smooth = np.convolve(raw, np.ones(JITTER_SMOOTHING_ROWS) / JITTER_SMOOTHING_ROWS, mode="same")
    limit = JITTER_LIMIT_FACTOR * max_shift_px
    shifts = np.clip(np.rint(smooth), -limit, limit).astype(int)
    columns = np.clip(np.arange(width)[None, :] - shifts[:, None], 0, width - 1)
    return np.ascontiguousarray(image[np.arange(height)[:, None], columns])


def bleed_chroma(image: Image8, sigma_px: float) -> Image8:
    """Renk kanallarını yatay bulandırır (analog renk taşması); parlaklık (Y) değişmez."""
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    chroma = np.ascontiguousarray(ycrcb[..., 1:])
    ycrcb[..., 1:] = cv2.GaussianBlur(chroma, (0, 0), sigmaX=sigma_px, sigmaY=0.5)
    return cast("Image8", cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR))


def add_signal_dropout(
    image: Image8, bands: int, band_height_px: int, rng: np.random.Generator
) -> Image8:
    """`bands` adet kısa yatay bandı gürültüyle değiştirir (sinyal kopması)."""
    out = image.copy()
    height, width = image.shape[:2]
    for _ in range(bands):
        top = int(rng.integers(0, max(height - band_height_px, 1)))
        snow = rng.integers(0, MAX_UINT8 + 1, (band_height_px, width, 1), dtype=np.uint8)
        out[top : top + band_height_px] = snow
    return out


def recompress_jpeg(image: Image8, quality: int) -> Image8:
    """JPEG sıkıştırma artefaktı ekler (kalite 1-100)."""
    if not 1 <= quality <= 100:
        raise ValueError(f"JPEG kalitesi 1-100 olmalı, gelen: {quality}")
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise OSError("JPEG kodlanamadı")
    return cast("Image8", cv2.imdecode(encoded, cv2.IMREAD_COLOR))
