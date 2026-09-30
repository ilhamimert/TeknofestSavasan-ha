import numpy as np
import pytest

from yolo_data.augment_ops import (
    add_analog_noise,
    add_scanline_noise,
    add_signal_dropout,
    adjust_brightness_contrast,
    bleed_chroma,
    flip_horizontal,
    gaussian_blur,
    jitter_rows,
    motion_blur,
    recompress_jpeg,
    shrink_target,
)
from yolo_data.dataset import YoloBox
from yolo_data.frames import sharpness

H, W = 120, 200


def _gray(value: int = 128) -> np.ndarray:
    return np.full((H, W, 3), value, dtype=np.uint8)


def _textured(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 255, (H, W, 3), dtype=np.uint8)


def _white_rectangle(x0: int, y0: int, x1: int, y1: int) -> tuple[np.ndarray, YoloBox]:
    image = np.zeros((H, W, 3), dtype=np.uint8)
    image[y0:y1, x0:x1] = 255
    box = YoloBox(0, (x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H)
    return image, box


def _white_extent(image: np.ndarray) -> tuple[float, float, float, float]:
    """Beyaz bölgenin (x0, y0, x1, y1) piksel sınırları."""
    ys, xs = np.nonzero(image.max(axis=2) > 127)
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


# ---------------------------------------------------------------- kutulu işlemler


def test_flip_mirrors_the_image_and_the_box():
    image, box = _white_rectangle(20, 30, 60, 70)
    flipped, boxes = flip_horizontal(image, [box])
    assert np.array_equal(flipped, image[:, ::-1])
    assert boxes[0].cx == pytest.approx(1.0 - box.cx)
    assert (boxes[0].cy, boxes[0].width, boxes[0].height) == (box.cy, box.width, box.height)
    again, back = flip_horizontal(flipped, boxes)
    assert np.array_equal(again, image)
    assert back[0].cx == pytest.approx(box.cx)


def test_flip_does_not_modify_its_input():
    image, box = _white_rectangle(20, 30, 60, 70)
    before = image.copy()
    flip_horizontal(image, [box])
    assert np.array_equal(image, before)


@pytest.mark.parametrize(
    ("scale", "fx", "fy"), [(0.5, 0.2, 0.7), (0.3, 0.9, 0.1), (0.8, 0.5, 0.5), (1.0, 0.0, 1.0)]
)
def test_shrink_target_moves_the_box_with_its_content(scale, fx, fy):
    image, box = _white_rectangle(60, 30, 140, 90)
    result, boxes = shrink_target(image, [box], scale, fx, fy)
    assert result.shape == image.shape
    x0, y0, x1, y1 = _white_extent(result)
    new = boxes[0]
    expected = (
        (new.cx - new.width / 2) * W,
        (new.cy - new.height / 2) * H,
        (new.cx + new.width / 2) * W,
        (new.cy + new.height / 2) * H,
    )
    assert (x0, y0, x1, y1) == pytest.approx(expected, abs=1.5)
    assert new.width == pytest.approx(box.width * scale, rel=0.04)
    assert new.height == pytest.approx(box.height * scale, rel=0.04)


def test_shrink_target_leaves_no_copy_behind():
    image, box = _white_rectangle(60, 30, 140, 90)
    result, boxes = shrink_target(image, [box], 0.5, 0.05, 0.95)  # uzak bir köşeye
    new = boxes[0]
    expected_area = new.width * W * new.height * H
    assert int((result.max(axis=2) > 127).sum()) == pytest.approx(expected_area, rel=0.08)
    assert result[30:90, 60:140].max() <= 20  # eski yerde silik iz bile yok


def test_shrink_target_keeps_a_textured_background_outside_the_edited_regions_intact():
    rng = np.random.default_rng(0)
    image = rng.integers(40, 70, (H, W, 3), dtype=np.uint8)
    image[40:80, 90:130] = 255
    box = YoloBox(0, 110 / W, 60 / H, 40 / W, 40 / H)
    result, _ = shrink_target(image, [box], 0.5, 0.1, 0.1)  # sol üst köşeye
    untouched = np.ones((H, W), dtype=bool)
    untouched[20:100, 70:150] = False  # eski hedef ve bağlamı
    untouched[0:50, 0:70] = False  # yeni konum çevresi
    assert np.array_equal(result[untouched], image[untouched])


def test_shrink_target_needs_exactly_one_box_and_otherwise_changes_nothing():
    image, box = _white_rectangle(60, 30, 140, 90)
    for boxes in ([], [box, box]):
        result, out_boxes = shrink_target(image, boxes, 0.5, 0.5, 0.5)
        assert np.array_equal(result, image)
        assert out_boxes == boxes


def test_shrink_target_handles_a_target_at_the_image_border():
    image, box = _white_rectangle(150, 40, W, 80)  # sağ kenara dayalı
    result, boxes = shrink_target(image, [box], 0.5, 0.3, 0.3)
    assert result[40:80, 150:].max() <= 20  # eski yerde iz yok
    assert boxes[0].cx - boxes[0].width / 2 >= 0.0
    assert boxes[0].cx + boxes[0].width / 2 <= 1.0


@pytest.mark.parametrize("scale", [0.0, -0.1, 1.5])
def test_shrink_target_rejects_invalid_scales(scale):
    image, box = _white_rectangle(10, 10, 20, 20)
    with pytest.raises(ValueError, match="ölçek"):
        shrink_target(image, [box], scale, 0.5, 0.5)


# ---------------------------------------------------------------- fotometrik işlemler


def test_brightness_and_contrast_apply_the_affine_map_with_saturation():
    out = adjust_brightness_contrast(_gray(100), alpha=1.5, beta=10)
    assert int(out[0, 0, 0]) == 160
    assert int(adjust_brightness_contrast(_gray(200), 2.0, 50)[0, 0, 0]) == 255
    assert int(adjust_brightness_contrast(_gray(50), 1.0, -100)[0, 0, 0]) == 0


def test_analog_noise_has_the_requested_strength_and_keeps_dtype_and_range():
    rng = np.random.default_rng(0)
    base = _gray(128)
    noisy = add_analog_noise(base, sigma=10.0, rng=rng)
    assert noisy.dtype == np.uint8
    assert noisy.shape == base.shape
    difference = noisy.astype(float) - 128.0
    assert difference.mean() == pytest.approx(0.0, abs=0.5)
    # parlaklık gürültüsü σ, renk gürültüsü σ/3 -> kanal başına beklenen std ≈ σ·sqrt(1 + 1/9)
    assert difference.std() == pytest.approx(10.0 * np.sqrt(1 + 1 / 9), rel=0.05)


def test_analog_noise_is_reproducible_for_a_seed():
    a = add_analog_noise(_gray(), 8.0, np.random.default_rng(3))
    b = add_analog_noise(_gray(), 8.0, np.random.default_rng(3))
    assert np.array_equal(a, b)


def test_blur_lowers_sharpness_and_motion_blur_smears_along_one_direction():
    image = _textured()
    assert sharpness(gaussian_blur(image, 2.0)) < 0.2 * sharpness(image)
    smeared = motion_blur(image, length=15, angle_deg=0.0)
    horizontal_change = np.abs(np.diff(smeared.astype(float), axis=1)).mean()
    vertical_change = np.abs(np.diff(smeared.astype(float), axis=0)).mean()
    assert horizontal_change < 0.5 * vertical_change  # yatay bulanıklık: yatay farklar sönümlenir


def test_scanline_noise_adds_one_constant_offset_per_row():
    rng = np.random.default_rng(1)
    out = add_scanline_noise(_gray(128), strength=10.0, rng=rng)
    offsets = out.astype(int) - 128
    assert np.all(offsets == offsets[:, :1, :])  # satır içinde sabit
    assert np.all(offsets == offsets[:, :, :1])  # kanallar arasında sabit
    assert offsets[:, 0, 0].std() > 3.0  # satırlar arasında değişiyor


def test_row_jitter_shifts_rows_sideways_without_changing_their_content():
    image = np.zeros((H, W, 3), dtype=np.uint8)
    image[:, 100] = 255  # dikey çizgi
    out = jitter_rows(image, max_shift_px=4, rng=np.random.default_rng(2))
    columns = out.max(axis=2).argmax(axis=1)
    assert columns.min() < 100 < columns.max() or columns.std() > 0
    assert np.abs(columns - 100).max() <= 12  # kayma sınırlı (yumuşatılmış, ~max_shift civarı)
    assert np.all(out.max(axis=2).sum(axis=1) == 255)  # her satırda çizgi tek parça korunur


def test_chroma_bleed_smears_colour_but_keeps_brightness_detail():
    image = np.zeros((H, W, 3), dtype=np.uint8)
    image[:, : W // 2] = (0, 0, 255)  # sol yarı saf kırmızı (BGR)
    out = bleed_chroma(image, sigma_px=6.0)
    y_in = np.array(image[..., 0] * 0.114 + image[..., 1] * 0.587 + image[..., 2] * 0.299)
    y_out = np.array(out[..., 0] * 0.114 + out[..., 1] * 0.587 + out[..., 2] * 0.299)
    assert np.abs(y_in - y_out)[:, 10 : W - 10].mean() < 6.0  # parlaklık büyük ölçüde korunur
    assert not np.array_equal(out, image)  # renk sınırı yayıldı


def test_signal_dropout_replaces_a_limited_number_of_rows():
    image = _gray(100)
    out = add_signal_dropout(image, bands=2, band_height_px=5, rng=np.random.default_rng(4))
    changed_rows = np.any(out != image, axis=(1, 2)).sum()
    assert 1 <= changed_rows <= 2 * 5


def test_jpeg_recompression_changes_pixels_but_not_shape():
    image = _textured()
    out = recompress_jpeg(image, quality=30)
    assert out.shape == image.shape
    assert out.dtype == np.uint8
    assert not np.array_equal(out, image)


@pytest.mark.parametrize("quality", [0, 101])
def test_jpeg_recompression_rejects_invalid_quality(quality):
    with pytest.raises(ValueError, match="kalite"):
        recompress_jpeg(_gray(), quality)
