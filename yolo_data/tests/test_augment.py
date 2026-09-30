import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from yolo_data.augment import (
    AugmentConfig,
    augment_dataset,
    augment_sample,
    main,
    make_preview,
    remove_augmented,
)
from yolo_data.dataset import YoloBox, parse_label_file
from yolo_data.images import read_image, write_image

H, W = 96, 160
NO_OPS = AugmentConfig(
    flip_probability=0.0,
    shrink_probability=0.0,
    brightness_contrast_probability=0.0,
    blur_probability=0.0,
    motion_blur_probability=0.0,
    noise_probability=0.0,
    scanline_probability=0.0,
    jitter_probability=0.0,
    chroma_bleed_probability=0.0,
    dropout_probability=0.0,
    jpeg_probability=0.0,
)
GEOMETRY_ONLY = dataclasses.replace(NO_OPS, flip_probability=1.0, shrink_probability=1.0)


def _target_image() -> tuple[np.ndarray, list[YoloBox]]:
    image = np.zeros((H, W, 3), dtype=np.uint8)
    image[30:60, 50:110] = 255
    return image, [YoloBox(0, 80 / W, 45 / H, 60 / W, 30 / H)]


def _white_extent(image: np.ndarray) -> tuple[float, float, float, float]:
    ys, xs = np.nonzero(image.max(axis=2) > 127)
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


# ---------------------------------------------------------------- yapılandırma


@pytest.mark.parametrize(
    "kwargs",
    [
        {"flip_probability": 1.5},
        {"noise_probability": -0.1},
        {"noise_sigma": (20.0, 5.0)},  # alt sınır üst sınırdan büyük
        {"shrink_scale": (0.0, 0.9)},
        {"shrink_scale": (0.4, 1.2)},
        {"jpeg_quality": (0, 50)},
        {"jpeg_quality": (50, 101)},
        {"dropout_bands": (0, 2)},
    ],
)
def test_invalid_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        AugmentConfig(**kwargs)


# ---------------------------------------------------------------- tek örnek


def test_augment_sample_is_reproducible_and_does_not_touch_its_inputs():
    image, boxes = _target_image()
    before = image.copy()
    a = augment_sample(image, boxes, np.random.default_rng(7), AugmentConfig())
    b = augment_sample(image, boxes, np.random.default_rng(7), AugmentConfig())
    assert np.array_equal(image, before)
    assert np.array_equal(a.image, b.image)
    assert a.boxes == b.boxes
    assert a.applied == b.applied


def test_at_least_one_transform_is_always_applied():
    image, boxes = _target_image()
    result = augment_sample(image, boxes, np.random.default_rng(0), NO_OPS)
    assert result.applied
    assert not np.array_equal(result.image, image)


def test_geometry_only_boxes_follow_the_content_for_many_random_draws():
    image, boxes = _target_image()
    for seed in range(60):
        result = augment_sample(image, boxes, np.random.default_rng(seed), GEOMETRY_ONLY)
        x0, y0, x1, y1 = _white_extent(result.image)
        box = result.boxes[0]
        expected = (
            (box.cx - box.width / 2) * W,
            (box.cy - box.height / 2) * H,
            (box.cx + box.width / 2) * W,
            (box.cy + box.height / 2) * H,
        )
        assert (x0, y0, x1, y1) == pytest.approx(expected, abs=2.0), f"tohum {seed}"


def test_all_transforms_keep_shape_dtype_and_valid_boxes_for_many_random_draws():
    image, boxes = _target_image()
    probabilities: dict[str, Any] = {
        f.name: 1.0 for f in dataclasses.fields(NO_OPS) if f.name.endswith("_probability")
    }
    always = dataclasses.replace(NO_OPS, **probabilities)
    for seed in range(80):
        result = augment_sample(image, boxes, np.random.default_rng(seed), always)
        assert result.image.shape == image.shape
        assert result.image.dtype == np.uint8
        for box in result.boxes:
            assert 0.0 < box.width <= 1.0
            assert 0.0 < box.height <= 1.0
            left, right = box.cx - box.width / 2, box.cx + box.width / 2
            top, bottom = box.cy - box.height / 2, box.cy + box.height / 2
            assert left >= 0.0
            assert right <= 1.0 + 1e-9
            assert top >= 0.0
            assert bottom <= 1.0 + 1e-9


def test_images_without_boxes_are_augmented_too():
    image = np.zeros((H, W, 3), dtype=np.uint8)
    result = augment_sample(image, [], np.random.default_rng(1), AugmentConfig())
    assert result.boxes == ()
    assert result.applied


# ---------------------------------------------------------------- veri seti


def _make_split_dataset(root: Path, train: int = 6, val: int = 3, test: int = 2) -> Path:
    image, boxes = _target_image()
    for split, count in (("train", train), ("val", val), ("test", test)):
        for i in range(count):
            stem = f"{split}_klip{i}_{i * 30:06d}"
            write_image(root / "images" / split / f"{stem}.jpg", image)
            label = root / "labels" / split / f"{stem}.txt"
            label.parent.mkdir(parents=True, exist_ok=True)
            b = boxes[0]
            label.write_text(f"0 {b.cx} {b.cy} {b.width} {b.height}\n", encoding="utf-8")
    return root


def _files(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


def test_augment_dataset_fills_up_to_the_target_using_only_the_train_split(tmp_path: Path):
    root = _make_split_dataset(tmp_path / "ds")
    val_before, test_before = _files(root / "images" / "val"), _files(root / "images" / "test")
    report = augment_dataset(root, class_count=1, target_total=40, seed=0)
    assert report.original_train == 6
    assert report.generated == 29  # 40 - (6 + 3 + 2)
    assert report.dataset_total == 40
    assert len(list((root / "images" / "train").glob("*.jpg"))) == 6 + 29
    assert _files(root / "images" / "val") == val_before  # val/test dokunulmaz
    assert _files(root / "images" / "test") == test_before
    assert sum(count for _, count in report.transforms) >= report.generated


def test_augmented_files_have_valid_labels_and_follow_the_naming_scheme(tmp_path: Path):
    root = _make_split_dataset(tmp_path / "ds")
    augment_dataset(root, class_count=1, target_total=30, seed=1)
    generated = sorted((root / "images" / "train").glob("*_aug*.jpg"))
    assert generated
    for image_path in generated:
        label = root / "labels" / "train" / f"{image_path.stem}.txt"
        boxes, problems = parse_label_file(label, 1)
        assert problems == []
        assert len(boxes) == 1
        assert read_image(image_path) is not None
    assert any(p.stem.endswith("_aug01") for p in generated)
    assert any(p.stem.endswith("_aug02") for p in generated)  # kaynaklar birden çok kez kullanılır


def test_augment_dataset_is_deterministic_for_a_seed(tmp_path: Path):
    a = _make_split_dataset(tmp_path / "a")
    b = _make_split_dataset(tmp_path / "b")
    augment_dataset(a, 1, target_total=25, seed=3)
    augment_dataset(b, 1, target_total=25, seed=3)
    for name in _files(a / "images" / "train"):
        assert (a / "images" / "train" / name).read_bytes() == (
            b / "images" / "train" / name
        ).read_bytes()


def test_nothing_is_generated_when_the_dataset_is_already_large_enough(tmp_path: Path):
    root = _make_split_dataset(tmp_path / "ds")
    report = augment_dataset(root, 1, target_total=5)
    assert report.generated == 0
    assert not list((root / "images" / "train").glob("*_aug*"))


def test_second_run_is_refused_until_the_previous_augmentation_is_removed(tmp_path: Path):
    root = _make_split_dataset(tmp_path / "ds")
    augment_dataset(root, 1, target_total=30)
    with pytest.raises(FileExistsError, match="clean"):
        augment_dataset(root, 1, target_total=30)
    removed = remove_augmented(root)
    assert removed == 2 * 19  # 19 görüntü + 19 etiket
    assert augment_dataset(root, 1, target_total=30).generated == 19


def test_augmenting_refuses_corrupt_labels(tmp_path: Path):
    root = _make_split_dataset(tmp_path / "ds")
    first = next((root / "labels" / "train").glob("*.txt"))
    first.write_text("0 5 0.5 0.2 0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="etiket"):
        augment_dataset(root, 1, target_total=30)


def test_augment_dataset_needs_a_train_split(tmp_path: Path):
    with pytest.raises(ValueError, match="train"):
        augment_dataset(tmp_path, 1, target_total=10)


# ---------------------------------------------------------------- önizleme ve komut satırı


def test_preview_writes_a_contact_sheet_with_original_and_augmented_side_by_side(tmp_path: Path):
    root = _make_split_dataset(tmp_path / "ds")
    target = tmp_path / "onizleme" / "sheet.jpg"
    make_preview(root, target, count=3, seed=0)
    sheet = read_image(target)
    assert sheet is not None
    assert sheet.shape[1] >= 2 * 100  # yan yana iki sütun
    assert sheet.shape[0] >= 3 * 50  # üç satır


def test_cli_augments_previews_and_cleans(tmp_path: Path, capsys):
    root = _make_split_dataset(tmp_path / "ds")
    assert main(["--dataset", str(root), "--target", "30", "--seed", "2"]) == 0
    assert "19" in capsys.readouterr().out
    assert main(["--dataset", str(root), "--target", "30"]) == 1  # önceki üretim var
    assert "clean" in capsys.readouterr().err
    assert main(["--dataset", str(root), "--target", "30", "--clean"]) == 0
    preview = tmp_path / "p.jpg"
    assert main(["--dataset", str(root), "--preview", str(preview)]) == 0
    assert preview.is_file()
    assert main(["--dataset", str(tmp_path / "yok"), "--target", "10"]) == 1
