from pathlib import Path

import numpy as np
import pytest
import yaml

from yolo_data.dataset import (
    SMALL_BOX_WIDTH,
    group_of,
    parse_label_file,
    scan_dataset,
    split_dataset,
    write_data_yaml,
)
from yolo_data.images import write_image

CLASSES = ("talon",)


def _image(path: Path, width: int = 64, height: int = 48) -> Path:
    write_image(path, np.zeros((height, width, 3), dtype=np.uint8))
    return path


def _label(path: Path, *lines: str) -> Path:
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def _labeled(folder: Path, stem: str, *lines: str) -> None:
    _image(folder / f"{stem}.jpg")
    _label(folder / f"{stem}.txt", *(lines or ("0 0.5 0.5 0.2 0.1",)))


# ---------------------------------------------------------------- etiket ayrıştırma


def test_parse_reads_valid_boxes(tmp_path: Path):
    path = _label(tmp_path / "a.txt", "0 0.5 0.5 0.2 0.1", "", "0 0.25 0.75 0.1 0.1")
    boxes, problems = parse_label_file(path, class_count=1)
    assert problems == []
    assert [(b.class_id, b.cx, b.width) for b in boxes] == [(0, 0.5, 0.2), (0, 0.25, 0.1)]


@pytest.mark.parametrize(
    ("line", "fragment"),
    [
        ("0 0.5 0.5 0.2", "5 değer"),
        ("x 0.5 0.5 0.2 0.2", "sayı"),
        ("1 0.5 0.5 0.2 0.2", "sınıf"),
        ("0 1.5 0.5 0.2 0.2", "[0, 1]"),
        ("0 0.5 0.5 0 0.2", "pozitif"),
        ("0 0.95 0.5 0.3 0.2", "taşıyor"),
        ("0 nan 0.5 0.2 0.2", "sayı"),
    ],
)
def test_parse_reports_each_kind_of_problem_with_file_and_line(tmp_path: Path, line, fragment):
    path = _label(tmp_path / "kare_000001.txt", "0 0.5 0.5 0.2 0.2", line)
    boxes, problems = parse_label_file(path, class_count=1)
    assert len(boxes) == 1  # geçerli satır korunur
    assert len(problems) == 1
    assert "kare_000001.txt:2" in problems[0]
    assert fragment in problems[0]


def test_boxes_within_rounding_tolerance_of_the_border_are_accepted(tmp_path: Path):
    path = _label(tmp_path / "a.txt", "0 0.9 0.5 0.2000004 0.2")  # kenar 1.0000002
    assert parse_label_file(path, 1)[1] == []


# ---------------------------------------------------------------- tarama


def test_scan_counts_a_clean_dataset(tmp_path: Path):
    _labeled(tmp_path, "a", "0 0.5 0.5 0.2 0.1")
    _labeled(tmp_path, "b", "0 0.5 0.5 0.04 0.1", "0 0.2 0.2 0.3 0.3")
    _image(tmp_path / "c.jpg")
    _label(tmp_path / "c.txt")  # boş etiket = negatif örnek
    report = scan_dataset(tmp_path, CLASSES)
    assert (report.images, report.labeled, report.negatives) == (3, 3, 1)
    assert report.boxes == 3
    assert report.boxes_per_class == (3,)
    assert report.ok
    assert report.small_box_fraction == pytest.approx(1 / 3)  # 0.04 < SMALL_BOX_WIDTH
    assert report.width_percentiles[2] == pytest.approx(0.2)  # medyan
    assert SMALL_BOX_WIDTH == 0.05


def test_scan_separates_errors_from_warnings(tmp_path: Path):
    _labeled(tmp_path, "iyi")
    _image(tmp_path / "etiketsiz.jpg")  # uyarı: etiketi yok
    _labeled(tmp_path, "bozuk", "0 2 0.5 0.2 0.2")  # hata: geçersiz satır
    _label(tmp_path / "yetim.txt", "0 0.5 0.5 0.2 0.2")  # hata: görüntüsü yok
    report = scan_dataset(tmp_path, CLASSES)
    assert not report.ok
    assert report.missing_labels == 1
    assert report.orphan_labels == 1
    assert report.invalid_lines == 1
    assert any("yetim.txt" in p for p in report.problems)
    assert any("bozuk.txt:1" in p for p in report.problems)
    assert any("etiketsiz" in w or "etiketi yok" in w for w in report.warnings)


def test_scan_compares_labelimg_classes_file_with_the_expected_names(tmp_path: Path):
    _labeled(tmp_path, "a")
    (tmp_path / "classes.txt").write_text("talon\n", encoding="utf-8")
    assert scan_dataset(tmp_path, CLASSES).ok
    (tmp_path / "classes.txt").write_text("ucak\n", encoding="utf-8")
    report = scan_dataset(tmp_path, CLASSES)
    assert not report.ok
    assert any("classes.txt" in p for p in report.problems)


def test_scan_reads_labels_from_a_separate_directory(tmp_path: Path):
    images, labels = tmp_path / "images", tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    _image(images / "a.jpg")
    _label(labels / "a.txt", "0 0.5 0.5 0.2 0.2")
    assert scan_dataset(images, CLASSES, labels_dir=labels).labeled == 1


def test_scan_warns_about_mixed_image_sizes(tmp_path: Path):
    _image(tmp_path / "a.jpg", 64, 48)
    _label(tmp_path / "a.txt", "0 0.5 0.5 0.2 0.2")
    _image(tmp_path / "b.jpg", 32, 32)
    _label(tmp_path / "b.txt", "0 0.5 0.5 0.2 0.2")
    assert any("boyut" in w for w in scan_dataset(tmp_path, CLASSES).warnings)


def test_scan_of_an_empty_directory_reports_a_problem(tmp_path: Path):
    report = scan_dataset(tmp_path, CLASSES)
    assert report.images == 0
    assert not report.ok


# ---------------------------------------------------------------- gruplama ve bölme


@pytest.mark.parametrize(
    ("stem", "group"),
    [
        ("klip1_000120", "klip1"),
        ("Talon_Ucusu_Ilk_000030", "Talon_Ucusu_Ilk"),
        ("IMG_2034", "IMG_2034"),  # 6 haneli değil: tek başına
        ("foto_bulutlu", "foto_bulutlu"),
        ("a_000001_000002", "a_000001"),
    ],
)
def test_group_of_groups_only_extractor_style_names(stem, group):
    assert group_of(stem) == group


def _video_dataset(folder: Path, videos: int = 20, frames: int = 10, singles: int = 10) -> None:
    for v in range(videos):
        for f in range(frames):
            _labeled(folder, f"klip{v:02d}_{f * 30:06d}")
    for s in range(singles):
        _labeled(folder, f"foto{s:02d}")


def _stems(folder: Path) -> set[str]:
    return {p.stem for p in folder.glob("*.jpg")}


def test_split_keeps_every_video_in_a_single_split(tmp_path: Path):
    source, out = tmp_path / "raw", tmp_path / "ds"
    source.mkdir()
    _video_dataset(source)
    report = split_dataset(source, out, ratios=(0.7, 0.2, 0.1), seed=1)

    where: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        for stem in _stems(out / "images" / split):
            where.setdefault(group_of(stem), set()).add(split)
    assert all(len(splits) == 1 for splits in where.values())  # sızıntı yok
    assert report.total_images == 210
    assert sum(count for _, count, _ in report.splits) == 210


def test_split_ratios_are_close_to_the_request(tmp_path: Path):
    source, out = tmp_path / "raw", tmp_path / "ds"
    source.mkdir()
    _video_dataset(source)
    report = split_dataset(source, out, ratios=(0.7, 0.2, 0.1), seed=3)
    achieved = {name: count / report.total_images for name, count, _ in report.splits}
    assert achieved["train"] == pytest.approx(0.7, abs=0.06)
    assert achieved["val"] == pytest.approx(0.2, abs=0.06)
    assert achieved["test"] == pytest.approx(0.1, abs=0.06)


def test_split_copies_images_with_their_labels_in_yolo_layout(tmp_path: Path):
    source, out = tmp_path / "raw", tmp_path / "ds"
    source.mkdir()
    _video_dataset(source, videos=3, frames=4, singles=6)
    split_dataset(source, out, seed=0)
    for split in ("train", "val", "test"):
        images = _stems(out / "images" / split)
        labels = {p.stem for p in (out / "labels" / split).glob("*.txt")}
        assert images == labels


def test_split_is_deterministic_for_a_seed_and_differs_across_seeds(tmp_path: Path):
    source = tmp_path / "raw"
    source.mkdir()
    _video_dataset(source)
    a = split_dataset(source, tmp_path / "a", seed=5)
    b = split_dataset(source, tmp_path / "b", seed=5)
    c = split_dataset(source, tmp_path / "c", seed=6)
    assert _stems(tmp_path / "a" / "images" / "val") == _stems(tmp_path / "b" / "images" / "val")
    assert a.splits == b.splits
    assert _stems(tmp_path / "a" / "images" / "val") != _stems(tmp_path / "c" / "images" / "val")
    assert c.total_images == a.total_images


def test_split_excludes_unlabeled_images_and_reports_them(tmp_path: Path):
    source = tmp_path / "raw"
    source.mkdir()
    _video_dataset(source, videos=2, frames=5, singles=5)
    _image(source / "etiketsiz.jpg")
    report = split_dataset(source, tmp_path / "ds", seed=0)
    assert report.unlabeled_excluded == 1
    assert report.total_images == 15


def test_split_without_a_test_share_creates_no_test_folder(tmp_path: Path):
    source, out = tmp_path / "raw", tmp_path / "ds"
    source.mkdir()
    _video_dataset(source, videos=4, frames=5, singles=4)
    split_dataset(source, out, ratios=(0.8, 0.2, 0.0), seed=0)
    assert not (out / "images" / "test").exists()


@pytest.mark.parametrize(
    "ratios", [(0.5, 0.2, 0.1), (1.2, -0.1, -0.1), (0.0, 0.5, 0.5), (0.7, 0.3)]
)
def test_split_rejects_invalid_ratios(tmp_path: Path, ratios):
    source = tmp_path / "raw"
    source.mkdir()
    _labeled(source, "a")
    with pytest.raises(ValueError, match="oran"):
        split_dataset(source, tmp_path / "ds", ratios=ratios)


def test_split_refuses_to_mix_into_an_existing_output_and_needs_labeled_images(tmp_path: Path):
    source, out = tmp_path / "raw", tmp_path / "ds"
    source.mkdir()
    with pytest.raises(ValueError, match="etiketli"):
        split_dataset(source, out)
    _labeled(source, "a")
    split_dataset(source, out, ratios=(1.0, 0.0, 0.0))
    with pytest.raises(FileExistsError):
        split_dataset(source, out)


# ---------------------------------------------------------------- data.yaml


def test_data_yaml_uses_relative_paths_and_named_classes(tmp_path: Path):
    target = tmp_path / "data.yaml"
    write_data_yaml(target, ("talon",))
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert data == {
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 1,
        "names": {0: "talon"},
    }


def test_data_yaml_can_omit_the_test_split_and_lists_multiple_classes(tmp_path: Path):
    target = tmp_path / "data.yaml"
    write_data_yaml(target, ("talon", "ucak"), with_test=False)
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert "test" not in data
    assert data["nc"] == 2
    assert data["names"] == {0: "talon", 1: "ucak"}


def test_data_yaml_rejects_empty_class_list(tmp_path: Path):
    with pytest.raises(ValueError, match="sınıf"):
        write_data_yaml(tmp_path / "data.yaml", ())


def test_split_can_treat_unlabeled_images_as_negative_examples(tmp_path: Path):
    source, out = tmp_path / "raw", tmp_path / "ds"
    source.mkdir()
    _video_dataset(source, videos=3, frames=5, singles=5)
    for i in range(4):
        _image(source / f"bulut{i}.jpg")  # etiket dosyası yok: hedefsiz gökyüzü kareleri
    report = split_dataset(source, out, seed=0, unlabeled_as_negative=True)
    assert report.unlabeled_excluded == 0
    assert report.negatives_added == 4
    assert report.total_images == 24
    empty = [
        p for split in ("train", "val", "test") for p in (out / "labels" / split).glob("bulut*.txt")
    ]
    assert len(empty) == 4
    assert all(p.read_text(encoding="utf-8") == "" for p in empty)
    for split in ("train", "val", "test"):  # her görüntünün bir etiketi var
        assert _stems(out / "images" / split) == {
            p.stem for p in (out / "labels" / split).glob("*.txt")
        }


def test_unlabeled_images_are_excluded_by_default_so_forgotten_labels_do_not_become_negatives(
    tmp_path: Path,
):
    source = tmp_path / "raw"
    source.mkdir()
    _video_dataset(source, videos=3, frames=5, singles=5)
    _image(source / "unutulan.jpg")
    report = split_dataset(source, tmp_path / "ds", seed=0)
    assert (report.unlabeled_excluded, report.negatives_added) == (1, 0)
