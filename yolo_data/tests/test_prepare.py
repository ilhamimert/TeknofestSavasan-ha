from pathlib import Path

import numpy as np
import yaml

from yki.recorder import VideoRecorder
from yolo_data.images import write_image
from yolo_data.prepare import main


def _video(path: Path, count: int = 60) -> Path:
    rng = np.random.default_rng(0)
    with VideoRecorder(path, 25.0, (160, 120)) as recorder:
        for _ in range(count):
            recorder.write(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8))
    return path


def _dataset(folder: Path, images: int = 20, bad: bool = False) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(images):
        write_image(
            folder / f"klip{i // 5}_{(i % 5) * 30:06d}.jpg", np.zeros((48, 64, 3), np.uint8)
        )
        line = "0 2 0.5 0.2 0.2" if bad and i == 0 else "0 0.5 0.5 0.2 0.1"
        (folder / f"klip{i // 5}_{(i % 5) * 30:06d}.txt").write_text(line + "\n", encoding="utf-8")
    return folder


def test_extract_writes_frames_and_prints_a_summary(tmp_path: Path, capsys):
    video = _video(tmp_path / "Ilk Ucus.mp4")
    out = tmp_path / "çıktı"
    code = main(
        [
            "extract",
            str(video),
            "--out",
            str(out),
            "--every",
            "10",
            "--min-sharpness",
            "0",
            "--min-difference",
            "0",
        ]
    )
    text = capsys.readouterr().out
    assert code == 0
    assert sorted(p.name for p in out.glob("*.jpg")) == [
        f"Ilk_Ucus_{i:06d}.jpg" for i in range(0, 60, 10)
    ]
    assert "6 kare" in text


def test_extract_accepts_several_videos(tmp_path: Path):
    a, b = _video(tmp_path / "a.mp4", 20), _video(tmp_path / "b.mp4", 20)
    out = tmp_path / "out"
    assert (
        main(
            [
                "extract",
                str(a),
                str(b),
                "--out",
                str(out),
                "--every",
                "10",
                "--min-sharpness",
                "0",
                "--min-difference",
                "0",
            ]
        )
        == 0
    )
    assert {p.name.split("_")[0] for p in out.glob("*.jpg")} == {"a", "b"}


def test_extract_reports_a_missing_video_as_an_error_exit(tmp_path: Path, capsys):
    assert main(["extract", str(tmp_path / "yok.mp4"), "--out", str(tmp_path / "o")]) == 1
    assert "hata" in capsys.readouterr().err


def test_check_passes_a_clean_dataset(tmp_path: Path, capsys):
    folder = _dataset(tmp_path / "raw")
    assert main(["check", "--images", str(folder)]) == 0
    text = capsys.readouterr().out
    assert "görüntü: 20" in text
    assert "talon" in text
    assert "sorun yok" in text


def test_check_fails_and_lists_problems_for_a_bad_dataset(tmp_path: Path, capsys):
    folder = _dataset(tmp_path / "raw", bad=True)
    assert main(["check", "--images", str(folder)]) == 1
    text = capsys.readouterr().out
    assert "klip0_000000.txt:1" in text
    assert "sorun bulundu" in text


def test_check_uses_the_requested_class_names(tmp_path: Path, capsys):
    folder = _dataset(tmp_path / "raw")
    main(["check", "--images", str(folder), "--classes", "talon", "ucak"])
    assert "ucak" in capsys.readouterr().out


def test_split_creates_the_layout_and_data_yaml(tmp_path: Path, capsys):
    folder = _dataset(tmp_path / "raw", images=60)
    out = tmp_path / "dataset"
    assert main(["split", "--images", str(folder), "--out", str(out), "--seed", "4"]) == 0
    data = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
    assert data["names"] == {0: "talon"}
    assert data["train"] == "images/train"
    assert {p.name for p in (out / "images").iterdir()} == {"train", "val", "test"}
    assert "train" in capsys.readouterr().out


def test_split_without_test_share_omits_it_from_the_yaml(tmp_path: Path):
    folder = _dataset(tmp_path / "raw")
    out = tmp_path / "dataset"
    assert (
        main(["split", "--images", str(folder), "--out", str(out), "--ratios", "0.8", "0.2", "0"])
        == 0
    )
    assert "test" not in yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))


def test_split_refuses_to_overwrite_and_returns_an_error(tmp_path: Path, capsys):
    folder = _dataset(tmp_path / "raw")
    out = tmp_path / "dataset"
    assert main(["split", "--images", str(folder), "--out", str(out)]) == 0
    assert main(["split", "--images", str(folder), "--out", str(out)]) == 1
    assert "hata" in capsys.readouterr().err


def test_split_refuses_a_dataset_that_has_label_problems(tmp_path: Path, capsys):
    folder = _dataset(tmp_path / "raw", bad=True)
    assert main(["split", "--images", str(folder), "--out", str(tmp_path / "dataset")]) == 1
    assert "check" in capsys.readouterr().err


def test_split_of_a_tiny_dataset_leaves_test_empty_and_keeps_it_out_of_the_yaml(
    tmp_path: Path, capsys
):
    folder = _dataset(tmp_path / "raw", images=20)  # 4 grup: 3 bölmeyi dolduramaz
    out = tmp_path / "dataset"
    assert main(["split", "--images", str(folder), "--out", str(out)]) == 0
    assert "test" not in yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
    assert "uyarı: test bölmesi boş" in capsys.readouterr().out


def test_split_fails_when_validation_would_be_empty(tmp_path: Path, capsys):
    folder = _dataset(tmp_path / "raw", images=5)  # tek grup
    assert main(["split", "--images", str(folder), "--out", str(tmp_path / "dataset")]) == 1
    assert "val bölmesi boş" in capsys.readouterr().err
    assert not (tmp_path / "dataset").exists()  # yarım çıktı bırakılmaz


def test_split_flag_turns_unlabeled_images_into_negatives(tmp_path: Path, capsys):
    folder = _dataset(tmp_path / "raw", images=60)
    for i in range(3):
        write_image(folder / f"bulut{i}.jpg", np.zeros((48, 64, 3), np.uint8))
    out = tmp_path / "dataset"
    assert (
        main(["split", "--images", str(folder), "--out", str(out), "--unlabeled-as-negative"]) == 0
    )
    assert "negatif olarak eklendi: 3" in capsys.readouterr().out
