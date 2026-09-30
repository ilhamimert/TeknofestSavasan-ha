from pathlib import Path

import cv2
import numpy as np
import pytest

from yki.recorder import VideoRecorder
from yolo_data.frames import extract_frames, sharpness, slugify
from yolo_data.images import read_image

WIDTH, HEIGHT, FPS = 320, 240, 25.0


def _noise_frame(seed: int) -> np.ndarray:
    """Keskin, her tohumda farklı bir kare."""
    return np.random.default_rng(seed).integers(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)


def _blurry(frame: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(frame, (0, 0), 25)


def _video(path: Path, frames: list[np.ndarray]) -> Path:
    with VideoRecorder(path, FPS, (WIDTH, HEIGHT)) as recorder:
        for frame in frames:
            recorder.write(frame)
    return path


def _names(report) -> list[str]:
    return [p.name for p in report.saved]


def test_extracts_every_nth_frame_with_zero_padded_index_names(tmp_path: Path):
    video = _video(tmp_path / "klip.mp4", [_noise_frame(i) for i in range(100)])
    report = extract_frames(video, tmp_path / "out", every_n=10, min_sharpness=0, min_difference=0)
    assert report.frames_read == 100
    assert _names(report) == [f"klip_{i:06d}.jpg" for i in range(0, 100, 10)]
    assert all(p.is_file() for p in report.saved)


def test_blurry_frames_are_skipped_and_counted(tmp_path: Path):
    frames = [_blurry(_noise_frame(i)) if 10 <= i < 20 else _noise_frame(i) for i in range(30)]
    video = _video(tmp_path / "klip.mp4", frames)
    report = extract_frames(video, tmp_path / "out", every_n=5, min_sharpness=50, min_difference=0)
    assert report.skipped_blurry == 2  # 10. ve 15. kareler
    assert _names(report) == [f"klip_{i:06d}.jpg" for i in (0, 5, 20, 25)]


def test_static_repeats_are_skipped_but_changing_scenes_are_kept(tmp_path: Path):
    still = _noise_frame(999)
    frames = (
        [_noise_frame(i) for i in range(10)]
        + [still] * 30
        + [_noise_frame(100 + i) for i in range(10)]
    )
    video = _video(tmp_path / "klip.mp4", frames)
    report = extract_frames(video, tmp_path / "out", every_n=5, min_sharpness=0, min_difference=3.0)
    # 10. kare sahnenin ilk hali (kaydedilir); 15-35 aynı görüntü (5 adet atlanır)
    assert report.skipped_static == 5
    assert _names(report) == [f"klip_{i:06d}.jpg" for i in (0, 5, 10, 40, 45)]


def test_prefix_defaults_to_an_ascii_version_of_the_video_name(tmp_path: Path):
    video = _video(tmp_path / "Talon Uçuşu İlk (1).mp4", [_noise_frame(i) for i in range(10)])
    default = extract_frames(video, tmp_path / "a", every_n=5, min_sharpness=0, min_difference=0)
    custom = extract_frames(
        video, tmp_path / "b", every_n=5, prefix="kamera2", min_sharpness=0, min_difference=0
    )
    assert _names(default)[0] == "Talon_Ucusu_Ilk_1_000000.jpg"
    assert _names(custom)[0] == "kamera2_000000.jpg"


def test_max_frames_limits_the_output(tmp_path: Path):
    video = _video(tmp_path / "klip.mp4", [_noise_frame(i) for i in range(60)])
    report = extract_frames(
        video, tmp_path / "out", every_n=5, max_frames=3, min_sharpness=0, min_difference=0
    )
    assert len(report.saved) == 3


def test_saved_images_have_the_video_resolution(tmp_path: Path):
    video = _video(tmp_path / "klip.mp4", [_noise_frame(i) for i in range(10)])
    report = extract_frames(video, tmp_path / "out", every_n=5, min_sharpness=0, min_difference=0)
    image = read_image(report.saved[0])
    assert image is not None
    assert image.shape == (HEIGHT, WIDTH, 3)


def test_missing_and_unreadable_videos_raise_clear_errors(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        extract_frames(tmp_path / "yok.mp4", tmp_path / "out")
    broken = tmp_path / "bozuk.mp4"
    broken.write_bytes(b"video degil")
    with pytest.raises(RuntimeError, match="açılamadı"):
        extract_frames(broken, tmp_path / "out")


@pytest.mark.parametrize("kwargs", [{"every_n": 0}, {"jpeg_quality": 0}, {"max_frames": 0}])
def test_invalid_parameters_are_rejected(tmp_path: Path, kwargs):
    video = _video(tmp_path / "klip.mp4", [_noise_frame(i) for i in range(5)])
    with pytest.raises(ValueError):
        extract_frames(video, tmp_path / "out", **kwargs)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Talon EPO — İlk Uçuş (1)", "Talon_EPO_Ilk_Ucus_1"),
        ("çğıöşü ÇĞİÖŞÜ", "cgiosu_CGIOSU"),
        ("a__b--c", "a_b_c"),
        ("!!!", "video"),
        ("", "video"),
    ],
)
def test_slugify_makes_safe_ascii_names(name, expected):
    assert slugify(name) == expected


def test_sharpness_ranks_a_blurred_frame_below_the_original():
    sharp = _noise_frame(1)
    assert sharpness(_blurry(sharp)) < 0.01 * sharpness(sharp)
