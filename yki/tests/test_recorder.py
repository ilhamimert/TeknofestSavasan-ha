import subprocess
from datetime import date
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import pytest

from yki.recorder import VideoRecorder, video_filename

WIDTH, HEIGHT = 640, 480


def _frame(value: int = 128) -> np.ndarray:
    return np.full((HEIGHT, WIDTH, 3), value, dtype=np.uint8)


def test_video_filename_is_ascii_and_matches_format():
    name = video_filename(2, "Anadolu İHA Takımı!", date(2026, 7, 14))
    assert name == "2_Anadolu_IHA_Takimi_14_07_2026.mp4"
    assert name.isascii()


def test_video_filename_falls_back_when_team_name_has_no_ascii():
    assert video_filename(1, "İ!", date(2026, 1, 2)) == "1_I_02_01_2026.mp4"
    assert video_filename(1, "---", date(2026, 1, 2)) == "1_Takim_02_01_2026.mp4"


def test_output_is_h264_and_readable_by_opencv(tmp_path: Path):
    path = tmp_path / "out.mp4"
    with VideoRecorder(path, 25.0, (WIDTH, HEIGHT)) as recorder:
        for _ in range(10):
            recorder.write(_frame())

    info = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert "Video: h264" in info.stderr
    capture = cv2.VideoCapture(str(path))
    ok, frame = capture.read()
    capture.release()
    assert ok
    assert frame.shape == (HEIGHT, WIDTH, 3)


def test_rejects_odd_size_and_bad_fps(tmp_path: Path):
    with pytest.raises(ValueError, match="çift"):
        VideoRecorder(tmp_path / "a.mp4", 25.0, (641, 480))
    with pytest.raises(ValueError, match="fps"):
        VideoRecorder(tmp_path / "b.mp4", 0.0, (WIDTH, HEIGHT))


def test_rejects_wrong_frame_shape_and_dtype(tmp_path: Path):
    with VideoRecorder(tmp_path / "c.mp4", 25.0, (WIDTH, HEIGHT)) as recorder:
        with pytest.raises(ValueError, match="uint8"):
            recorder.write(np.zeros((10, 10, 3), dtype=np.uint8))
        with pytest.raises(ValueError, match="uint8"):
            recorder.write(np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32))


def test_write_after_close_raises_and_close_is_idempotent(tmp_path: Path):
    recorder = VideoRecorder(tmp_path / "d.mp4", 25.0, (WIDTH, HEIGHT))
    recorder.write(_frame())
    recorder.close()
    recorder.close()
    with pytest.raises(RuntimeError, match="kapatıldı"):
        recorder.write(_frame())
