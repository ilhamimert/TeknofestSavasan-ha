import warnings
from datetime import date

import numpy as np

from common.config import Config
from yki import integration, overlay, recorder
from yki import main as module_main

SHAPE = (480, 640)


def test_main_runs_without_window():
    assert module_main.main(["--frames", "3", "--no-window"]) == 0


def test_run_draws_requested_number_of_frames():
    assert module_main.run(Config(), max_frames=5, show=False) == 5


def test_fake_tracks_are_valid_and_move():
    first = integration.get_tracks(0.0, SHAPE)
    later = integration.get_tracks(1.0, SHAPE)
    assert len(first) == 2
    assert first[0].bbox != later[0].bbox


def test_draw_tracks_changes_copy_not_original():
    frame = np.zeros((*SHAPE, 3), dtype=np.uint8)
    drawn = overlay.draw_tracks(frame, integration.get_tracks(0.0, SHAPE))
    assert frame.sum() == 0
    assert drawn.sum() > 0


def test_lock_rect_is_pure_red_and_absent_when_not_locked():
    cfg = Config().lock
    frame = np.zeros((*SHAPE, 3), dtype=np.uint8)
    tracks = integration.get_tracks(0.0, SHAPE)
    locked = overlay.draw_lock_rect(frame, integration.get_lock_status(tracks, 0.0), cfg)
    assert (locked[..., 2] == 255).any()  # BGR'de kırmızı kanal
    assert not locked[..., :2].any()  # mavi ve yeşil kanal boş, sadece #FF0000
    free = overlay.draw_lock_rect(frame, integration.get_lock_status([], 0.0), cfg)
    assert free.sum() == 0


def test_server_clock_draws_on_top_right():
    frame = np.zeros((*SHAPE, 3), dtype=np.uint8)
    out = overlay.draw_server_clock(frame, 1_700_000_000_123)
    assert out[:40, SHAPE[1] // 2 :].any()
    assert not out[40:].any()


def test_pipeline_stubs_handle_empty_input():
    assert integration.get_target_state([], SHAPE) is None
    assert integration.get_guidance_command(None, 0.0) is None


def test_video_filename_is_ascii_and_matches_format():
    name = recorder.video_filename(2, "Anadolu İHA Takımı!", date(2026, 7, 14))
    assert name == "2_Anadolu_IHA_Takimi_14_07_2026.mp4"
    assert name.isascii()


def test_recorder_writes_a_file(tmp_path):
    path = tmp_path / "out.mp4"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rec = recorder.VideoRecorder(path, 25.0, (SHAPE[1], SHAPE[0]))
    for _ in range(3):
        rec.write(np.zeros((*SHAPE, 3), dtype=np.uint8))
    rec.close()
    assert path.stat().st_size > 0


def test_recorder_output_is_h264_and_readable_by_opencv(tmp_path):
    import subprocess

    import cv2
    import imageio_ffmpeg

    path = tmp_path / "out.mp4"
    rec = recorder.VideoRecorder(path, 25.0, (SHAPE[1], SHAPE[0]))
    for _ in range(10):
        rec.write(np.full((*SHAPE, 3), 128, dtype=np.uint8))
    rec.close()

    info = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(path)], capture_output=True, text=True)
    assert "Video: h264" in info.stderr
    capture = cv2.VideoCapture(str(path))
    ok, frame = capture.read()
    capture.release()
    assert ok and frame.shape == (*SHAPE, 3)


def test_recorder_rejects_odd_size_and_wrong_frame(tmp_path):
    import pytest

    with pytest.raises(ValueError):
        recorder.VideoRecorder(tmp_path / "a.mp4", 25.0, (641, 480))
    rec = recorder.VideoRecorder(tmp_path / "b.mp4", 25.0, (SHAPE[1], SHAPE[0]))
    try:
        with pytest.raises(ValueError):
            rec.write(np.zeros((10, 10, 3), dtype=np.uint8))
    finally:
        rec.close()
