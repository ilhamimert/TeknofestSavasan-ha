import numpy as np

from common.config import Config
from yki import integration, overlay
from yki import main as module_main


def test_main_runs_without_window():
    assert module_main.main(["--frames", "3", "--no-window"]) == 0


def test_run_draws_requested_number_of_frames():
    assert module_main.run(Config(), max_frames=5, show=False) == 5


def test_fake_tracks_are_valid_and_move():
    first = integration.get_tracks(0.0)
    later = integration.get_tracks(1.0)
    assert len(first) == 2
    assert first[0].bbox != later[0].bbox


def test_draw_tracks_changes_copy_not_original():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    drawn = overlay.draw_tracks(frame, integration.get_tracks(0.0))
    assert frame.sum() == 0
    assert drawn.sum() > 0


def test_pipeline_stubs_handle_empty_input():
    assert integration.get_target_state([]) is None
    assert integration.get_guidance_command(None) is None
