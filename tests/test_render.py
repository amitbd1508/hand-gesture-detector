"""Smoke tests for the OpenCV overlay renderer."""

from __future__ import annotations

import numpy as np
from helpers import make_hand

from hand_tracker.render import draw_help_overlay, render_frame, summary_line
from hand_tracker.tracker import HandTrackManager

WIDTH = 640
HEIGHT = 480


def _tracked_hand(now: float = 0.0):
    manager = HandTrackManager(smoothing_frames=1)
    return manager.update([make_hand("11111")], now, WIDTH, HEIGHT)


def test_render_frame_draws_overlay() -> None:
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    original = frame.copy()
    tracked = _tracked_hand()

    result = render_frame(
        frame,
        tracked,
        fps=30.0,
        now=0.0,
        show_landmarks=True,
        show_trails=True,
        mirrored=True,
    )

    assert result.shape == (HEIGHT, WIDTH, 3)
    assert not np.array_equal(original, result)
    assert int(result.sum()) > 0


def test_render_with_no_hands() -> None:
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

    result = render_frame(frame, [], fps=0.0, now=0.0)

    assert result.shape == (HEIGHT, WIDTH, 3)
    assert int(result.sum()) > 0


def test_help_overlay_and_summary() -> None:
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    draw_help_overlay(frame)
    assert int(frame.sum()) > 0

    tracked = _tracked_hand()
    line = summary_line(tracked, 0.0)
    assert "#1" in line
    assert "Open Palm" in line
    assert "5f" in line
