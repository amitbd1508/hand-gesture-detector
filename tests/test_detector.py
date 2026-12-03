"""Tests for the MediaPipe detector wrapper.

These tests initialise the real model, so they are a little slower than the
pure-geometry tests.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hand_tracker.detector import DetectorConfig, HandDetector
from hand_tracker.gestures import analyze_hand

SAMPLE_IMAGE = Path(__file__).resolve().parent.parent / "assets" / "sample_hand.jpg"


def _blank_frame() -> np.ndarray:
    return np.zeros((480, 640, 3), dtype=np.uint8)


def test_blank_image_has_no_hands() -> None:
    with HandDetector(DetectorConfig(video_mode=False, num_hands=2)) as detector:
        assert detector.detect_image(_blank_frame()) == []


def test_video_mode_accepts_repeated_timestamps() -> None:
    with HandDetector(DetectorConfig(video_mode=True, num_hands=1)) as detector:
        frame = _blank_frame()
        assert detector.detect_video(frame, 0) == []
        assert detector.detect_video(frame, 0) == []
        assert detector.detect_video(frame, 500) == []


def test_rejects_bad_frame_shape() -> None:
    with HandDetector(DetectorConfig(video_mode=False)) as detector, pytest.raises(ValueError):
        detector.detect_image(np.zeros((10, 10), dtype=np.uint8))


@pytest.mark.skipif(not SAMPLE_IMAGE.exists(), reason="sample image not available")
def test_sample_image_detects_hands_with_landmarks() -> None:
    import cv2

    frame = cv2.imread(str(SAMPLE_IMAGE))
    assert frame is not None

    with HandDetector(DetectorConfig(video_mode=False, num_hands=2)) as detector:
        hands = detector.detect_image(frame)

    assert hands
    for hand in hands:
        assert len(hand.landmarks) == 21
        assert hand.handedness in {"Left", "Right"}
        assert 0.0 < hand.score <= 1.0
        analysis = analyze_hand(hand, aspect_ratio=frame.shape[1] / frame.shape[0])
        assert analysis.finger_count >= 0
