"""Tests for pinch detection and pinch-drag drawing canvas."""

from __future__ import annotations

from helpers import make_hand

from hand_tracker.canvas import PinchDragCanvas
from hand_tracker.gestures import is_pinch, pinch_point, pinch_ratio
from hand_tracker.models import Hand
from hand_tracker.tracker import HandTrackManager


def _pinched_hand(handedness: str = "Right", *, shift: tuple[float, float] = (0.0, 0.0)) -> Hand:
    hand = make_hand("11111", handedness=handedness, shift=shift)
    landmarks = list(hand.landmarks)
    landmarks[4] = landmarks[8]  # thumb tip touches index tip
    return Hand(
        landmarks=landmarks,
        handedness=handedness,
        score=1.0,
        world_landmarks=list(landmarks),
    )


def test_pinch_helpers_detect_touching_fingers() -> None:
    hand = _pinched_hand()
    assert pinch_ratio(hand) < 0.3
    assert is_pinch(hand)
    point = pinch_point(hand)
    assert point.x == hand.landmarks[8].x
    assert point.y == hand.landmarks[8].y


def test_open_hand_is_not_pinch() -> None:
    hand = make_hand("11111")
    assert pinch_ratio(hand) > 0.3
    assert not is_pinch(hand)


def test_single_hand_pinch_drag_creates_stroke() -> None:
    manager = HandTrackManager(smoothing_frames=1)
    canvas = PinchDragCanvas()

    for i in range(30):
        hand = _pinched_hand(shift=(i * 0.01, 0.0))
        tracked = manager.update([hand], i / 30.0, 640, 480)
        canvas.update(tracked, 640, 480)

    assert len(canvas.active_strokes) == 1
    stroke = next(iter(canvas.active_strokes.values()))
    assert len(stroke.points) >= 10

    # Release pinch.
    for i in range(30, 40):
        tracked = manager.update([make_hand("11111", shift=(0.29, 0.0))], i / 30.0, 640, 480)
        canvas.update(tracked, 640, 480)

    assert len(canvas.active_strokes) == 0
    assert len(canvas.strokes) == 1
    assert len(canvas.strokes[0].points) >= 10


def test_two_handed_pinch_draws_single_string() -> None:
    manager = HandTrackManager(smoothing_frames=1)
    canvas = PinchDragCanvas()

    for i in range(25):
        # Move both pinched hands together so the midpoint travels.
        left = _pinched_hand("Left", shift=(0.10 + i * 0.005, 0.0))
        right = _pinched_hand("Right", shift=(-0.10 + i * 0.005, 0.0))
        tracked = manager.update([left, right], i / 30.0, 640, 480)
        canvas.update(tracked, 640, 480)

    assert len(canvas.active_strokes) == 1
    key = next(iter(canvas.active_strokes))
    assert len(key) == 2
    assert len(next(iter(canvas.active_strokes.values())).points) >= 5


def test_clear_removes_strokes() -> None:
    canvas = PinchDragCanvas()
    manager = HandTrackManager(smoothing_frames=1)
    for i in range(20):
        hand = _pinched_hand(shift=(i * 0.01, 0.0))
        tracked = manager.update([hand], i / 30.0, 640, 480)
        canvas.update(tracked, 640, 480)
    removed = canvas.clear()
    assert removed >= 1
    assert canvas.strokes == []
    assert canvas.active_strokes == {}
