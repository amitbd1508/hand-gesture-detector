"""Tests for motion metrics, swipe detection and track continuity."""

from __future__ import annotations

from helpers import make_hand

from hand_tracker.gestures import Gesture
from hand_tracker.tracker import HandTrackManager

FPS = 30.0
WIDTH = 640
HEIGHT = 480


def _feed(
    manager: HandTrackManager,
    shifts: list[tuple[float, float]],
    patterns: list[str] | None = None,
    *,
    start: float = 0.0,
) -> list:
    results = []
    for index, (dx, dy) in enumerate(shifts):
        pattern = patterns[index] if patterns else "11111"
        hand = make_hand(pattern, shift=(dx, dy))
        results.append(manager.update([hand], start + index / FPS, WIDTH, HEIGHT))
    return results


def test_still_hand_has_no_motion() -> None:
    manager = HandTrackManager(smoothing_frames=1)
    results = _feed(manager, [(0.0, 0.0)] * 10)
    tracked = results[-1][0]

    assert tracked.motion.speed < 1.0
    assert not tracked.motion.moving
    assert tracked.motion.direction == "-"
    assert tracked.motion.last_swipe is None


def test_moving_hand_reports_speed_and_direction() -> None:
    manager = HandTrackManager(smoothing_frames=1)
    shifts = [(index * 0.02, 0.0) for index in range(13)]
    results = _feed(manager, shifts)
    tracked = results[-1][0]

    assert tracked.motion.speed > 250
    assert tracked.motion.moving
    assert tracked.motion.direction == "right"
    assert tracked.motion.velocity[0] > 0
    assert tracked.motion.active_fingers
    assert tracked.motion.finger_speeds["index"] > 20


def test_fast_horizontal_motion_triggers_swipe() -> None:
    manager = HandTrackManager(smoothing_frames=1)
    shifts = [(index * 0.02, 0.0) for index in range(13)]
    _feed(manager, shifts)
    motion = manager.tracks[1].motion

    assert motion.last_swipe == "right"
    assert motion.swipe_count == 1
    assert motion.swipe_visible(12 / FPS)


def test_fast_left_motion_triggers_left_swipe() -> None:
    manager = HandTrackManager(smoothing_frames=1)
    shifts = [(-index * 0.02, 0.0) for index in range(13)]
    _feed(manager, shifts)
    motion = manager.tracks[1].motion

    assert motion.last_swipe == "left"
    assert motion.swipe_count == 1


def test_vertical_motion_direction() -> None:
    manager = HandTrackManager(smoothing_frames=1)
    shifts = [(0.0, -index * 0.02) for index in range(8)]
    tracked = _feed(manager, shifts)[-1][0]

    assert tracked.motion.direction == "up"
    assert tracked.motion.velocity[1] < 0


def test_track_ids_are_stable_for_two_hands() -> None:
    manager = HandTrackManager(smoothing_frames=1)
    ids = set()
    for index in range(8):
        hands = [
            make_hand("11111", handedness="Right", shift=(-0.22 + index * 0.005, 0.0)),
            make_hand("00000", handedness="Left", shift=(0.22 - index * 0.005, 0.0)),
        ]
        tracked = manager.update(hands, index / FPS, WIDTH, HEIGHT)
        assert len(tracked) == 2
        ids.update(item.track_id for item in tracked)

    assert len(ids) == 2


def test_gesture_is_debounced() -> None:
    manager = HandTrackManager(smoothing_frames=3)
    _feed(manager, [(0.0, 0.0)] * 5, patterns=["11111"] * 5)

    one = _feed(manager, [(0.0, 0.0)], patterns=["00000"], start=5 / FPS)
    two = _feed(manager, [(0.0, 0.0)], patterns=["00000"], start=6 / FPS)
    three = _feed(manager, [(0.0, 0.0)], patterns=["00000"], start=7 / FPS)

    assert one[-1][0].gesture is Gesture.OPEN_PALM
    assert one[-1][0].raw_gesture is Gesture.FIST
    assert two[-1][0].gesture is Gesture.OPEN_PALM
    assert three[-1][0].gesture is Gesture.FIST


def test_tracks_expire_when_hand_disappears() -> None:
    manager = HandTrackManager(smoothing_frames=1)
    manager.update([make_hand()], 0.0, WIDTH, HEIGHT)
    assert manager.tracks

    tracked = manager.update([], 2.0, WIDTH, HEIGHT)

    assert tracked == []
    assert manager.tracks == {}
