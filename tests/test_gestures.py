"""Tests for finger-state estimation and static gesture classification."""

from __future__ import annotations

import pytest
from helpers import make_hand, make_ok_hand

from hand_tracker.gestures import Gesture, analyze_hand, finger_states


@pytest.mark.parametrize(
    ("pattern", "expected", "finger_count"),
    [
        ("11111", Gesture.OPEN_PALM, 5),
        ("00000", Gesture.FIST, 0),
        ("01000", Gesture.POINTING, 1),
        ("01100", Gesture.PEACE, 2),
        ("01110", Gesture.THREE, 3),
        ("01111", Gesture.FOUR, 4),
        ("01001", Gesture.ROCK, 2),
        ("10001", Gesture.CALL_ME, 2),
        ("11000", Gesture.GUN, 2),
    ],
)
def test_static_gestures(pattern: str, expected: Gesture, finger_count: int) -> None:
    hand = make_hand(pattern)
    analysis = analyze_hand(hand)

    assert analysis.fingers.pattern == pattern
    assert analysis.finger_count == finger_count
    assert analysis.gesture is expected


def test_thumbs_up_and_down() -> None:
    up = analyze_hand(make_hand("10000"))
    down = analyze_hand(make_hand("10000", flip_vertical=True))

    assert up.gesture is Gesture.THUMBS_UP
    assert down.gesture is Gesture.THUMBS_DOWN


def test_ok_sign() -> None:
    analysis = analyze_hand(make_ok_hand())

    assert analysis.gesture is Gesture.OK
    assert analysis.fingers.middle and analysis.fingers.ring and analysis.fingers.pinky


def test_folded_thumb_does_not_count_as_extended() -> None:
    states = finger_states(make_hand("01111"))

    assert not states.thumb
    assert states.count == 4
    assert states.pattern == "01111"


def test_unknown_pattern() -> None:
    analysis = analyze_hand(make_hand("00100"))

    assert analysis.gesture is Gesture.UNKNOWN
    assert analysis.finger_count == 1


def test_analysis_describe() -> None:
    analysis = analyze_hand(make_hand("11111"))

    assert analysis.describe("Right") == "Right | Open Palm | 5 fingers"
