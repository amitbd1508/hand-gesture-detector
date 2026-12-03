"""Synthetic hand landmarks used by the unit tests."""

from __future__ import annotations

from hand_tracker.geometry import (
    INDEX_DIP,
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_DIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    PINKY_DIP,
    PINKY_MCP,
    PINKY_PIP,
    PINKY_TIP,
    RING_DIP,
    RING_MCP,
    RING_PIP,
    RING_TIP,
    THUMB_CMC,
    THUMB_IP,
    THUMB_MCP,
    THUMB_TIP,
    WRIST,
    Landmark,
)
from hand_tracker.models import Hand

# An open right hand, palm toward the camera, fingertips up.
_OPEN: dict[int, Landmark] = {
    WRIST: Landmark(0.50, 0.90),
    THUMB_CMC: Landmark(0.42, 0.82),
    THUMB_MCP: Landmark(0.35, 0.75),
    THUMB_IP: Landmark(0.29, 0.68),
    THUMB_TIP: Landmark(0.24, 0.61),
    INDEX_MCP: Landmark(0.42, 0.60),
    INDEX_PIP: Landmark(0.41, 0.47),
    INDEX_DIP: Landmark(0.405, 0.40),
    INDEX_TIP: Landmark(0.40, 0.33),
    MIDDLE_MCP: Landmark(0.50, 0.58),
    MIDDLE_PIP: Landmark(0.50, 0.44),
    MIDDLE_DIP: Landmark(0.50, 0.37),
    MIDDLE_TIP: Landmark(0.50, 0.30),
    RING_MCP: Landmark(0.58, 0.60),
    RING_PIP: Landmark(0.59, 0.47),
    RING_DIP: Landmark(0.595, 0.40),
    RING_TIP: Landmark(0.60, 0.33),
    PINKY_MCP: Landmark(0.65, 0.63),
    PINKY_PIP: Landmark(0.67, 0.53),
    PINKY_DIP: Landmark(0.68, 0.47),
    PINKY_TIP: Landmark(0.69, 0.41),
}

# Curled DIP/TIP positions. The PIP stays near its open position so the finger
# reads as folded toward the palm.
_FOLDED: dict[str, dict[int, Landmark]] = {
    "thumb": {THUMB_IP: Landmark(0.47, 0.69), THUMB_TIP: Landmark(0.51, 0.66)},
    "index": {INDEX_DIP: Landmark(0.43, 0.56), INDEX_TIP: Landmark(0.44, 0.62)},
    "middle": {MIDDLE_DIP: Landmark(0.51, 0.54), MIDDLE_TIP: Landmark(0.52, 0.60)},
    "ring": {RING_DIP: Landmark(0.595, 0.57), RING_TIP: Landmark(0.60, 0.62)},
    "pinky": {PINKY_DIP: Landmark(0.665, 0.60), PINKY_TIP: Landmark(0.67, 0.64)},
}
_FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")


def make_hand(
    pattern: str = "11111",
    *,
    handedness: str = "Right",
    shift: tuple[float, float] = (0.0, 0.0),
    flip_vertical: bool = False,
) -> Hand:
    """Build a synthetic hand from a five-bit finger pattern.

    ``pattern[0]`` is the thumb, ``pattern[4]`` the pinky. ``1`` means the
    finger is extended.
    """

    if len(pattern) != 5 or set(pattern) - {"0", "1"}:
        raise ValueError("pattern must be five characters of 0/1")

    points = dict(_OPEN)
    for name, bit in zip(_FINGER_NAMES, pattern):
        if bit == "0":
            points.update(_FOLDED[name])

    dx, dy = shift
    landmarks = []
    for index in range(21):
        point = points[index]
        x = point.x + dx
        y = point.y + dy
        if flip_vertical:
            y = 2 * 0.90 - y
        landmarks.append(Landmark(x, y, point.z))

    return Hand(
        landmarks=landmarks,
        handedness=handedness,
        score=0.99,
        world_landmarks=list(landmarks),
    )


def make_ok_hand() -> Hand:
    """A synthetic OK sign: thumb and index tips touch, three fingers up."""

    hand = make_hand("00111")
    landmarks = list(hand.landmarks)
    index_tip = landmarks[INDEX_TIP]
    landmarks[THUMB_IP] = Landmark(0.41, 0.68)
    landmarks[THUMB_TIP] = Landmark(index_tip.x, index_tip.y, index_tip.z)
    return Hand(
        landmarks=landmarks,
        handedness=hand.handedness,
        score=hand.score,
        world_landmarks=list(landmarks),
    )
