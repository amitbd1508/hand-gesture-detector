"""Finger-state estimation and static gesture classification."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .geometry import (
    FINGER_PIPS,
    FINGER_TIPS,
    INDEX_TIP,
    PINKY_MCP,
    THUMB_IP,
    THUMB_MCP,
    THUMB_TIP,
    WRIST,
    Landmark,
    angle_at,
    distance,
    palm_size,
)
from .models import Hand

# Tuned against MediaPipe world landmarks. A fingertip has to be clearly
# farther from the wrist than the PIP joint to count as extended.
FINGER_EXTEND_RATIO = 1.08
FINGER_DIP_RATIO = 1.01
THUMB_MIN_IP_ANGLE = 125.0
THUMB_MIN_REACH = 0.80
PINCH_RATIO = 0.35
THUMB_DIRECTION_RATIO = 0.35


class Gesture(str, Enum):
    """Recognised static hand poses."""

    FIST = "Fist"
    OPEN_PALM = "Open Palm"
    THUMBS_UP = "Thumbs Up"
    THUMBS_DOWN = "Thumbs Down"
    POINTING = "Pointing"
    PEACE = "Peace"
    THREE = "Three"
    FOUR = "Four"
    OK = "OK"
    ROCK = "Rock"
    CALL_ME = "Call Me"
    GUN = "Gun"
    UNKNOWN = "Unknown"


@dataclass(frozen=True, slots=True)
class FingerStates:
    thumb: bool = False
    index: bool = False
    middle: bool = False
    ring: bool = False
    pinky: bool = False

    @property
    def count(self) -> int:
        return sum((self.thumb, self.index, self.middle, self.ring, self.pinky))

    @property
    def pattern(self) -> str:
        """Five-character pattern such as ``01100`` (thumb..pinky)."""

        return "".join("1" if state else "0" for state in self.as_tuple())

    def as_tuple(self) -> tuple[bool, bool, bool, bool, bool]:
        return (self.thumb, self.index, self.middle, self.ring, self.pinky)

    def names_up(self) -> list[str]:
        return [name for name, up in zip(("thumb", "index", "middle", "ring", "pinky"), self.as_tuple()) if up]


@dataclass(frozen=True, slots=True)
class HandAnalysis:
    """Everything derived from one set of landmarks for a single frame."""

    fingers: FingerStates
    gesture: Gesture
    pattern: str

    @property
    def finger_count(self) -> int:
        return self.fingers.count

    def describe(self, handedness: str) -> str:
        return f"{handedness} | {self.gesture.value} | {self.finger_count} fingers"


_PATTERN_GESTURES: dict[tuple[bool, bool, bool, bool, bool], Gesture] = {
    (False, False, False, False, False): Gesture.FIST,
    (True, True, True, True, True): Gesture.OPEN_PALM,
    (False, True, False, False, False): Gesture.POINTING,
    (False, True, True, False, False): Gesture.PEACE,
    (False, True, True, True, False): Gesture.THREE,
    (False, True, True, True, True): Gesture.FOUR,
    (False, True, False, False, True): Gesture.ROCK,
    (True, True, False, False, False): Gesture.GUN,
    (True, False, False, False, True): Gesture.CALL_ME,
    (True, True, True, False, False): Gesture.THREE,
    (True, True, True, True, False): Gesture.FOUR,
}


def _metric_landmarks(hand: Hand, aspect_ratio: float):
    """Return (landmarks, aspect, use_z) preferring metric world landmarks."""

    if hand.world_landmarks is not None:
        return hand.world_landmarks, 1.0, True
    return hand.landmarks, aspect_ratio, False


def finger_states(hand: Hand, aspect_ratio: float = 1.0) -> FingerStates:
    """Estimate which fingers are extended, independent of hand rotation."""

    landmarks, aspect, use_z = _metric_landmarks(hand, aspect_ratio)
    palm = palm_size(landmarks, aspect=aspect, use_z=use_z)
    wrist = landmarks[WRIST]

    states: dict[str, bool] = {}
    for finger in ("index", "middle", "ring", "pinky"):
        tip = landmarks[FINGER_TIPS[finger]]
        pip = landmarks[FINGER_PIPS[finger]]
        dip = landmarks[FINGER_TIPS[finger] - 1]
        tip_distance = distance(wrist, tip, aspect=aspect, use_z=use_z)
        pip_distance = distance(wrist, pip, aspect=aspect, use_z=use_z)
        dip_distance = distance(wrist, dip, aspect=aspect, use_z=use_z)
        states[finger] = (
            tip_distance > pip_distance * FINGER_EXTEND_RATIO
            and tip_distance > dip_distance * FINGER_DIP_RATIO
        )

    # The thumb has a very different range of motion: use the bend at the IP
    # joint plus how far the tip reaches away from the pinky base.
    thumb_mcp = landmarks[THUMB_MCP]
    thumb_ip = landmarks[THUMB_IP]
    thumb_tip = landmarks[THUMB_TIP]
    ip_angle = angle_at(thumb_mcp, thumb_ip, thumb_tip, aspect=aspect, use_z=use_z)
    reach = distance(thumb_tip, landmarks[PINKY_MCP], aspect=aspect, use_z=use_z) / palm
    states["thumb"] = ip_angle >= THUMB_MIN_IP_ANGLE and reach >= THUMB_MIN_REACH

    return FingerStates(**states)


def _thumb_direction(hand: Hand, aspect_ratio: float) -> Gesture:
    """Distinguish thumbs up/down from a sideways thumb."""

    tip = hand.landmarks[THUMB_TIP]
    mcp = hand.landmarks[THUMB_MCP]
    palm = palm_size(hand.landmarks, aspect=aspect_ratio)
    vertical = (tip.y - mcp.y) / palm
    if vertical < -THUMB_DIRECTION_RATIO:
        return Gesture.THUMBS_UP
    if vertical > THUMB_DIRECTION_RATIO:
        return Gesture.THUMBS_DOWN
    return Gesture.UNKNOWN


def classify_gesture(
    hand: Hand,
    states: FingerStates | None = None,
    aspect_ratio: float = 1.0,
) -> Gesture:
    """Classify a static pose from the current finger states."""

    if states is None:
        states = finger_states(hand, aspect_ratio=aspect_ratio)

    landmarks, aspect, use_z = _metric_landmarks(hand, aspect_ratio)
    palm = palm_size(landmarks, aspect=aspect, use_z=use_z)

    # OK sign: thumb and index tips touch while the other three fingers are up.
    pinch = distance(
        landmarks[THUMB_TIP], landmarks[INDEX_TIP], aspect=aspect, use_z=use_z
    ) / palm
    if pinch < PINCH_RATIO and states.middle and states.ring and states.pinky:
        return Gesture.OK

    if states.as_tuple() == (True, False, False, False, False):
        return _thumb_direction(hand, aspect_ratio)

    return _PATTERN_GESTURES.get(states.as_tuple(), Gesture.UNKNOWN)


def pinch_ratio(hand: Hand, aspect_ratio: float = 1.0) -> float:
    """Return thumb-tip to index-tip distance normalised by palm size."""

    landmarks, aspect, use_z = _metric_landmarks(hand, aspect_ratio)
    palm = palm_size(landmarks, aspect=aspect, use_z=use_z)
    return distance(landmarks[THUMB_TIP], landmarks[INDEX_TIP], aspect=aspect, use_z=use_z) / palm


def is_pinch(hand: Hand, aspect_ratio: float = 1.0, threshold: float = PINCH_RATIO) -> bool:
    """True when thumb and index finger tips are touching."""

    return pinch_ratio(hand, aspect_ratio=aspect_ratio) < threshold


def pinch_point(hand: Hand) -> Landmark:
    """Midpoint between thumb and index tips in normalised image coordinates."""

    thumb = hand.landmarks[THUMB_TIP]
    index = hand.landmarks[INDEX_TIP]
    return Landmark(
        x=(thumb.x + index.x) / 2.0,
        y=(thumb.y + index.y) / 2.0,
        z=(thumb.z + index.z) / 2.0,
    )


def analyze_hand(hand: Hand, aspect_ratio: float = 1.0) -> HandAnalysis:
    """Run finger-state estimation and gesture classification for one hand."""

    states = finger_states(hand, aspect_ratio=aspect_ratio)
    gesture = classify_gesture(hand, states, aspect_ratio=aspect_ratio)
    return HandAnalysis(fingers=states, gesture=gesture, pattern=states.pattern)
