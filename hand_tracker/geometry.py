"""Small geometry helpers shared by detection, gestures and motion tracking."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Landmark:
    """A single hand landmark.

    ``x`` and ``y`` are normalised image coordinates (0..1) for the classic
    MediaPipe result, or metres when the landmark comes from
    ``hand_world_landmarks``.
    """

    x: float
    y: float
    z: float = 0.0


@dataclass(frozen=True, slots=True)
class Point:
    x: float
    y: float


# Landmark indices used by the MediaPipe hand model.
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

FINGER_TIPS = {
    "thumb": THUMB_TIP,
    "index": INDEX_TIP,
    "middle": MIDDLE_TIP,
    "ring": RING_TIP,
    "pinky": PINKY_TIP,
}

FINGER_PIPS = {
    "thumb": THUMB_IP,
    "index": INDEX_PIP,
    "middle": MIDDLE_PIP,
    "ring": RING_PIP,
    "pinky": PINKY_PIP,
}

PALM_INDICES = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)


def distance(
    a: Landmark,
    b: Landmark,
    *,
    aspect: float = 1.0,
    use_z: bool = False,
) -> float:
    """Euclidean distance between two landmarks.

    ``aspect`` stretches the x axis so normalised coordinates keep their
    proportions (pass frame_width / frame_height). Set ``use_z`` for world
    landmarks, where z is a real metric value.
    """

    dx = (a.x - b.x) * aspect
    dy = a.y - b.y
    dz = (a.z - b.z) if use_z else 0.0
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def angle_at(a: Landmark, b: Landmark, c: Landmark, *, aspect: float = 1.0, use_z: bool = False) -> float:
    """Return the angle ABC in degrees (0..180)."""

    v1x = (a.x - b.x) * aspect
    v1y = a.y - b.y
    v1z = (a.z - b.z) if use_z else 0.0
    v2x = (c.x - b.x) * aspect
    v2y = c.y - b.y
    v2z = (c.z - b.z) if use_z else 0.0

    n1 = math.sqrt(v1x * v1x + v1y * v1y + v1z * v1z)
    n2 = math.sqrt(v2x * v2x + v2y * v2y + v2z * v2z)
    if n1 == 0.0 or n2 == 0.0:
        return 0.0

    cosine = (v1x * v2x + v1y * v2y + v1z * v2z) / (n1 * n2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def palm_center(landmarks: Sequence[Landmark]) -> Landmark:
    """Average of the wrist and the four finger base joints."""

    points = [landmarks[i] for i in PALM_INDICES]
    return Landmark(
        x=sum(p.x for p in points) / len(points),
        y=sum(p.y for p in points) / len(points),
        z=sum(p.z for p in points) / len(points),
    )


def palm_size(landmarks: Sequence[Landmark], *, aspect: float = 1.0, use_z: bool = False) -> float:
    """Wrist-to-middle-finger-base distance, a stable scale for one hand."""

    return max(distance(landmarks[WRIST], landmarks[MIDDLE_MCP], aspect=aspect, use_z=use_z), 1e-6)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def mean_point(points: Iterable[Point]) -> Point:
    points = list(points)
    if not points:
        return Point(0.0, 0.0)
    return Point(sum(p.x for p in points) / len(points), sum(p.y for p in points) / len(points))
