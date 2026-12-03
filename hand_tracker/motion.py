"""Per-hand movement analysis: speed, direction, trails and swipe events."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from .geometry import FINGER_TIPS, Point, clamp, palm_center
from .models import Hand

TrailPoint = tuple[float, float, float]  # x, y (pixels), timestamp (seconds)

_DIRECTION_SECTORS = (
    "right",
    "up-right",
    "up",
    "up-left",
    "left",
    "down-left",
    "down",
    "down-right",
)


def direction_from_velocity(vx: float, vy: float) -> str:
    """Map a pixel-space velocity to one of eight compass directions."""

    if abs(vx) < 1e-6 and abs(vy) < 1e-6:
        return "-"
    # y grows downward in image coordinates.
    angle = math.degrees(math.atan2(-vy, vx)) % 360.0
    index = int((angle + 22.5) // 45.0) % 8
    return _DIRECTION_SECTORS[index]


def _cardinal_direction(dx: float, dy: float, dominance: float = 1.15) -> str | None:
    if abs(dx) >= abs(dy) * dominance:
        return "right" if dx > 0 else "left"
    if abs(dy) >= abs(dx) * dominance:
        return "down" if dy > 0 else "up"
    return None


def _sample_at(points: deque[TrailPoint], target: float) -> TrailPoint:
    """Return the oldest point that is at or after ``target``."""

    for point in points:
        if point[2] >= target:
            return point
    return points[-1]


@dataclass(slots=True)
class HandMotion:
    """Motion state for a single tracked hand.

    All positions stored here are in pixels, which makes speed independent of
    frame resolution. Timestamps are seconds on a monotonic clock (or
    ``frame_index / fps`` when processing a video file).
    """

    track_id: int
    history_seconds: float = 1.2
    speed_window: float = 0.25
    finger_speed_window: float = 0.20
    swipe_window: float = 0.40
    swipe_distance_ratio: float = 0.14
    swipe_min_speed: float = 250.0
    swipe_cooldown: float = 1.10
    moving_speed: float = 25.0
    finger_moving_speed: float = 20.0

    path: deque[TrailPoint] = field(default_factory=lambda: deque(maxlen=240))
    fingertip_paths: dict[str, deque[TrailPoint]] = field(default_factory=dict)

    speed: float = 0.0
    velocity: tuple[float, float] = (0.0, 0.0)
    direction: str = "-"
    moving: bool = False

    finger_speeds: dict[str, float] = field(default_factory=dict)
    active_fingers: tuple[str, ...] = ()

    last_swipe: str | None = None
    swipe_until: float = -1.0
    new_swipe: bool = False
    swipe_count: int = 0

    _next_swipe_at: float = 0.0
    _last_update: float = -1.0

    def __post_init__(self) -> None:
        for finger in FINGER_TIPS:
            self.fingertip_paths.setdefault(finger, deque(maxlen=120))
        if not self.finger_speeds:
            self.finger_speeds = {finger: 0.0 for finger in FINGER_TIPS}

    def update(self, hand: Hand, now: float, frame_width: int, frame_height: int) -> None:
        """Add a new observation and recompute motion metrics."""

        self.new_swipe = False
        if now < self._last_update:
            # Timestamps must be monotonic; ignore a stale frame.
            return
        self._last_update = now

        center = palm_center(hand.landmarks)
        cx = clamp(center.x, 0.0, 1.0) * frame_width
        cy = clamp(center.y, 0.0, 1.0) * frame_height
        self.path.append((cx, cy, now))
        self._prune(self.path, now)

        self._update_velocity(now)
        self._update_fingers(hand, now, frame_width, frame_height)
        self._detect_swipe(now, frame_width, frame_height)

    def _prune(self, points: deque[TrailPoint], now: float) -> None:
        cutoff = now - self.history_seconds
        while points and points[0][2] < cutoff:
            points.popleft()

    def _update_velocity(self, now: float) -> None:
        if len(self.path) < 2:
            self.speed = 0.0
            self.velocity = (0.0, 0.0)
            self.direction = "-"
            self.moving = False
            return

        current = self.path[-1]
        target = now - self.speed_window
        past = _sample_at(self.path, target)
        dt = current[2] - past[2]
        if dt <= 1e-6:
            self.speed = 0.0
            self.velocity = (0.0, 0.0)
            self.direction = "-"
            self.moving = False
            return

        vx = (current[0] - past[0]) / dt
        vy = (current[1] - past[1]) / dt
        self.velocity = (vx, vy)
        self.speed = math.hypot(vx, vy)
        self.moving = self.speed >= self.moving_speed
        self.direction = direction_from_velocity(vx, vy) if self.moving else "-"

    def _update_fingers(self, hand: Hand, now: float, width: int, height: int) -> None:
        active: list[str] = []
        for finger, index in FINGER_TIPS.items():
            point = hand.landmarks[index]
            path = self.fingertip_paths[finger]
            path.append(
                (
                    clamp(point.x, 0.0, 1.0) * width,
                    clamp(point.y, 0.0, 1.0) * height,
                    now,
                )
            )
            self._prune(path, now)

            if len(path) < 2:
                self.finger_speeds[finger] = 0.0
                continue

            current = path[-1]
            past = _sample_at(path, now - self.finger_speed_window)
            dt = current[2] - past[2]
            if dt <= 1e-6:
                self.finger_speeds[finger] = 0.0
                continue

            speed = math.hypot(current[0] - past[0], current[1] - past[1]) / dt
            self.finger_speeds[finger] = speed
            if speed >= self.finger_moving_speed:
                active.append(finger)

        self.active_fingers = tuple(active)

    def _detect_swipe(self, now: float, width: int, height: int) -> None:
        if now < self._next_swipe_at or len(self.path) < 2:
            return

        start = _sample_at(self.path, now - self.swipe_window)
        end = self.path[-1]
        span = end[2] - start[2]
        if span < self.swipe_window * 0.35:
            return

        dx = end[0] - start[0]
        dy = end[1] - start[1]
        distance_travelled = math.hypot(dx, dy)
        threshold = self.swipe_distance_ratio * min(width, height)
        if distance_travelled < threshold:
            return

        average_speed = distance_travelled / span
        if average_speed < self.swipe_min_speed:
            return

        swipe = _cardinal_direction(dx, dy)
        if swipe is None:
            return

        self.last_swipe = swipe
        self.swipe_until = now + 1.0
        self._next_swipe_at = now + self.swipe_cooldown
        self.new_swipe = True
        self.swipe_count += 1

    @property
    def position(self) -> Point:
        if not self.path:
            return Point(0.0, 0.0)
        return Point(self.path[-1][0], self.path[-1][1])

    @property
    def trail(self) -> list[Point]:
        return [Point(x, y) for x, y, _ in self.path]

    def swipe_visible(self, now: float) -> bool:
        return self.last_swipe is not None and now <= self.swipe_until
