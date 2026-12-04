"""String-drawing canvas driven by thumb/index pinches."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .gestures import is_pinch, pinch_point

# BGR colours for completed strokes.
STROKE_COLORS: tuple[tuple[int, int, int], ...] = (
    (255, 205, 0),   # left-ish cyan
    (255, 0, 230),   # right-ish magenta
    (60, 220, 120),  # green
    (0, 165, 255),   # orange
    (255, 255, 255),
)


@dataclass(slots=True)
class StringStroke:
    """A polyline drawn by one hand or by two hands pinching together."""

    points: list[tuple[int, int]]
    color: tuple[int, int, int]
    anchor_ids: tuple[int, ...]


@dataclass(slots=True)
class PinchDragCanvas:
    """Track pinch gestures and convert them into drawable strokes.

    One pinched hand draws by following that hand's pinch point. Two pinched
    hands draw a "string" by tracking the midpoint between their pinch points.
    """

    pinch_on_ratio: float = 0.30
    pinch_off_ratio: float = 0.40
    min_point_distance: float = 6.0
    min_points_per_stroke: int = 4

    strokes: list[StringStroke] = field(default_factory=list)
    active_strokes: dict[tuple[int, ...], StringStroke] = field(default_factory=dict)
    active_anchors: dict[tuple[int, ...], tuple[int, int]] = field(default_factory=dict)
    pinched_ids: set[int] = field(default_factory=set)

    @property
    def enabled(self) -> bool:
        return bool(self.active_strokes)

    def reset(self) -> None:
        self.strokes.clear()
        self.active_strokes.clear()
        self.active_anchors.clear()
        self.pinched_ids.clear()

    def clear(self) -> int:
        """Remove completed strokes and reset active drawing state."""

        count = len(self.strokes) + len(self.active_strokes)
        self.reset()
        return count

    def clear_on_swipe_left(self, tracked: list) -> int:
        """Clear the drawing when a tracked hand performs a left swipe.

        Returns the number of removed drawing items, or 0 when no left swipe
        happened or there was nothing to clear.
        """

        for item in tracked:
            motion = getattr(item, "motion", None)
            if (
                motion is not None
                and getattr(motion, "new_swipe", False)
                and getattr(motion, "last_swipe", None) == "left"
            ):
                return self.clear()
        return 0

    def update(self, tracked: list, frame_width: int, frame_height: int) -> dict[str, object]:
        aspect = frame_width / max(frame_height, 1)
        pinches = self._collect_pinches(tracked, aspect, frame_width, frame_height)
        self.pinched_ids = {track_id for track_id, _ in pinches}

        events: dict[str, object] = {
            "pinched_count": len(pinches),
            "stroke_started": False,
            "stroke_finished": False,
        }

        if len(pinches) == 0:
            if self._finish_all():
                events["stroke_finished"] = True
            return events

        if len(pinches) == 1:
            track_id, point = pinches[0]
            desired = (track_id,)
        else:
            # Two-hand mode: draw a string between the two active pinch points.
            first_id, first = pinches[0]
            second_id, second = pinches[1]
            desired = tuple(sorted((first_id, second_id)))
            point = (
                (first[0] + second[0]) // 2,
                (first[1] + second[1]) // 2,
            )

        # If the anchor hand(s) changed (e.g. second hand joined), commit the
        # previous stroke and start a new one for the new mode.
        for key in list(self.active_strokes):
            if key != desired:
                self._finish_stroke(key)
                events["stroke_finished"] = True

        if desired not in self.active_strokes:
            self._start_stroke(desired, point)
            events["stroke_started"] = True
        self._append_point(desired, point)
        return events

    def _collect_pinches(
        self, tracked: list, aspect: float, frame_width: int, frame_height: int
    ) -> list[tuple[int, tuple[int, int]]]:
        pinches: list[tuple[int, tuple[int, int]]] = []
        for item in tracked:
            track_id = item.track_id
            hand = item.hand
            threshold = (
                self.pinch_off_ratio if track_id in self.pinched_ids else self.pinch_on_ratio
            )
            if not is_pinch(hand, aspect_ratio=aspect, threshold=threshold):
                continue
            point = pinch_point(hand)
            pinches.append(
                (
                    track_id,
                    (
                        self._to_px(point.x, frame_width),
                        self._to_px(point.y, frame_height),
                    ),
                )
            )
        # Stable order by track id so the same pair keeps the same key.
        pinches.sort(key=lambda entry: entry[0])
        return pinches

    @staticmethod
    def _to_px(value: float, scale: float) -> int:
        return round(max(0.0, min(1.0, value)) * scale)

    def _start_stroke(self, key: tuple[int, ...], point: tuple[int, int]) -> None:
        color = self._color_for_key(key)
        stroke = StringStroke(points=[point], color=color, anchor_ids=key)
        self.active_strokes[key] = stroke
        self.active_anchors[key] = point

    def _append_point(self, key: tuple[int, ...], point: tuple[int, int]) -> None:
        stroke = self.active_strokes.get(key)
        if stroke is None:
            return
        last = stroke.points[-1]
        if math.hypot(point[0] - last[0], point[1] - last[1]) < self.min_point_distance:
            return
        stroke.points.append(point)
        self.active_anchors[key] = point

    def _finish_stroke(self, key: tuple[int, ...]) -> bool:
        stroke = self.active_strokes.pop(key, None)
        self.active_anchors.pop(key, None)
        if stroke is None:
            return False
        if len(stroke.points) >= self.min_points_per_stroke:
            self.strokes.append(stroke)
            return True
        return False

    def _finish_all(self) -> bool:
        changed = False
        for key in list(self.active_strokes):
            changed = self._finish_stroke(key) or changed
        return changed

    def _color_for_key(self, key: tuple[int, ...]) -> tuple[int, int, int]:
        if len(key) >= 2:
            return (80, 255, 255)  # bright yellow "string"
        index = key[0] % len(STROKE_COLORS)
        return STROKE_COLORS[index]

    def active_points(self) -> list[tuple[tuple[int, int], tuple[int, int, int]]]:
        result = []
        for key, stroke in self.active_strokes.items():
            anchor = self.active_anchors.get(key)
            if anchor is not None:
                result.append((anchor, stroke.color))
        return result
