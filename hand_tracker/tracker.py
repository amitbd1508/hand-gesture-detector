"""Track detected hands across frames and keep per-hand motion state."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .geometry import palm_center
from .gestures import Gesture, HandAnalysis, analyze_hand
from .models import Hand
from .motion import HandMotion


@dataclass(slots=True)
class TrackedHand:
    """A detection enriched with a stable id, gesture history and motion."""

    track_id: int
    hand: Hand
    analysis: HandAnalysis
    gesture: Gesture
    raw_gesture: Gesture
    motion: HandMotion

    @property
    def handedness(self) -> str:
        return self.hand.handedness


class _GestureFilter:
    """Debounce frame-to-frame gesture flicker."""

    def __init__(self, gesture: Gesture, required_frames: int) -> None:
        self.stable = gesture
        self.required_frames = max(1, required_frames)
        self.candidate: Gesture | None = None
        self.count = 0

    def update(self, gesture: Gesture) -> Gesture:
        if gesture == self.stable:
            self.candidate = None
            self.count = 0
            return self.stable

        if gesture == self.candidate:
            self.count += 1
        else:
            self.candidate = gesture
            self.count = 1

        if self.count >= self.required_frames:
            self.stable = gesture
            self.candidate = None
            self.count = 0
        return self.stable


@dataclass(slots=True)
class _Track:
    track_id: int
    handedness: str
    center: tuple[float, float]
    last_seen: float
    motion: HandMotion
    gesture_filter: _GestureFilter
    analysis: HandAnalysis
    hand: Hand


class HandTrackManager:
    """Assign detections to tracks using palm proximity and handedness."""

    def __init__(
        self,
        *,
        smoothing_frames: int = 3,
        stale_seconds: float = 0.65,
        match_threshold: float = 0.30,
    ) -> None:
        self.smoothing_frames = smoothing_frames
        self.stale_seconds = stale_seconds
        self.match_threshold = match_threshold
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1

    @property
    def tracks(self) -> dict[int, _Track]:
        return self._tracks

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def update(
        self,
        hands: list[Hand],
        now: float,
        frame_width: int,
        frame_height: int,
    ) -> list[TrackedHand]:
        aspect = frame_width / max(frame_height, 1)
        detections = [
            {
                "hand": hand,
                "center": self._center(hand),
                "analysis": analyze_hand(hand, aspect_ratio=aspect),
            }
            for hand in hands
        ]

        active = {
            track_id: track
            for track_id, track in self._tracks.items()
            if now - track.last_seen <= self.stale_seconds
        }

        pairs: list[tuple[float, int, int]] = []
        for detection_index, detection in enumerate(detections):
            cx, cy = detection["center"]
            for track_id, track in active.items():
                tx, ty = track.center
                cost = math.hypot(cx - tx, cy - ty)
                if (
                    track.handedness != "Unknown"
                    and detection["hand"].handedness != "Unknown"
                    and track.handedness != detection["hand"].handedness
                ):
                    cost += 0.08
                if cost <= self.match_threshold:
                    pairs.append((cost, detection_index, track_id))

        pairs.sort(key=lambda item: item[0])
        matched_detections: dict[int, _Track] = {}
        used_tracks: set[int] = set()
        for _, detection_index, track_id in pairs:
            if detection_index in matched_detections or track_id in used_tracks:
                continue
            matched_detections[detection_index] = active[track_id]
            used_tracks.add(track_id)

        results: list[TrackedHand] = []
        for detection_index, detection in enumerate(detections):
            hand: Hand = detection["hand"]
            analysis: HandAnalysis = detection["analysis"]
            center = detection["center"]

            track = matched_detections.get(detection_index)
            if track is None:
                track_id = self._next_id
                self._next_id += 1
                track = _Track(
                    track_id=track_id,
                    handedness=hand.handedness,
                    center=center,
                    last_seen=now,
                    motion=HandMotion(track_id=track_id),
                    gesture_filter=_GestureFilter(analysis.gesture, self.smoothing_frames),
                    analysis=analysis,
                    hand=hand,
                )
                self._tracks[track_id] = track
            else:
                track.handedness = hand.handedness
                track.center = center
                track.last_seen = now
                track.analysis = analysis
                track.hand = hand

            track.motion.update(hand, now, frame_width, frame_height)
            stable_gesture = track.gesture_filter.update(analysis.gesture)

            results.append(
                TrackedHand(
                    track_id=track.track_id,
                    hand=hand,
                    analysis=analysis,
                    gesture=stable_gesture,
                    raw_gesture=analysis.gesture,
                    motion=track.motion,
                )
            )

        expired = [
            track_id
            for track_id, track in self._tracks.items()
            if now - track.last_seen > self.stale_seconds
        ]
        for track_id in expired:
            del self._tracks[track_id]

        results.sort(key=lambda tracked: tracked.track_id)
        return results

    @staticmethod
    def _center(hand: Hand) -> tuple[float, float]:
        center = palm_center(hand.landmarks)
        return center.x, center.y
