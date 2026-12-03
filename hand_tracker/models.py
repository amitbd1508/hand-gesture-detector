"""Plain data containers used across the project."""

from __future__ import annotations

from dataclasses import dataclass

from .geometry import Landmark


@dataclass(slots=True)
class Hand:
    """A detected hand with 21 landmarks."""

    landmarks: list[Landmark]
    handedness: str = "Unknown"
    score: float = 1.0
    world_landmarks: list[Landmark] | None = None

    def __post_init__(self) -> None:
        if len(self.landmarks) != 21:
            raise ValueError(f"expected 21 landmarks, got {len(self.landmarks)}")
        if self.world_landmarks is not None and len(self.world_landmarks) != 21:
            raise ValueError("world_landmarks must contain 21 points")

    def mirrored_handedness(self) -> str:
        """Handedness after horizontally mirroring the image."""

        return {"Left": "Right", "Right": "Left"}.get(self.handedness, self.handedness)

    def swap_handedness(self) -> None:
        self.handedness = self.mirrored_handedness()
