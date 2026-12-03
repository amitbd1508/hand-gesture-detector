"""Thin wrapper around the MediaPipe Tasks hand landmarker."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import Landmark
from .model import ensure_model
from .models import Hand

# Keep TensorFlow Lite quiet unless the user explicitly changes these.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


@dataclass(slots=True)
class DetectorConfig:
    model_path: str | Path | None = None
    video_mode: bool = True
    num_hands: int = 2
    min_hand_detection_confidence: float = 0.5
    min_hand_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


class HandDetector:
    """Detect up to ``num_hands`` hands and return 21 landmarks per hand."""

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig()
        self._model_path = ensure_model(self.config.model_path)

        from mediapipe.tasks.python.core.base_options import BaseOptions
        from mediapipe.tasks.python.vision import (
            HandLandmarker,
            HandLandmarkerOptions,
            RunningMode,
        )
        from mediapipe.tasks.python.vision.core.image import Image, ImageFormat

        self._Image = Image
        self._ImageFormat = ImageFormat
        self._last_timestamp_ms = -1

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self._model_path)),
            running_mode=RunningMode.VIDEO if self.config.video_mode else RunningMode.IMAGE,
            num_hands=max(1, self.config.num_hands),
            min_hand_detection_confidence=self.config.min_hand_detection_confidence,
            min_hand_presence_confidence=self.config.min_hand_presence_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )
        self._landmarker = HandLandmarker.create_from_options(options)

    @property
    def model_path(self) -> Path:
        return self._model_path

    def detect_image(self, bgr_frame: np.ndarray) -> list[Hand]:
        """Detect hands in a single BGR image."""

        if bgr_frame.ndim != 3 or bgr_frame.shape[2] != 3:
            raise ValueError("expected a BGR image with shape (height, width, 3)")
        rgb = np.ascontiguousarray(bgr_frame[:, :, ::-1])
        image = self._Image(image_format=self._ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(image)
        return self._convert(result)

    def detect_video(self, bgr_frame: np.ndarray, timestamp_ms: int) -> list[Hand]:
        """Detect hands in a video frame using a monotonically increasing clock."""

        if bgr_frame.ndim != 3 or bgr_frame.shape[2] != 3:
            raise ValueError("expected a BGR image with shape (height, width, 3)")
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        rgb = np.ascontiguousarray(bgr_frame[:, :, ::-1])
        image = self._Image(image_format=self._ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        return self._convert(result)

    def detect(self, bgr_frame: np.ndarray, timestamp_ms: int = 0) -> list[Hand]:
        if self.config.video_mode:
            return self.detect_video(bgr_frame, timestamp_ms)
        return self.detect_image(bgr_frame)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> HandDetector:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    @staticmethod
    def _convert(result) -> list[Hand]:
        hands: list[Hand] = []
        for index, landmarks in enumerate(result.hand_landmarks):
            handedness = "Unknown"
            score = 1.0
            if index < len(result.handedness) and result.handedness[index]:
                category = result.handedness[index][0]
                handedness = category.category_name or "Unknown"
                score = float(category.score)

            world = None
            if index < len(result.hand_world_landmarks):
                world = [
                    Landmark(x=point.x, y=point.y, z=point.z)
                    for point in result.hand_world_landmarks[index]
                ]

            hands.append(
                Hand(
                    landmarks=[
                        Landmark(x=point.x, y=point.y, z=point.z)
                        for point in landmarks
                    ],
                    handedness=handedness,
                    score=score,
                    world_landmarks=world,
                )
            )
        return hands
