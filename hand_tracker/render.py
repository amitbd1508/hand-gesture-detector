"""OpenCV overlay rendering: landmarks, trails, motion and HUD."""

from __future__ import annotations

import itertools

import cv2
import numpy as np

from .canvas import PinchDragCanvas
from .geometry import FINGER_TIPS, Landmark
from .gestures import HandAnalysis
from .motion import HandMotion
from .tracker import TrackedHand

# BGR colours per handedness.
HAND_COLORS = {
    "Left": (255, 205, 0),
    "Right": (255, 0, 230),
    "Unknown": (0, 210, 120),
}
WHITE = (245, 245, 245)
MUTED = (165, 165, 165)
PANEL = (22, 24, 30)
ACCENT = (0, 220, 255)
SWIPE_COLOR = (0, 165, 255)
RECORD_COLOR = (40, 40, 235)
DRAW_COLOR = (80, 255, 255)

CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
)

_FINGER_ORDER = ("thumb", "index", "middle", "ring", "pinky")
_FINGER_LABELS = ("T", "I", "M", "R", "P")


def _scale(frame: np.ndarray) -> float:
    height, width = frame.shape[:2]
    return max(0.8, min(width, height) / 720.0)


def _px(point: Landmark, width: int, height: int) -> tuple[int, int]:
    return round(point.x * width), round(point.y * height)


def _color_for(handedness: str) -> tuple[int, int, int]:
    return HAND_COLORS.get(handedness, HAND_COLORS["Unknown"])


def _panel(
    frame: np.ndarray,
    top_left: tuple[int, int],
    bottom_right: tuple[int, int],
    color: tuple[int, int, int] = PANEL,
    alpha: float = 0.68,
    border: tuple[int, int, int] | None = None,
) -> None:
    overlay = frame.copy()
    cv2.rectangle(overlay, top_left, bottom_right, color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)
    if border is not None:
        cv2.rectangle(frame, top_left, bottom_right, border, 1, cv2.LINE_AA)


def _text(
    frame: np.ndarray,
    text: str,
    position: tuple[int, int],
    scale: float,
    color: tuple[int, int, int] = WHITE,
    thickness: int = 1,
) -> None:
    cv2.putText(
        frame,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_trails(frame: np.ndarray, tracked: list[TrackedHand]) -> None:
    """Draw fading palm trails and short trails for moving fingertips."""

    if not tracked:
        return

    layer = frame.copy()
    thickness = max(2, round(2 * _scale(frame)))
    for item in tracked:
        color = _color_for(item.handedness)
        points = item.motion.trail
        for index in range(1, len(points)):
            fade = index / len(points)
            tint = tuple(int(channel * fade) for channel in color)
            cv2.line(
                layer,
                (int(points[index - 1].x), int(points[index - 1].y)),
                (int(points[index].x), int(points[index].y)),
                tint,
                thickness,
                cv2.LINE_AA,
            )

        for finger in item.motion.active_fingers:
            finger_points = item.motion.fingertip_paths.get(finger)
            if not finger_points:
                continue
            recent = list(finger_points)[-14:]
            for index in range(1, len(recent)):
                fade = index / len(recent)
                tint = tuple(min(255, int(channel * (0.35 + 0.65 * fade))) for channel in color)
                cv2.line(
                    layer,
                    (int(recent[index - 1][0]), int(recent[index - 1][1])),
                    (int(recent[index][0]), int(recent[index][1])),
                    tint,
                    max(1, thickness - 1),
                    cv2.LINE_AA,
                )

    cv2.addWeighted(layer, 0.88, frame, 0.12, 0, frame)


def draw_landmarks(frame: np.ndarray, tracked: list[TrackedHand]) -> None:
    height, width = frame.shape[:2]
    scale = _scale(frame)
    for item in tracked:
        color = _color_for(item.handedness)
        points = [_px(point, width, height) for point in item.hand.landmarks]

        for start, end in CONNECTIONS:
            cv2.line(frame, points[start], points[end], color, max(1, int(2 * scale)), cv2.LINE_AA)

        for index, point in enumerate(points):
            radius = max(3, int(4 * scale))
            if index in FINGER_TIPS.values():
                radius = max(5, int(6 * scale))
            cv2.circle(frame, point, radius, WHITE, -1, cv2.LINE_AA)
            cv2.circle(frame, point, radius, color, max(1, int(scale)), cv2.LINE_AA)

        _draw_hand_label(frame, item, points[0], color, scale)


def _draw_hand_label(
    frame: np.ndarray,
    item: TrackedHand,
    wrist: tuple[int, int],
    color: tuple[int, int, int],
    scale: float,
) -> None:
    text = f"{item.handedness.upper()}  {item.analysis.finger_count}"
    font_scale = 0.52 * scale
    thickness = max(1, round(scale))
    (text_width, text_height), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    _height, width = frame.shape[:2]
    margin = int(10 * scale)
    x = wrist[0] + margin
    if x + text_width + margin * 2 > width:
        x = wrist[0] - text_width - margin * 2
    x = max(4, min(x, width - text_width - margin * 2 - 4))
    y = wrist[1] - margin
    if y - text_height - margin < 0:
        y = wrist[1] + text_height + margin * 2

    _panel(
        frame,
        (x, y - text_height - margin),
        (x + text_width + margin * 2, y + baseline + margin),
        color=(15, 18, 24),
        alpha=0.72,
        border=color,
    )
    _text(
        frame,
        text,
        (x + margin, y),
        font_scale,
        color,
        thickness,
    )


def draw_motion(frame: np.ndarray, tracked: list[TrackedHand]) -> None:
    """Draw a velocity arrow from each moving palm."""

    scale = _scale(frame)
    for item in tracked:
        motion = item.motion
        if not motion.moving or motion.speed < 1.0:
            continue

        origin = (int(motion.position.x), int(motion.position.y))
        length = min(95.0 * scale, max(24.0 * scale, motion.speed * 0.07))
        vx, vy = motion.velocity
        norm = max((vx * vx + vy * vy) ** 0.5, 1e-6)
        tip = (
            int(origin[0] + vx / norm * length),
            int(origin[1] + vy / norm * length),
        )
        color = _color_for(item.handedness)
        cv2.arrowedLine(
            frame,
            origin,
            tip,
            color,
            max(2, int(3 * scale)),
            cv2.LINE_AA,
            tipLength=0.28,
        )


def _draw_finger_dots(
    frame: np.ndarray,
    x: int,
    y: int,
    analysis: HandAnalysis,
    color: tuple[int, int, int],
    scale: float,
) -> None:
    radius = max(5, int(7 * scale))
    spacing = int(26 * scale)
    states = analysis.fingers.as_tuple()
    for index, (label, is_up) in enumerate(zip(_FINGER_LABELS, states)):
        center = (x + index * spacing, y)
        if is_up:
            cv2.circle(frame, center, radius, color, -1, cv2.LINE_AA)
            text_color = (18, 18, 18)
        else:
            cv2.circle(frame, center, radius, MUTED, 1, cv2.LINE_AA)
            text_color = MUTED
        (text_width, text_height), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.38 * scale, max(1, int(scale))
        )
        _text(
            frame,
            label,
            (center[0] - text_width // 2, center[1] + text_height // 2),
            0.38 * scale,
            text_color,
        )


def _draw_hand_card(
    frame: np.ndarray,
    item: TrackedHand,
    top_left: tuple[int, int],
    width: int,
    height: int,
    scale: float,
) -> None:
    x, y = top_left
    color = _color_for(item.handedness)
    _panel(
        frame,
        (x, y),
        (x + width, y + height),
        color=(14, 17, 23),
        alpha=0.72,
        border=(55, 60, 70),
    )
    cv2.rectangle(frame, (x, y), (x + max(3, int(4 * scale)), y + height), color, -1)

    pad = int(14 * scale)
    title_scale = 0.55 * scale
    _text(
        frame,
        f"#{item.track_id}  {item.handedness.upper()}  |  {item.gesture.value.upper()}",
        (x + pad, y + int(24 * scale)),
        title_scale,
        color,
        max(1, round(scale)),
    )

    _text(
        frame,
        f"Fingers {item.analysis.finger_count}/5",
        (x + pad, y + int(50 * scale)),
        0.47 * scale,
        WHITE,
    )
    _draw_finger_dots(
        frame,
        x + width - int(156 * scale),
        y + int(43 * scale),
        item.analysis,
        color,
        scale,
    )

    motion = item.motion
    if motion.moving:
        line = f"Speed {motion.speed:4.0f} px/s  {motion.direction.upper()}"
        speed_color = ACCENT
    else:
        line = "Speed    0 px/s  STILL"
        speed_color = MUTED
    _text(frame, line, (x + pad, y + int(75 * scale)), 0.44 * scale, speed_color)

    if motion.active_fingers:
        names = " + ".join(motion.active_fingers)
        _text(
            frame,
            f"moving: {names}",
            (x + pad, y + int(93 * scale)),
            0.40 * scale,
            color,
        )


def draw_hud(
    frame: np.ndarray,
    tracked: list[TrackedHand],
    *,
    fps: float,
    now: float,
    mirrored: bool,
    recording: bool = False,
    canvas: PinchDragCanvas | None = None,
) -> None:
    height, width = frame.shape[:2]
    scale = _scale(frame)

    title = "HAND GESTURE DETECTOR"
    subtitle = f"FPS {fps:5.1f}   hands {len(tracked)}   mirror {'ON' if mirrored else 'OFF'}"
    font_scale = 0.62 * scale
    thickness = max(1, round(1.4 * scale))
    (title_width, _title_height), _ = cv2.getTextSize(
        title, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    panel_width = max(title_width + int(28 * scale), int(300 * scale))
    panel_height = int(58 * scale)
    _panel(
        frame,
        (int(12 * scale), int(12 * scale)),
        (int(12 * scale) + panel_width, int(12 * scale) + panel_height),
        alpha=0.70,
    )
    _text(
        frame,
        title,
        (int(24 * scale), int(36 * scale)),
        font_scale,
        WHITE,
        thickness,
    )
    _text(
        frame,
        subtitle,
        (int(24 * scale), int(57 * scale)),
        0.44 * scale,
        ACCENT,
    )

    card_width = int(420 * scale)
    card_height = int(104 * scale)
    top = int(80 * scale)
    for index, item in enumerate(tracked[:4]):
        _draw_hand_card(
            frame,
            item,
            (int(12 * scale), top + index * (card_height + int(8 * scale))),
            card_width,
            card_height,
            scale,
        )

    if not tracked:
        message = "No hands detected - show your palm to the camera"
        (text_width, text_height), _ = cv2.getTextSize(
            message, cv2.FONT_HERSHEY_SIMPLEX, 0.62 * scale, 2
        )
        center = (width // 2 - text_width // 2, height // 2)
        _panel(
            frame,
            (center[0] - 18, center[1] - text_height - 14),
            (center[0] + text_width + 18, center[1] + 14),
            alpha=0.65,
        )
        _text(frame, message, center, 0.62 * scale, WHITE, max(1, round(scale)))

    if recording:
        dot = (width - int(34 * scale), int(30 * scale))
        cv2.circle(frame, dot, max(5, int(7 * scale)), RECORD_COLOR, -1, cv2.LINE_AA)
        _text(
            frame,
            "REC",
            (dot[0] - int(58 * scale), dot[1] + int(6 * scale)),
            0.52 * scale,
            RECORD_COLOR,
            max(1, round(scale)),
        )

    _draw_swipe_banner(frame, tracked, now, scale, canvas)
    _draw_drawing_status(frame, canvas, scale)
    _draw_help_bar(frame, scale)


def _draw_drawing_status(
    frame: np.ndarray, canvas: PinchDragCanvas | None, scale: float
) -> None:
    if canvas is None:
        return
    active = len(canvas.active_strokes)
    strokes = len(canvas.strokes)
    pinched = len(canvas.pinched_ids)
    if active == 0 and strokes == 0 and pinched == 0:
        return

    if active:
        label = "DRAWING: STRING" if pinched >= 2 else "DRAWING: PINCH"
        color = DRAW_COLOR
    elif pinched:
        label = "PINCH READY"
        color = ACCENT
    else:
        label = "DRAW CANVAS"
        color = MUTED

    text = f"{label}  strokes {strokes}  pinched {pinched}"
    font_scale = 0.45 * scale
    thickness = max(1, round(scale))
    (text_width, text_height), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    _height, width = frame.shape[:2]
    x = width - text_width - int(28 * scale)
    y = int(36 * scale)
    _panel(
        frame,
        (x - int(10 * scale), y - text_height - int(10 * scale)),
        (x + text_width + int(10 * scale), y + baseline + int(10 * scale)),
        color=(14, 17, 23),
        alpha=0.72,
        border=color,
    )
    _text(frame, text, (x, y), font_scale, color, thickness)


def _draw_swipe_banner(
    frame: np.ndarray,
    tracked: list[TrackedHand],
    now: float,
    scale: float,
    canvas: PinchDragCanvas | None = None,
) -> None:
    visible = [item for item in tracked if item.motion.swipe_visible(now)]
    if not visible:
        return
    item = max(visible, key=lambda entry: entry.motion.swipe_until)
    swipe = item.motion.last_swipe
    if not swipe:
        return

    text = f"SWIPE {swipe.upper()}"
    if swipe == "left" and canvas is not None:
        text += "  -  CLEAR DRAWING"
    font_scale = 1.05 * scale
    thickness = max(2, round(2.2 * scale))
    (text_width, text_height), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    height, width = frame.shape[:2]
    x = width // 2 - text_width // 2
    y = height - int(64 * scale)
    _panel(
        frame,
        (x - int(20 * scale), y - text_height - int(38 * scale)),
        (x + text_width + int(20 * scale), y + baseline + int(14 * scale)),
        color=(20, 24, 30),
        alpha=0.78,
        border=SWIPE_COLOR,
    )
    _text(frame, text, (x, y), font_scale, SWIPE_COLOR, thickness)
    _text(
        frame,
        f"hand #{item.track_id}",
        (x, y - text_height - int(14 * scale)),
        0.45 * scale,
        MUTED,
    )


def _draw_help_bar(frame: np.ndarray, scale: float) -> None:
    height, width = frame.shape[:2]
    bar_height = int(30 * scale)
    _panel(
        frame,
        (0, height - bar_height),
        (width, height),
        color=(14, 17, 23),
        alpha=0.72,
    )
    help_text = (
        "Q/ESC quit  S snapshot  L landmarks  T trails  M mirror  C clear draw  H help"
    )
    _text(
        frame,
        help_text,
        (int(12 * scale), height - int(10 * scale)),
        0.45 * scale,
        MUTED,
    )


def draw_help_overlay(frame: np.ndarray) -> None:
    height, width = frame.shape[:2]
    scale = _scale(frame)
    lines = [
        ("KEYBOARD", ACCENT),
        ("Q / Esc      Quit", WHITE),
        ("S            Save a snapshot", WHITE),
        ("L            Toggle landmarks", WHITE),
        ("T            Toggle motion trails", WHITE),
        ("M            Toggle mirror view", WHITE),
        ("C            Clear drawn strings", WHITE),
        ("H            Close this help", WHITE),
        ("", WHITE),
        ("GESTURES", ACCENT),
        ("Open Palm, Fist, Pointing, Peace, Three, Four", WHITE),
        ("OK, Rock, Call Me, Gun, Thumbs Up, Thumbs Down", WHITE),
        ("", WHITE),
        ("DRAWING", ACCENT),
        ("Pinch thumb+index and drag one hand to draw a line.", WHITE),
        ("Pinch with two hands to draw a string between them.", WHITE),
        ("Swipe left to clear all drawn strings.", WHITE),
        ("", WHITE),
        ("MOVEMENT", ACCENT),
        ("Palm speed and direction are shown per hand.", WHITE),
        ("Fast horizontal/vertical motion triggers SWIPE.", WHITE),
    ]
    font_scale = 0.52 * scale
    line_height = int(21 * scale)
    panel_width = int(520 * scale)
    panel_height = line_height * len(lines) + int(28 * scale)
    x = (width - panel_width) // 2
    y = (height - panel_height) // 2
    _panel(
        frame,
        (x, y),
        (x + panel_width, y + panel_height),
        color=(12, 15, 21),
        alpha=0.86,
        border=(80, 85, 95),
    )
    for index, (line, color) in enumerate(lines):
        _text(
            frame,
            line,
            (x + int(22 * scale), y + int(28 * scale) + index * line_height),
            font_scale,
            color,
        )


def draw_canvas(frame: np.ndarray, canvas: PinchDragCanvas | None) -> None:
    """Draw completed and active pinch-drag strokes."""

    if canvas is None:
        return
    if not canvas.strokes and not canvas.active_strokes:
        return

    layer = frame.copy()
    scale = _scale(frame)
    thickness = max(3, round(4 * scale))

    for stroke in canvas.strokes:
        _draw_polyline(layer, stroke.points, stroke.color, thickness)

    for stroke in canvas.active_strokes.values():
        _draw_polyline(layer, stroke.points, stroke.color, thickness)
        if stroke.points:
            tip = stroke.points[-1]
            cv2.circle(layer, tip, max(5, round(7 * scale)), stroke.color, -1, cv2.LINE_AA)
            cv2.circle(layer, tip, max(5, round(7 * scale)), WHITE, 1, cv2.LINE_AA)

    cv2.addWeighted(layer, 0.92, frame, 0.08, 0, frame)


def _draw_polyline(
    frame: np.ndarray,
    points: list[tuple[int, int]],
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    if len(points) < 2:
        return
    for start, end in itertools.pairwise(points):
        cv2.line(frame, start, end, color, thickness, cv2.LINE_AA)


def render_frame(
    frame: np.ndarray,
    tracked: list[TrackedHand],
    *,
    fps: float,
    now: float,
    show_landmarks: bool = True,
    show_trails: bool = True,
    mirrored: bool = False,
    recording: bool = False,
    show_help: bool = False,
    canvas: PinchDragCanvas | None = None,
) -> np.ndarray:
    """Draw the complete overlay and return the same frame."""

    draw_canvas(frame, canvas)
    if show_trails:
        draw_trails(frame, tracked)
    if show_landmarks:
        draw_landmarks(frame, tracked)
    draw_motion(frame, tracked)
    draw_hud(
        frame,
        tracked,
        fps=fps,
        now=now,
        mirrored=mirrored,
        recording=recording,
        canvas=canvas,
    )
    if show_help:
        draw_help_overlay(frame)
    return frame


def summary_line(tracked: list[TrackedHand], now: float) -> str:
    """Compact one-line summary useful for logs or tests."""

    parts = []
    for item in tracked:
        motion: HandMotion = item.motion
        state = "moving" if motion.moving else "still"
        parts.append(
            f"#{item.track_id} {item.handedness} {item.gesture.value} "
            f"{item.analysis.finger_count}f {motion.speed:.0f}px/s {state}"
        )
    return " | ".join(parts)


__all__ = [
    "draw_canvas",
    "draw_hud",
    "draw_landmarks",
    "draw_motion",
    "draw_trails",
    "render_frame",
    "summary_line",
]
