"""Command line entry point for the hand gesture detector."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import __version__
from .canvas import PinchDragCanvas
from .detector import DetectorConfig, HandDetector
from .gestures import Gesture
from .render import render_frame, summary_line
from .tracker import HandTrackManager, TrackedHand

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"}
WINDOW_NAME = "Hand Gesture Detector"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hand-tracker",
        description=(
            "Detect hands, count fingers, recognise static gestures and track "
            "movement from a webcam, video file or image."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  hand-tracker                       # default webcam\n"
            "  hand-tracker 1                     # second camera\n"
            "  hand-tracker --camera /dev/video0  # choose a video device\n"
            "  hand-tracker clip.mp4 -o out.mp4   # annotate a video\n"
            "  hand-tracker --image hand.jpg      # annotate one image\n"
            "  hand-tracker --image hand.jpg --no-show -o result.jpg\n"
        ),
    )
    parser.add_argument(
        "source",
        nargs="?",
        default="0",
        help="camera index, /dev/videoN device, video path or image path (default: 0)",
    )
    parser.add_argument(
        "--camera",
        metavar="INDEX_OR_DEVICE",
        help="camera index or /dev/videoN path (overrides the positional source)",
    )
    parser.add_argument("--image", metavar="PATH", help="process a single image")
    parser.add_argument("--model", metavar="PATH", help="hand_landmarker.task location")
    parser.add_argument("--max-hands", type=int, default=2, help="maximum hands (default: 2)")
    parser.add_argument("--width", type=int, default=1280, help="requested camera width")
    parser.add_argument("--height", type=int, default=720, help="requested camera height")
    parser.add_argument("--fps", type=float, default=30.0, help="camera/output FPS")
    parser.add_argument("--min-detection-confidence", type=float, default=0.5)
    parser.add_argument("--min-presence-confidence", type=float, default=0.5)
    parser.add_argument("--min-tracking-confidence", type=float, default=0.5)
    parser.add_argument(
        "--smoothing",
        type=int,
        default=3,
        metavar="FRAMES",
        help="frames a gesture must persist before it is shown (default: 3)",
    )
    parser.add_argument("-o", "--output", metavar="PATH", help="save annotated video/image")
    parser.add_argument("--log", metavar="CSV", help="write gesture and swipe events to CSV")
    parser.add_argument("--no-show", action="store_true", help="do not open a preview window")
    mirror_group = parser.add_mutually_exclusive_group()
    mirror_group.add_argument("--mirror", dest="mirror", action="store_true", default=None)
    mirror_group.add_argument("--no-mirror", dest="mirror", action="store_false")
    parser.add_argument("--hide-landmarks", action="store_true", help="start with landmarks hidden")
    parser.add_argument("--hide-trails", action="store_true", help="start with trails hidden")
    parser.add_argument("--no-draw", action="store_true", help="disable pinch-drag drawing")
    parser.add_argument("--max-frames", type=int, help="stop after N frames (useful for testing)")
    parser.add_argument("--list-cameras", action="store_true", help="probe camera indices and exit")
    parser.add_argument("--quiet", action="store_true", help="suppress console progress messages")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


class EventLogger:
    """Write gesture changes and swipe events to a CSV file."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._handle)
        self._writer.writerow(
            ["time_s", "event", "track_id", "handedness", "gesture", "detail"]
        )
        self.rows = 0

    def log(
        self,
        now: float,
        event: str,
        tracked: TrackedHand | None = None,
        *,
        gesture: Gesture | str = "",
        detail: str = "",
    ) -> None:
        self._writer.writerow(
            [
                f"{now:.3f}",
                event,
                tracked.track_id if tracked else "",
                tracked.handedness if tracked else "",
                gesture.value if isinstance(gesture, Gesture) else gesture,
                detail,
            ]
        )
        self.rows += 1

    def close(self) -> None:
        self._handle.close()


def _source_kind(source: str, image_override: str | None) -> tuple[str, str | int]:
    """Return (kind, value) where kind is image, video or camera."""

    if image_override:
        return "image", image_override
    if source.startswith("/dev/video"):
        return "camera", source
    if source.lstrip("+-").isdigit():
        return "camera", int(source)
    path = Path(source)
    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return "image", str(path)
    if suffix in VIDEO_EXTENSIONS:
        return "video", str(path)
    if path.exists():
        return "video", str(path)
    raise FileNotFoundError(f"source not found or unsupported: {source}")


def _is_camera_source(source: str | int) -> bool:
    """True for camera indices and Linux video-device paths."""

    return isinstance(source, int) or (
        isinstance(source, str) and source.startswith("/dev/video")
    )


def _open_capture(source: str | int, args: argparse.Namespace) -> cv2.VideoCapture:
    camera = _is_camera_source(source)
    if camera and sys.platform.startswith("linux"):
        # Use the V4L2 backend explicitly. The default backend can fall back to
        # FFmpeg and open metadata nodes such as /dev/video1, which produces
        # confusing "Bad file descriptor" errors.
        capture = cv2.VideoCapture(source, cv2.CAP_V4L2)
    else:
        capture = cv2.VideoCapture(source)
    if camera:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        capture.set(cv2.CAP_PROP_FPS, args.fps)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not capture.isOpened():
        capture.release()
        if camera:
            raise RuntimeError(
                f"Could not open camera {source}. Check that it is connected and "
                "that your user has camera permission."
            )
        raise RuntimeError(f"Could not open video source: {source}")
    return capture


def _create_writer(path: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    fourcc = "MJPG" if suffix == ".avi" else "mp4v"
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*fourcc),
        max(fps, 1.0),
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(
            f"Could not create video writer for {path}. Try a .mp4 or .avi output path."
        )
    return writer


def _try_show(frame: np.ndarray) -> bool:
    """Show a frame, returning False when no GUI backend is available."""

    try:
        cv2.imshow(WINDOW_NAME, frame)
        return True
    except cv2.error:
        return False


def _save_snapshot(frame: np.ndarray) -> Path:
    directory = Path("snapshots")
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    path = directory / f"hand_{stamp}.jpg"
    cv2.imwrite(str(path), frame)
    return path


def _default_image_output(image_path: Path) -> Path:
    return Path("output") / f"{image_path.stem}_annotated.jpg"


def _process_events(
    logger: EventLogger | None,
    previous: dict[int, Gesture],
    tracked: list[TrackedHand],
    now: float,
) -> dict[int, Gesture]:
    if logger is None:
        return {item.track_id: item.gesture for item in tracked}

    current: dict[int, Gesture] = {}
    for item in tracked:
        current[item.track_id] = item.gesture
        if item.track_id not in previous:
            logger.log(now, "hand_detected", item, gesture=item.gesture)
        elif previous[item.track_id] != item.gesture:
            logger.log(
                now,
                "gesture_change",
                item,
                gesture=item.gesture,
                detail=f"{previous[item.track_id].value} -> {item.gesture.value}",
            )
        if item.motion.new_swipe and item.motion.last_swipe:
            logger.log(
                now,
                "swipe",
                item,
                gesture=item.gesture,
                detail=item.motion.last_swipe,
            )
    return current


def run_image(args: argparse.Namespace, image_path: Path, mirror: bool) -> int:
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise RuntimeError(f"Could not read image: {image_path}")
    height, width = frame.shape[:2]

    if mirror:
        frame = cv2.flip(frame, 1)

    det_config = DetectorConfig(
        model_path=args.model,
        video_mode=False,
        num_hands=args.max_hands,
        min_hand_detection_confidence=args.min_detection_confidence,
        min_hand_presence_confidence=args.min_presence_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )
    with HandDetector(det_config) as detector:
        hands = detector.detect_image(frame)

    if mirror:
        for hand in hands:
            hand.swap_handedness()

    tracker = HandTrackManager(smoothing_frames=1)
    tracked = tracker.update(hands, 0.0, width, height)
    canvas = PinchDragCanvas()
    if not args.no_draw:
        canvas.update(tracked, width, height)
    output = Path(args.output) if args.output else _default_image_output(image_path)

    render_frame(
        frame,
        tracked,
        fps=0.0,
        now=0.0,
        show_landmarks=not args.hide_landmarks,
        show_trails=not args.hide_trails,
        mirrored=mirror,
        canvas=canvas if not args.no_draw else None,
    )

    if args.output or args.no_show:
        output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output), frame):
            raise RuntimeError(f"Could not write image to {output}")
        if not args.quiet:
            print(f"Saved annotated image: {output}")

    logger = EventLogger(Path(args.log)) if args.log else None
    if logger is not None:
        for item in tracked:
            logger.log(0.0, "hand_detected", item, gesture=item.gesture)
        logger.close()
        if not args.quiet:
            print(f"Wrote event log: {args.log}")

    if not args.no_show:
        if _try_show(frame):
            if not args.quiet:
                print(summary_line(tracked, 0.0) or "No hands detected.")
                print("Press any key in the preview window to close it.")
            cv2.waitKey(0)
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(output), frame)
            print(
                "No GUI backend available; saved annotated image to "
                f"{output} instead.",
                file=sys.stderr,
            )
    cv2.destroyAllWindows()
    return 0


def run_stream(args: argparse.Namespace, source: str | int, kind: str, mirror: bool) -> int:
    capture = _open_capture(source, args)
    source_fps = args.fps
    if kind == "video":
        source_fps = capture.get(cv2.CAP_PROP_FPS) or args.fps
    start = time.perf_counter()

    det_config = DetectorConfig(
        model_path=args.model,
        video_mode=True,
        num_hands=args.max_hands,
        min_hand_detection_confidence=args.min_detection_confidence,
        min_hand_presence_confidence=args.min_presence_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )
    tracker = HandTrackManager(smoothing_frames=max(1, args.smoothing))
    canvas = PinchDragCanvas()
    logger = EventLogger(Path(args.log)) if args.log else None
    previous_gestures: dict[int, Gesture] = {}
    show = not args.no_show
    show_landmarks = not args.hide_landmarks
    show_trails = not args.hide_trails
    draw_enabled = not args.no_draw
    show_help = False
    recording = False
    writer: cv2.VideoWriter | None = None
    fps_ema = 0.0
    previous_wall = start
    frame_index = 0
    output_path = Path(args.output) if args.output else None
    swipe_count = 0
    gesture_changes = 0

    try:
        with HandDetector(det_config) as detector:
            if not args.quiet:
                print(f"Model: {detector.model_path}")
                print(
                    "Controls: Q/ESC quit | S snapshot | L landmarks | T trails | "
                    "M mirror | C clear draw | H help"
                )
                if draw_enabled:
                    print(
                        "Drawing: pinch thumb+index and drag; two pinched hands draw a "
                        "string. Swipe left to clear."
                    )
                if mirror and kind == "camera":
                    print("Mirror view is ON (selfie view).")
                if output_path:
                    print(f"Recording annotated output to: {output_path}")

            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                if mirror:
                    frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]

                if kind == "video":
                    now = frame_index / max(source_fps, 1.0)
                else:
                    now = time.perf_counter() - start
                timestamp_ms = round(now * 1000.0)

                hands = detector.detect_video(frame, timestamp_ms)
                if mirror:
                    for hand in hands:
                        hand.swap_handedness()

                tracked = tracker.update(hands, now, width, height)
                if draw_enabled:
                    canvas.update(tracked, width, height)
                    cleared = canvas.clear_on_swipe_left(tracked)
                    if cleared:
                        print(f"Cleared {cleared} drawing item(s) (swipe left).")

                wall = time.perf_counter()
                instant = 1.0 / max(wall - previous_wall, 1e-6)
                previous_wall = wall
                fps_ema = instant if fps_ema == 0.0 else fps_ema * 0.9 + instant * 0.1

                if output_path is not None and writer is None:
                    writer = _create_writer(output_path, source_fps, width, height)
                    recording = True

                render_frame(
                    frame,
                    tracked,
                    fps=fps_ema,
                    now=now,
                    show_landmarks=show_landmarks,
                    show_trails=show_trails,
                    mirrored=mirror,
                    recording=recording,
                    show_help=show_help,
                    canvas=canvas if draw_enabled else None,
                )

                if writer is not None:
                    writer.write(frame)

                if logger is not None:
                    before_rows = logger.rows
                    previous_gestures = _process_events(
                        logger, previous_gestures, tracked, now
                    )
                    gesture_changes += max(0, logger.rows - before_rows)
                    swipe_count += sum(1 for item in tracked if item.motion.new_swipe)

                if show:
                    if not _try_show(frame):
                        show = False
                        print(
                            "No GUI backend available; running headless. "
                            "Use --output to save the annotated video.",
                            file=sys.stderr,
                        )
                    else:
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), 27):
                            break
                        if key == ord("s"):
                            snapshot = _save_snapshot(frame)
                            print(f"Snapshot: {snapshot}")
                        elif key == ord("l"):
                            show_landmarks = not show_landmarks
                        elif key == ord("t"):
                            show_trails = not show_trails
                        elif key == ord("m"):
                            mirror = not mirror
                            print(f"Mirror view {'ON' if mirror else 'OFF'}")
                        elif key == ord("c"):
                            removed = canvas.clear()
                            print(f"Cleared {removed} drawing item(s).")
                        elif key == ord("h"):
                            show_help = not show_help

                frame_index += 1
                if args.max_frames and frame_index >= args.max_frames:
                    break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if logger is not None:
            logger.close()
        cv2.destroyAllWindows()

    if not args.quiet:
        print(
            f"Processed {frame_index} frame(s); {len(tracker.tracks)} active track(s), "
            f"{gesture_changes} gesture event(s), {swipe_count} swipe(s)."
        )
        if output_path and frame_index:
            print(f"Saved annotated video: {output_path}")
        if args.log:
            print(f"Wrote event log: {args.log}")
    return 0


def _probe_camera(index: int) -> tuple[bool, int, int]:
    """Return whether a camera index can deliver a frame, plus its size."""

    backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
    capture = cv2.VideoCapture(index, backend)
    if not capture.isOpened():
        capture.release()
        return False, 0, 0
    ok, frame = capture.read()
    height, width = frame.shape[:2] if ok else (0, 0)
    capture.release()
    return ok, width, height


def probe_cameras(limit: int = 8) -> list[tuple[int, int, int]]:
    """Return (index, width, height) for camera indices that produce a frame."""

    try:
        logger = cv2.utils.logging
        previous_level = logger.getLogLevel()
        logger.setLogLevel(logger.LOG_LEVEL_SILENT)
    except AttributeError:
        logger = None
        previous_level = None

    try:
        found = []
        for index in range(limit):
            ok, width, height = _probe_camera(index)
            if ok:
                found.append((index, width, height))
        return found
    finally:
        if logger is not None and previous_level is not None:
            logger.setLogLevel(previous_level)


def _camera_name(index: int) -> str:
    """Return the Linux device name for a camera index, when available."""

    name_path = Path(f"/sys/class/video4linux/video{index}/name")
    try:
        return name_path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def list_cameras(limit: int = 8) -> int:
    found = probe_cameras(limit)
    if found:
        linux = sys.platform.startswith("linux")
        entries = []
        for index, width, height in found:
            name = _camera_name(index) if linux else ""
            if linux:
                details = f"{index} (/dev/video{index}, {width}x{height})"
            else:
                details = f"{index} ({width}x{height})"
            if name:
                details += f" - {name}"
            entries.append(details)
        print("Available cameras: " + ", ".join(entries))
    else:
        print(f"No cameras found (tried indices 0-{limit - 1}).")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_cameras:
        return list_cameras()

    if args.camera is not None and not args.image:
        args.source = args.camera

    if args.max_hands < 1:
        parser.error("--max-hands must be at least 1")
    if args.max_hands > 4:
        parser.error("--max-hands must be at most 4")
    if args.smoothing < 1:
        parser.error("--smoothing must be at least 1")

    try:
        kind, source = _source_kind(args.source, args.image)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if kind == "image":
        image_path = Path(str(source))
        if not image_path.exists():
            print(f"error: image not found: {image_path}", file=sys.stderr)
            return 2
        mirror = bool(args.mirror)
        try:
            return run_image(args, image_path, mirror)
        except (RuntimeError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

    is_camera = kind == "camera"
    mirror = args.mirror if args.mirror is not None else is_camera
    if kind == "video" and not Path(str(source)).exists():
        print(f"error: video not found: {source}", file=sys.stderr)
        return 2

    try:
        return run_stream(args, source, kind, mirror)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
