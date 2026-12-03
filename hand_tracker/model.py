"""Download and locate the MediaPipe hand landmark model."""

from __future__ import annotations

import os
import sys
import time
import urllib.request
from pathlib import Path

MODEL_FILENAME = "hand_landmarker.task"
_MODEL_BASE = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16"
)
MODEL_URLS = (
    f"{_MODEL_BASE}/1/hand_landmarker.task",
    f"{_MODEL_BASE}/latest/hand_landmarker.task",
)
MIN_MODEL_BYTES = 1_000_000


def default_model_path() -> Path:
    """Return the first sensible model location.

    Order: ``HAND_LANDMARKER_MODEL`` env var, project ``models/`` directory,
    current working directory ``models/``, then the user cache.
    """

    env_path = os.environ.get("HAND_LANDMARKER_MODEL")
    if env_path:
        return Path(env_path).expanduser()

    package_path = Path(__file__).resolve().parent.parent / "models" / MODEL_FILENAME
    cwd_path = Path.cwd() / "models" / MODEL_FILENAME
    cache_path = Path.home() / ".cache" / "hand-gesture-detector" / MODEL_FILENAME

    if package_path.exists():
        return package_path
    if cwd_path.exists():
        return cwd_path
    # Prefer keeping a downloaded model with the project when possible.
    try:
        package_path.parent.mkdir(parents=True, exist_ok=True)
        return package_path
    except OSError:
        return cache_path


def _download(url: str, destination: Path, timeout: float = 60.0) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "hand-gesture-detector/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        total = int(response.headers.get("Content-Length") or 0)
        part_path = destination.with_suffix(destination.suffix + ".part")
        downloaded = 0
        started = time.monotonic()
        last_report = -1.0
        try:
            with part_path.open("wb") as handle:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        percent = downloaded * 100 / total
                        if percent - last_report >= 10 or downloaded == total:
                            elapsed = max(time.monotonic() - started, 1e-6)
                            print(
                                f"\r  model download {percent:5.1f}% "
                                f"({downloaded / 1e6:5.1f}/{total / 1e6:.1f} MB, "
                                f"{downloaded / 1e6 / elapsed:.1f} MB/s)",
                                end="",
                                file=sys.stderr,
                                flush=True,
                            )
                            last_report = percent
            print(file=sys.stderr)
            if downloaded < MIN_MODEL_BYTES:
                raise RuntimeError("downloaded model is unexpectedly small")
            part_path.replace(destination)
        finally:
            if part_path.exists():
                part_path.unlink(missing_ok=True)


def ensure_model(path: str | Path | None = None, *, quiet: bool = False) -> Path:
    """Return a usable model path, downloading it if necessary."""

    destination = Path(path).expanduser() if path else default_model_path()
    if destination.exists() and destination.stat().st_size >= MIN_MODEL_BYTES:
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    if not quiet:
        print(f"Hand landmark model not found at {destination}; downloading...", file=sys.stderr)

    errors: list[str] = []
    for url in MODEL_URLS:
        try:
            _download(url, destination)
            if not quiet:
                print(f"Model saved to {destination}", file=sys.stderr)
            return destination
        except Exception as exc:  # noqa: BLE001 - report all mirror failures
            errors.append(f"{url}: {exc}")

    details = "\n  ".join(errors)
    raise RuntimeError(
        "Could not download the hand landmark model.\n"
        f"  {details}\n"
        "Download hand_landmarker.task manually from:\n"
        f"  {MODEL_URLS[0]}\n"
        "then pass its location with --model /path/to/hand_landmarker.task."
    )
