#!/usr/bin/env bash
# Run Hand Gesture Detector on a Raspberry Pi with the connected camera.
#
# Usage:
#   ./run_pi.sh                          # camera 0, 640x480 @ 30 fps, preview
#   ./run_pi.sh --no-show -o out.mp4     # headless, save annotated video
#   ./run_pi.sh --no-draw                # disable pinch-to-draw
#   CAMERA=1 ./run_pi.sh                 # use a different camera index
#   WIDTH=1280 HEIGHT=720 ./run_pi.sh    # change capture resolution
#
# Every argument is forwarded to main.py. If the first argument is not an
# option, it is used as the source (camera index, video path or image path).

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"
CAMERA="${CAMERA:-0}"
WIDTH="${WIDTH:-640}"
HEIGHT="${HEIGHT:-480}"
FPS="${FPS:-30}"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    echo "Creating virtual environment in $VENV_DIR ..."
    "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

PY="$VENV_DIR/bin/python"

if ! "$PY" -c 'import cv2, mediapipe, numpy' >/dev/null 2>&1; then
    echo "Installing project dependencies ..."
    "$PY" -m pip install --upgrade pip
    "$PY" -m pip install -e .
fi

if [[ "$CAMERA" =~ ^[0-9]+$ ]]; then
    DEVICE="/dev/video${CAMERA}"
    if [[ ! -e "$DEVICE" ]]; then
        echo "warning: $DEVICE not found. Check the camera connection or set CAMERA=1." >&2
    elif [[ ! -r "$DEVICE" ]]; then
        echo "warning: $DEVICE is not readable by $USER." >&2
        echo "         Add yourself to the video group: sudo usermod -aG video $USER" >&2
        echo "         Then log out and back in." >&2
    fi
fi

ARGS=("$@")
if [[ ${#ARGS[@]} -eq 0 || "${ARGS[0]}" == -* ]]; then
    # No explicit source: use the configured camera index.
    ARGS=("$CAMERA" "${ARGS[@]}")
fi

if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
    echo "No graphical display detected; adding --no-show." >&2
    ARGS+=(--no-show)
fi

echo "Starting hand-tracker on camera $CAMERA (${WIDTH}x${HEIGHT} @ ${FPS} fps)"
echo "Pinch thumb+index and drag to draw. Press C to clear. Press Q or Esc to quit."
exec "$PY" main.py --width "$WIDTH" --height "$HEIGHT" --fps "$FPS" "${ARGS[@]}"
