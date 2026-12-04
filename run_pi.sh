#!/usr/bin/env bash
# Run Hand Gesture Detector on a Raspberry Pi with a connected camera.
#
# Usage:
#   ./run_pi.sh                          # detect cameras and ask which to use
#   ./run_pi.sh --list-cameras           # show available camera devices
#   ./run_pi.sh --camera /dev/video0     # choose a video device explicitly
#   ./run_pi.sh --camera 0               # choose by camera index
#   ./run_pi.sh --no-show -o out.mp4     # chosen/default camera, headless
#   ./run_pi.sh 1 --no-show              # use camera 1 explicitly
#   ./run_pi.sh --no-draw                # disable pinch-to-draw
#   CAMERA=1 ./run_pi.sh                 # skip the prompt, use camera 1
#   WIDTH=1280 HEIGHT=720 ./run_pi.sh    # change capture resolution
#
# Arguments are forwarded to main.py. If no camera index, video path or image
# path is present, the script detects available cameras and asks which one to
# use. The camera probe uses the V4L2 backend and suppresses OpenCV probing
# noise, so metadata nodes such as /dev/video1 are skipped.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"
WIDTH="${WIDTH:-640}"
HEIGHT="${HEIGHT:-480}"
FPS="${FPS:-30}"

# --- environment -----------------------------------------------------------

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

# --- camera discovery ------------------------------------------------------

probe_cameras() {
    "$PY" - <<'PY'
import sys

import cv2

try:
    logger = cv2.utils.logging
    previous = logger.getLogLevel()
    logger.setLogLevel(logger.LOG_LEVEL_SILENT)
except AttributeError:
    logger = previous = None

backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
try:
    for index in range(8):
        capture = cv2.VideoCapture(index, backend)
        if capture.isOpened():
            ok, frame = capture.read()
            if ok:
                height, width = frame.shape[:2]
                print(f"{index}\t{width}x{height}")
        capture.release()
finally:
    if logger is not None and previous is not None:
        logger.setLogLevel(previous)
PY
}

camera_name() {
    local device="$1"
    local index="${device##*/video}"
    local sys_name="/sys/class/video4linux/video${index}/name"
    if [[ -r "$sys_name" ]]; then
        tr -d '\n' < "$sys_name"
        return
    fi
    if command -v v4l2-ctl >/dev/null 2>&1; then
        v4l2-ctl -d "$device" --info 2>/dev/null \
            | sed -n 's/^[[:space:]]*Card type[[:space:]]*:[[:space:]]*//p' \
            | head -n 1 || true
    fi
}

list_camera_choices() {
    local index size name
    while IFS=$'\t' read -r index size; do
        [[ -z "$index" ]] && continue
        name="$(camera_name "/dev/video${index}")" || name=""
        printf '  %s) /dev/video%s  %s' "$index" "$index" "$size"
        if [[ -n "$name" ]]; then
            printf '  - %s' "$name"
        fi
        printf '\n'
    done
}

choose_camera() {
    local list
    list="$(probe_cameras || true)"
    if [[ -z "$list" ]]; then
        echo "warning: no camera could deliver a frame; trying camera 0." >&2
        echo "0"
        return
    fi

    local -a indices=()
    local index size
    while IFS=$'\t' read -r index size; do
        [[ -z "$index" ]] && continue
        indices+=("$index")
    done <<< "$list"

    echo "Available cameras:" >&2
    list_camera_choices <<< "$list" >&2

    local choice
    while true; do
        read -r -p "Select camera [${indices[0]}]: " choice
        choice="${choice:-${indices[0]}}"
        for index in "${indices[@]}"; do
            if [[ "$choice" == "$index" ]]; then
                echo "$choice"
                return
            fi
        done
        echo "Invalid choice: $choice" >&2
    done
}

first_camera() {
    local list
    list="$(probe_cameras || true)"
    if [[ -n "$list" ]]; then
        list="${list%%$'\n'*}"
        echo "${list%%$'\t'*}"
    else
        echo "0"
    fi
}

# --- decide which source to run -------------------------------------------

needs_camera=1
has_source=0
source_value=""
skip_next=0
show_banner=1

for arg in "$@"; do
    if [[ $skip_next -eq 1 ]]; then
        skip_next=0
        continue
    fi
    case "$arg" in
        -h|--help|--version|--list-cameras)
            needs_camera=0
            show_banner=0
            ;;
        --image)
            needs_camera=0
            skip_next=1
            ;;
        --image=*)
            needs_camera=0
            ;;
        --camera)
            needs_camera=0
            skip_next=1
            ;;
        --camera=*)
            needs_camera=0
            ;;
        -o|--output|--log|--model|--width|--height|--fps|--max-hands|--max-frames|--smoothing|--min-detection-confidence|--min-presence-confidence|--min-tracking-confidence)
            skip_next=1
            ;;
        -*)
            ;;
        *)
            has_source=1
            source_value="$arg"
            ;;
    esac
done

args=("$@")
if [[ $needs_camera -eq 0 ]]; then
    # --help, --version, --list-cameras or --image: forward as-is.
    :
elif [[ $has_source -eq 1 ]]; then
    # The user supplied a camera index or a media file.
    :
elif [[ -n "${CAMERA:-}" ]]; then
    args=("$CAMERA" "${args[@]}")
    source_value="$CAMERA"
    echo "Using camera $CAMERA (from CAMERA)."
elif [[ -t 0 ]]; then
    source_value="$(choose_camera)"
    args=("$source_value" "${args[@]}")
else
    source_value="$(first_camera)"
    args=("$source_value" "${args[@]}")
    echo "Using camera $source_value (auto-detected)."
fi

# --- launch ----------------------------------------------------------------

if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
    echo "No graphical display detected; adding --no-show." >&2
    args+=(--no-show)
fi

if [[ $show_banner -eq 1 ]]; then
    if [[ $needs_camera -eq 1 && -n "$source_value" && "$source_value" =~ ^[0-9]+$ ]]; then
        echo "Starting hand-tracker on camera $source_value (${WIDTH}x${HEIGHT} @ ${FPS} fps)"
        echo "Pinch thumb+index and drag to draw. Press C to clear. Press Q or Esc to quit."
    else
        echo "Starting hand-tracker ..."
    fi
fi

exec "$PY" main.py --width "$WIDTH" --height "$HEIGHT" --fps "$FPS" "${args[@]}"
