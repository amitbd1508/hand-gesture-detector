# Hand Gesture Detector

Real-time hand, finger and movement detection using **Python + OpenCV + MediaPipe**.

The app finds up to two hands in a webcam/video stream, draws all 21 landmarks,
counts extended fingers, recognises static gestures, tracks palm motion and
fires swipe events when a hand moves quickly across the frame.

![Two hands detected](assets/demo_hands.jpg)
![Thumbs up detected](assets/demo_thumb_up.jpg)

## Features

- **Hand detection** - up to 4 hands (default 2), 21 landmarks per hand.
- **Finger detection** - per-finger up/down state and total finger count.
- **Static gestures** - fist, open palm, pointing, peace, three, four, OK,
  rock, call me, gun, thumbs up and thumbs down.
- **Movement analysis** - palm speed in px/s, 8-way direction, moving/still
  state and fading motion trails.
- **Finger movement** - per-fingertip speed and a list of currently moving
  fingers.
- **Drawing** - pinch thumb+index and drag to draw a line; with two pinched
  hands the app draws a string between them. A quick swipe left clears the
  drawing.
- **Swipe detection** - fast left/right/up/down swipes, shown on screen and
  optionally logged to CSV.
- **Works with** a webcam, a video file or a single image.
- **Fully local** - no cloud calls, no image upload.

## Requirements

- Python 3.10+
- A webcam for live mode
- Linux, macOS or Windows

Tested with Python 3.13, MediaPipe 1.2.3 and OpenCV 5.1 on Linux, including a
Raspberry Pi 5 with a Logitech C270 USB webcam.

## Quick start

```bash
git clone https://github.com/amitbd1508/hand-gesture-detector.git
cd hand-gesture-detector
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

The first run downloads the MediaPipe hand landmark model (~7.5 MB) to
`models/hand_landmarker.task`. If the file is already present (as in this
workspace), it is reused. If your network blocks Google Storage, download
[hand_landmarker.task](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task)
manually and pass `--model /path/to/hand_landmarker.task`.

### Raspberry Pi quick start

`run_pi.sh` is a one-command launcher for the Pi and a connected USB camera. It
creates `.venv` if needed, installs dependencies on first use, detects available
cameras and starts the app with Pi-friendly defaults (`640x480` at `30 fps`,
mirrored preview). When run from a terminal it lists the cameras and asks which
one to use:

```bash
chmod +x run_pi.sh   # once
./run_pi.sh
```

```text
Available cameras:
  0) /dev/video0  640x480  - UVC Camera (046d:0825)
Select camera [0]:
```

Override the defaults with environment variables or pass normal app options:

```bash
./run_pi.sh --list-cameras                 # show available devices
./run_pi.sh --camera /dev/video0           # choose a video device
./run_pi.sh --camera 0                     # choose by index
CAMERA=1 ./run_pi.sh                       # skip the prompt, use camera 1
WIDTH=1280 HEIGHT=720 ./run_pi.sh          # larger capture
./run_pi.sh --no-show -o output/pi.mp4     # headless + recording
./run_pi.sh --no-draw                      # disable pinch drawing
```

Any argument is forwarded to `main.py`. If no camera index, video path or
image path is present, the script detects cameras and asks (or auto-selects the
first one when stdin is not a terminal). Pass a source explicitly to skip the
prompt:

```bash
./run_pi.sh 1 --no-show
./run_pi.sh /dev/video0 --no-show
./run_pi.sh clip.mp4 -o output/clip.mp4
```

### Run without installing

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python main.py
```

## Usage

```bash
# Default webcam (index 0), mirrored selfie view
python main.py

# A different camera
python main.py 1

# Choose a camera by Linux video device or explicit option
python main.py --camera /dev/video0
python main.py /dev/video0

# Annotate a video file and write the result
python main.py clip.mp4 -o output/clip_annotated.mp4

# Annotate one image without opening a window
python main.py --image assets/sample_hand.jpg --no-show -o output/hand.jpg

# Run headless and record gesture/swipe events
python main.py clip.mp4 --no-show -o output/clip.mp4 --log output/events.csv

# Only track one hand for better performance
python main.py --max-hands 1

# Find available camera indices
python main.py --list-cameras
```

Useful options:

| Option | Description |
| --- | --- |
| `--max-hands N` | Maximum number of hands, 1-4 (default `2`) |
| `--camera INDEX_OR_DEVICE` | Use a camera index or `/dev/videoN` path |
| `--width`, `--height` | Requested camera resolution (default `1280x720`) |
| `--fps` | Camera/output frame rate (default `30`) |
| `-o, --output PATH` | Save annotated video or image |
| `--log CSV` | Write gesture changes and swipes to CSV |
| `--no-show` | Do not open a preview window |
| `--mirror` / `--no-mirror` | Force mirror on/off (default: on for cameras) |
| `--smoothing N` | Frames a gesture must persist before display (default `3`) |
| `--hide-landmarks`, `--hide-trails` | Start with overlays hidden |
| `--no-draw` | Disable pinch-to-draw |
| `--image PATH` | Process one image |
| `--model PATH` | Use a specific `hand_landmarker.task` |
| `--max-frames N` | Stop after N frames |
| `--quiet` | Suppress progress messages |

### Keyboard controls

| Key | Action |
| --- | --- |
| `Q` / `Esc` | Quit |
| `S` | Save an annotated snapshot to `snapshots/` |
| `C` | Clear all drawn strings |
| `L` | Toggle landmarks |
| `T` | Toggle motion trails |
| `M` | Toggle mirror view |
| `H` | Toggle the help overlay |

### Hand gestures

Swipe your hand quickly to the **left** to clear all drawn strings, the same as
pressing `C`. The on-screen banner shows `SWIPE LEFT - CLEAR DRAWING`.

## Recognised gestures

The finger pattern is written as `thumb index middle ring pinky`, where `1`
means extended.

| Gesture | Pattern |
| --- | --- |
| Fist | `00000` |
| Thumbs Up / Thumbs Down | `10000` |
| Pointing | `01000` |
| Peace | `01100` |
| Three | `01110` or `11100` |
| Four | `01111` or `11110` |
| Open Palm | `11111` |
| Rock | `01001` |
| Call Me | `10001` |
| Gun | `11000` |
| OK | thumb and index tips touching, other three fingers up |

`OK` is detected geometrically before the finger-pattern lookup. Unknown
patterns are labelled `Unknown` and still show their finger count.

## Movement detection

Motion values are computed in pixels per second so they do not depend on the
camera resolution:

- **Speed** - palm displacement over the last 0.25 s.
- **Direction** - right, up-right, up, up-left, left, down-left, down or
  down-right.
- **Moving / still** - moving when palm speed is at least 25 px/s.
- **Finger movement** - each fingertip has its own speed; fingers over
  20 px/s are listed in the HUD.
- **Swipe** - a move of at least 14% of the shorter frame dimension at an
  average speed of 250 px/s, with a 1.1 s cooldown. Swipes are displayed as a
  banner and can be logged to CSV.

Trails fade over 1.2 s, and moving fingertips draw a short colored trail.

## How it works

1. **Capture** - OpenCV reads frames from a camera, video or image.
2. **Detection** - MediaPipe's `HandLandmarker` task returns 21 normalized
   landmarks, 21 world landmarks and handedness for each hand.
3. **Finger states** - fingertips are compared with PIP/DIP joint distances
   from the wrist (rotation independent). The thumb uses its IP bend angle and
   reach relative to the pinky base.
4. **Gestures** - the five-bit finger pattern maps to a pose; OK and
   thumbs up/down use extra geometry.
5. **Tracking** - detections are matched to existing tracks by palm proximity
   and handedness, giving stable track IDs, trails and per-hand motion.
6. **Drawing** - `canvas.py` watches thumb/index pinch distance. One pinched
   hand draws its pinch path; two pinched hands draw the midpoint between them
   as a string. Strokes persist until cleared with `C`.
7. **Overlay** - landmarks, fingertip trails, velocity arrows, HUD cards,
   strokes and swipe banners are rendered with OpenCV.

## Project structure

```text
hand-gesture-detector/
├── main.py                  # convenience entry point
├── run_pi.sh                # one-command Raspberry Pi launcher
├── hand_tracker/
│   ├── cli.py               # argument parsing and capture loop
│   ├── canvas.py            # pinch-to-draw string canvas
│   ├── detector.py          # MediaPipe HandLandmarker wrapper
│   ├── gestures.py          # finger states + gesture classification
│   ├── motion.py            # speed, direction, trails, swipes
│   ├── tracker.py           # stable track IDs + gesture debouncing
│   ├── render.py            # OpenCV overlay/HUD
│   ├── geometry.py          # landmark math
│   ├── models.py            # Hand data container
│   └── model.py             # model discovery/download
├── models/                  # hand_landmarker.task (downloaded)
├── assets/                  # sample images and demo output
├── tests/                   # pytest suite
├── requirements.txt
└── pyproject.toml
```

The package can also be installed and run as a command:

```bash
pip install -e .
hand-tracker --image assets/sample_hand.jpg --no-show
```

## Tests

```bash
.venv/bin/python -m pytest
```

The suite covers:

- pinch detection, one-hand drawing, two-hand string drawing and clear behavior,
- synthetic hands for every gesture pattern and thumbs up/down,
- OK-sign geometry and folded-thumb handling,
- motion speed/direction, swipe detection and cooldowns,
- track continuity, gesture debouncing and track expiry,
- overlay rendering smoke tests,
- real MediaPipe detection on a blank frame and a sample image.

## Troubleshooting

**No camera found**

Run `python main.py --list-cameras` to probe indices, then pass the right one
(e.g. `python main.py 1`). The probe only lists devices that can actually
deliver a frame. On Linux, make sure your user is in the `video` group and that
no other app is using the camera.

**"Bad file descriptor" noise while probing cameras**

Older versions opened every `/dev/video*` node, including metadata nodes such
as `/dev/video1`. `run_pi.sh` and `main.py --list-cameras` now use the V4L2
backend, check that a frame can be read, and silence OpenCV's probe logging.

**GUI / Qt errors**

On a headless machine use `--no-show` and save output with `-o`. If the
preview opens but reports a Wayland plugin warning, try:

```bash
QT_QPA_PLATFORM=xcb python main.py
```

**`INFO: ... LiteRT ...` log lines**

These come from MediaPipe/TensorFlow Lite during model startup and are
harmless. They do not affect detection.

**Slow frame rate**

Use a smaller camera resolution (`--width 640 --height 480`), limit to one
hand (`--max-hands 1`), or hide trails/landmarks. CPU performance depends on
the resolution and model.

**Model download fails**

Download `hand_landmarker.task` from the URL above and pass it with
`--model /path/to/hand_landmarker.task`, or set the environment variable
`HAND_LANDMARKER_MODEL`.

## Privacy

All processing happens locally. Frames are never uploaded; the only network
request is the one-time model download.

## Credits

- Hand landmark model and sample imagery: [MediaPipe](https://developers.google.com/mediapipe)
  (Apache License 2.0).
- Built with [OpenCV](https://opencv.org/).

## License

MIT
