# FaceLint & Posture Guard

Real-time local webcam monitor that tracks posture (slouching, leaning too close, tilted shoulders) and FaceLint habits (face touching and pinch / pimple-squeezing gestures near the face). All processing happens strictly in memory—no webcam frames or screenshots are saved or uploaded.

## Quick Start (VS Code Terminal)

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

*(If PowerShell blocks activation scripts, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once and activate again.)*

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

## Keyboard Shortcuts
- `C` — Recalibrate upright posture baseline
- `D` — Toggle Demo Mode (fast delays for live presentations)
- `M` — Mute / unmute audio alerts
- `L` — Toggle landmark skeleton overlay
- `P` — Pause / resume monitoring
- `Q` / `Esc` — Quit and save session counts to `session_log.json`

## Troubleshooting
- **Python 3.13+ / `mp.solutions` unavailable:** Classic `mediapipe<0.10.30` wheels target Python 3.10–3.12. On newer MediaPipe builds without `mp.solutions`, `detectors.py` automatically falls back to `mp.tasks` and downloads the three `.task` models once into `models/`.
- **Webcam fails to open (`index 0`):** Close Zoom/Teams/browser tabs holding the camera, verify OS camera permissions, or change `CAMERA_INDEX = 1` in `config.py`.
- **No voice output on Linux:** Install `espeak` (`sudo apt install espeak`), or keep fallback terminal beeps and desktop notifications.
