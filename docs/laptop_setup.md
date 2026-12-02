# Laptop setup: from clone to running the app

Exact commands, verified against a real fresh clone (see the commit
that introduced this file for the exact pass/fail counts and Python
version that clone produced).

## 1. Clone

```
git clone https://github.com/NaveenVikramR/cvPhysio.git
cd cvPhysio
```

**Windows note**: clone to a short path (e.g. `C:\cvPhysio`), not deep
inside `AppData\Local\Temp\...`. One dependency (`streamlit`) ships a
deeply-nested asset folder that can exceed Windows' 260-character
`MAX_PATH` limit if your clone path is already long -- `pip install`
will fail partway through with an `OSError` on a path like
`...\site-packages\streamlit\.agents\skills\...\pyproject.toml` if so.

## 2. Create a virtual environment and install dependencies

```
python -m venv .venv
.venv\Scripts\activate          # Windows (cmd/PowerShell)
# source .venv/bin/activate     # macOS/Linux

pip install --upgrade pip
pip install -r requirements.txt
```

To also run the test suite / `scripts/check_environment.py`, install the
dev extras instead (pytest is NOT in `requirements.txt` itself -- it's
only needed for development, not to run the app):

```
pip install -r requirements-dev.txt
```

## 3. Download the MediaPipe pose-landmarker model (gitignored, required)

The app cannot start without this file -- `src/pose_estimation.py`
raises a clear error naming this exact URL and path if it's missing.

```
mkdir -p models
curl -L -o models/pose_landmarker_lite.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
```

(~5.8 MB / 5,777,746 bytes. On Windows without `curl`, download the
URL in a browser and save it to `models\pose_landmarker_lite.task`.)

## 4. Verify

```
python -m pytest -q
python scripts/check_environment.py
```

`pytest` should report all tests passing with no collection errors (a
collection error naming `pose_landmarker_lite.task` means step 3
didn't complete). `check_environment.py` is a one-shot sanity check
(Python version, every `requirements.txt` package's installed version,
the model file, cameras at indices 0-2 with resolution/fps, one real
pose-model inference, and text-to-speech) -- it prints a PASS/FAIL/WARN
line with a one-line fix for anything that isn't PASS, and exits
non-zero if anything FAILs.

## 5. Run the app

Streamlit (live webcam UI). On Windows, double-click `run.bat` (or run it
from a terminal): it checks the venv and the pose model, then opens the app
in your browser. Equivalent manual command:
```
.venv\Scripts\python.exe -m streamlit run app.py
```

The app opens on **Home**. Pages (sidebar), with the patient and exercise
chosen in the sidebar applying to all of them:

| Page | Who | What |
|---|---|---|
| Home | both | add/choose a patient, per-exercise status, 3-second camera and framing check |
| Record reference | patient + therapist | 3 correct reps become this patient's reference; later sessions are scored against it |
| Live session | patient | live video, rep counter, a verdict card and spoken cue per rep, summary at the end |
| Progress | patient | good-form rate and reps per session over time |
| Therapist dashboard | therapist | all patients, per-patient fault breakdown, sessions, notes |
| Record evaluation clips | developer | guided recording of the evaluation shot list (`docs/recording_protocol.md`) |

Typical first run: Home → add a patient → camera check → Record
reference → Live session → Progress / Therapist dashboard.

No usable camera (or a demo in a dim room)? On Live session and Record
reference, set **Input** to **Recorded clip** and pick any clip under
`data/recordings/<subject>/` (or upload an .mp4). It plays at its own
speed and is scored exactly as `scripts/evaluate_own_clips.py` would. The
session is saved, labelled `replay:<file>` in the patient's history.

Headless, against a recorded video file (no webcam needed):
```
python app.py --video path/to/clip.mp4 --scorer rules --exercise shoulder_abduction
```

## Sharing with remote testers (guest mode)

Guest mode lets people try the app from their own device by uploading a
video of themselves. Start it with:
```
run.bat --guest
```
(or set `CVPHYSIO_GUEST=1`). Each visitor gets a throwaway `guest-<id>`
profile and sees only Live session, Record reference and their own
Progress. There's no webcam (it would be yours), no access to your
recordings, patient list, therapist dashboard or recording tools. Videos
can be .mp4, .mov (iPhone) or .m4v. Each upload is stored under a unique
name, and the session log keeps the original file name as
`replay:<name>`. Sessions are still logged on your laptop. Spoken
feedback plays on the laptop, so it is off for guests.

To reach it from outside your network, run a tunnel yourself, e.g.
`cloudflared tunnel --url http://localhost:8501`, and share the link it
prints. Anyone with that link can use the app and upload files to your
laptop while it runs, so stop the tunnel when testing is over.

## Camera permissions

The Streamlit UI opens your webcam (`cv2.VideoCapture`) the first time
you click "Start session" (or the camera check / "Start recording"). If the camera can't be opened, `open_webcam()`
raises a clear `RuntimeError` that the Streamlit UI now catches and
shows via `st.error()` (see `app.py`) -- but the OS still has to grant
camera access to begin with:

- **Windows**: Settings → Privacy & security → Camera → turn on "Camera
  access" and "Let apps access your camera", then make sure "Let
  desktop apps access your camera" is also on. If you still get a
  camera error, check Device Manager for a disabled/missing camera
  driver.
- **macOS**: System Settings → Privacy & Security → Camera → enable
  access for the app you're launching Python from (Terminal, iTerm,
  or your IDE) -- Python itself isn't listed until the first time it
  actually tries to open the camera and macOS prompts you.

## Every gitignored file needed at runtime

| File | Required for | Where to get it |
|---|---|---|
| `models/pose_landmarker_lite.task` | **Everything** -- `src/pose_estimation.py` fails to import without it | Step 3 above |
| `models/{exercise}.pkl` + `models/{exercise}.metadata.json` | Only `--scorer classifier` (the rules scorer, the default, doesn't need these) | Train locally: `python scripts/train_classifier.py` (needs the UI-PRMD dataset under `data/ui_prmd/` -- see `data/README.md`); not published anywhere to download |
| `data/patients/<id>.json` | Patient names and notes in the UI | Created by Home's "Add a new patient"; patients that only have session logs are still listed |
| `data/references/<name>.json` | Only `reference_relative` scoring mode | Created by recording a reference: the "Record reference" page (`<patient>_<exercise>.json`), or `src.rules.build_reference()`/`save_reference()` programmatically -- see `docs/figures/reference_relative_scoring.mmd` |
| `logs/*.csv`, `logs/*.summary.json` | Nothing -- these are session **output**, written by `SessionTracker.save()` | Created automatically each session; nothing to provide |
| `results/*` | Nothing -- these are diagnostic/benchmark script **output** | Created automatically when you run a `scripts/*.py` diagnostic |
| `data/clips_manifest.csv`, `data/own_manifest.csv` | Only `scripts/evaluate_rules.py` / `scripts/evaluate_own_clips.py` | `data/own_manifest.csv` and the clips it lists (`data/recordings/<subject>/`) are written by the app's "Record evaluation clips" mode (see `docs/recording_protocol.md`); `data/clips_manifest.csv` you create yourself, from the template in `scripts/evaluate_rules.py`'s docstring |
| `data/rehab24_6/`, `data/rehab24_manifest.csv`, `data/rehab24_subject_split.json` | Only the REHAB24-6 benchmark scripts (`scripts/benchmark_rehab24.py` and friends) | `scripts/download_rehab24.py` + `scripts/build_rehab24_manifest.py` (requires a REHAB24-6 dataset license from its authors -- not redistributed here) |

Everything else the app needs at runtime (`config/*.json`, including
`config/pose.json` and `config/exercises/*.json`) is tracked in git,
not gitignored.
