# Web app (browser version)

A second front end, for phones and laptops, next to the Streamlit app. It is a
static page, so it can be hosted free on GitHub Pages. Approved 2026-12-26.

    phone camera -> MediaPipe for web -> our Python engine (Pyodide) -> screen

- **Same engine.** `web/engine.py` calls `src/` directly, with the same rules
  and settings as `app.py`'s live loop. It has no thresholds of its own.
- **Private.** Video is processed in the browser. The page has no code that
  uploads video or results. The page does download its libraries (Pyodide,
  MediaPipe) and the pose model from public servers.
- **Only listed files are published.** See the lists in `scripts/build_web.py`.

## Status

| Step | Status |
|---|---|
| 1. Speed test page | built and checked on the PC; **phone test still to do** |
| 2. Accuracy check against the PC version | not started |
| 3. The real app screens | not started |
| 4. Publish and test on several devices | not started |
| 5. Friends' testing | not started |

## Run it on this PC

    python scripts/build_web.py
    python -m http.server 8765 --bind 127.0.0.1 --directory web_dist

Then open <http://localhost:8765>. A phone can't use this address, because
browsers allow the camera only on `https://` pages (or on localhost).

For testing with a clip instead of the camera, put it in `web_dist/_local/`
(cleared by every build) and open `/?video=_local/clip.mp4`. Add `&step=30` to
go through it frame by frame, so the result doesn't depend on speed.

## Step 1: what counts as fast enough

At least **15 frames/s** on the phone. The rep detector ignores movements
shorter than 15 frames, and the rules accept reps from 1 second up, so a slower
phone could miss a valid quick rep.

## Known problems

- **Angles differ from the PC version.** On the first rep of one
  motion-capture calibration clip (`PM_000`, front view), stepped frame by
  frame, the web version gave the same verdict but a peak of 97.9°, against
  87.2° from `app.py`. One rep proves no pattern, and the cause isn't known
  yet. Step 2 has to explain it before any web result is trusted.
- **GPU mode can be silently wrong.** On an old PC graphics card (GeForce
  GT 710) it put the whole skeleton on the person's face, with no error. CPU
  mode tracked the same clip correctly, so CPU is the default. The page has a
  switch so each phone can be tested in both modes.
- **Speed measured in a hidden browser tab is meaningless**, because browsers
  slow such pages to about 1 frame/s.

## Publishing

GitHub Pages serves a separate `gh-pages` branch that holds only the built
files, never the rest of the repo. Nothing is published automatically.
