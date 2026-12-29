# Web app (browser version)

A second front end, for phones and laptops, next to the Streamlit app. It is a
static page, so it can be hosted free on GitHub Pages. Approved 2026-12-26.

    phone camera -> MediaPipe for web -> our Python engine (Pyodide) -> screen

- **Same engine.** `web/engine.py` calls `src/` directly, with the same rules
  as `app.py`'s live loop. The rep-detector
  settings differ (see "Second phone test").
- **Private.** Video is processed in the browser and never sent. Only the
  numbered tests can be sent, when the tester agrees and presses Send: body
  points and results, no video (see [web_tests.md](web_tests.md)). The page does download its libraries (Pyodide,
  MediaPipe) and the pose model from public servers.
- **Only listed files are published.** See the lists in `scripts/build_web.py`.

## Status

| Step | Status |
|---|---|
| 1. Speed test page | done: 44 frames/s on an iPhone in CPU mode (2026-12-26) |
| 2. Accuracy check against the PC version | not started |
| 3. The real app screens | not started |
| 4. Publish and test on several devices | not started |
| 5. Friends' testing | page, collector and evaluator built (2026-12-26); Google Sheet connected; first real test received 2026-12-27 |

## Run it on this PC

    python scripts/build_web.py
    python -m http.server 8765 --bind 127.0.0.1 --directory web_dist

Then open <http://localhost:8765>. A phone can't use this address, because
browsers allow the camera only on `https://` pages (or on localhost).

For testing with a clip instead of the camera (no countdown), put it in `web_dist/_local/`
(cleared by every build) and open `/?video=_local/clip.mp4`. Add `&step=30` to
go through it frame by frame, so the result doesn't depend on speed.

## Step 1: what counts as fast enough

At least **15 frames/s** on the phone. The rep detector ignores movements
shorter than 15 frames, and the rules accept reps from 1 second up, so a slower
phone could miss a valid quick rep.

## First phone test (2026-12-26)

iPhone, Safari, CPU mode: 44.2 loop frames/s, 21 ms body tracking per frame.
Fast enough. But the rep counts were wrong. Three causes were found:

1. **Scoring started as soon as the camera did**, so walking into place was
   scored. On calibration clip `PM_000`, starting before the labelled span gave
   10 reps; starting at it gave the correct 5. *Fixed:* countdown, a check that
   an arm is in view, and an automatic stop after the chosen number of reps.
2. **Frames could be processed more than once.** The page looped on screen
   refreshes, not on camera frames, while `RepDetector`'s limits are counted in
   frames. `scripts/web_frame_rate_check.py` replays 9 calibration recordings
   with repeated frames: total count error 8 at 30/s, 14 at 44.2/s, 21 at 60/s.
   *Fixed:* each camera frame is used once, and faster cameras are thinned (a
   60/s camera to 30/s).
3. **Slow raises are missed**, on the PC app too. The `running` baseline
   follows a slowly rising arm, so the rep never starts. In a simulated smooth
   raise to 90° at 30 frames/s, 2 s up is counted and 3 s up is not. **Not
   fixed.** The `fixed` baseline counts both, but F2 step 4 rules that detector
   changes need fresh recordings. *Copy results* now includes the angle of
   every frame, so real phone reps can be replayed under each setting.

## Second phone test (2026-12-26)

Same iPhone, CPU mode, one person. The true rep counts weren't entered; the
figures below are read from the recorded angle traces, which were replayed
through the detector (that reproduced the page's counts).

| | Raises completed in the trace | Page's detector | New settings |
|---|---|---|---|
| Normal reps | 5 (1 before the rest position was learned) | 5, but all false: it counted the arm going *down* | 4 |
| Slow reps | 4 | 4 events, all cut off or merged (peaks 63-84 instead of 92-101) | 4, right peaks |

1. **A raised arm was accepted as the rest position.** The user started raising
   as the countdown ended. All five reps got a meaningless PASS. *Fixed:*
   `max_rest_deg` 45, and the rest position is now learned during the last 3
   seconds of the countdown, before the voice says "Go".
2. **The drifting baseline broke slow reps**, as simulated earlier. *Fixed on
   the web:* baseline `stable`. `scripts/web_detector_check.py` chose it over
   `fixed` on the 9 calibration recordings by a rule set beforehand: both have a
   total count error of 8 (the original detector also has 8), `stable` has
   fewer discards (44 against 48; the original has 24).
3. **Only 15.9 frames/s were used.** Frames that arrived during processing were
   probably being lost. *Changed:* the camera is now listened to continuously,
   and the results show both delivered and used frames/s. To be confirmed on
   the phone.

These settings were picked using these traces, so the traces don't prove they
work. A new recording has to. `app.py` still has the original detector and both
faults; whether to change it is decided after that.

## Third phone test (2026-12-26), normal reps

Same iPhone and person, a new recording not used to pick the settings.

- **5 counted, 5 full raises in the trace**, with matching peaks (94-108°) and
  no false reps. The true number wasn't entered, so 5 comes from the trace.
- Replayed with the original detector, the trace also gives 5. So here the fix
  that mattered was starting with the arm down ("Go"), not the new baseline.
  The slow-rep test, which does depend on the baseline, is still to come.
- **18.4 frames/s used of 40.6 delivered.** The page skipped frames less than
  25 ms after the last one, and these arrive about every 24.6 ms. *Changed:*
  frames are now paced to 30/s. To be confirmed on the phone.

## Fourth recording (2026-12-26), normal speed, old page version

Meant as the slow-rep test on version 4, but the results say version 3 and the
reps took 2.2-2.4 s, so the slow-rep test is **still to come**.

- **5 counted, 5 full raises in the trace**; the original detector also gives 5.
- Version 3 used 30.0 of 39.6 frames/s here, against 18.4 of 40.6 before. Its
  25 ms limit sits right at this camera's frame spacing, so small timing
  differences may explain it. This says nothing about version 4's pacing.
- Rep 2 failed `elbow_straight`. The trace holds only the arm angle, so it can't
  be checked whether the elbow really bent.
- *Changed:* the likely cause of the old version is the phone's saved copy of
  `main.js`; a `?v=` on the page link refreshes only the page. The build now puts
  a version on every file, and the page and results show it.

## First test sent through Google (2026-12-27)

Test "slow reps", version 6, one development person: 5 done, 5 counted, all at
their "Up" cues, 30.0 frames/s used of 45.6 delivered (so the 30/s pacing works).

- **Not a real slow test.** The raises took under 1 second and were then held.
  The original detector also gets 5. *Changed:* the voice now counts "Up, two,
  three", and the report flags quick raises. The slow-rep fix is still
  unconfirmed on a phone.
- **3 of 5 reps failed on the elbow** (132-134 against a limit of 135), although
  the project had decided the elbow is only advisory. The abduction config never
  said so. *Changed:* it is now a tip, in both apps.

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
