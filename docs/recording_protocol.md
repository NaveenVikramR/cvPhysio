# Recording protocol for our own clips

For `data/own_manifest.csv` / `scripts/evaluate_own_clips.py` (see that
script's docstring for how these clips are used). Covers both
exercises: one sitting records the abduction shot list and then the
rotation shot list.

The easiest way to record is the app's **"Record evaluation clips"**
mode (`streamlit run app.py`). It walks through the shot lists below
one clip at a time, runs a framing check on a live preview, saves raw
frames (no overlay) at the camera's real resolution and frame rate,
names each file as described here, and writes or replaces the clip's
row in `data/own_manifest.csv`. The shot lists live in
`src/clip_recorder.py` (`SHOT_LISTS`), which is also where
`scripts/evaluate_own_clips.py` gets the fault -> expected-rule mapping. All clips for one
subject should be recorded in one sitting, same spot, same setup --
the whole point of a personal reference/calibration is that it only
has to generalize across THIS person's own future sessions, not across
subjects or cameras the way the REHAB24-6 work had to.

## Camera setup

- Camera at **chest height**, approximately **2 m** from the subject.
- **Front view**: the camera faces the subject directly, not an angle
  (REHAB24-6's cam18/profile view was found to have far worse MediaPipe
  tracking fidelity and rep-detection reliability than its front view
  -- see `results/review3_summary.md` table 1/2 -- front view is the
  only view this project's live pipeline is validated against).
- Frame the shot so the **full upper body and both arms stay in frame**
  for the entire range of motion, including at the top of the
  repetition (a raised arm leaving the frame is a common framing
  mistake with a chest-height camera at 2 m -- check this on a live
  preview before recording, not just on the first frame).
- **Plain background** (no patterned wallpaper, no clutter behind the
  subject) and a **shirt/sleeve colour that contrasts with the wall**
  behind them -- both reduce the chance MediaPipe's segmentation
  confuses the arm's silhouette with the background.
- **Same spot for all clips** (reference, calibration, and every eval
  clip) -- same camera position, same distance, same background, same
  lighting. A reference/calibration derived from one setup and then
  evaluated against footage from a different one would conflate
  "did the subject's movement change" with "did the camera/lighting
  change," which this protocol is specifically trying to avoid.

## Video settings

- **1080p** (1920x1080), **30 fps**. Matches the frame rate every
  timing-based threshold in this project (tempo_min_s/tempo_max_s,
  tol_tempo_frac) was derived and tested against; a different fps
  would need those thresholds re-validated, not just re-measured.
- If the camera can't do 1080p/30, record at what it can do and say so
  in the report. The record mode shows the real format and warns when
  it differs. (The development laptop's webcam gives 1280x720 at
  about 30 fps.)
- The record mode writes each file's header fps from the measured frame
  arrival rate and warns if frames arrived at a different rate during
  the take, or if any were dropped. Re-record such a clip: its tempo
  would be wrong.

## Per-clip metadata

Record one metadata row per clip (see `data/own_manifest.csv`'s
`subject`/`notes` columns, and keep your own more detailed log if you
want more than those two columns) covering:

- **camera**: make/model or device used.
- **distance**: measured distance from camera to subject (should be
  ~2 m per clip; note any clip that deviates and by how much).
- **lighting**: brief description (e.g. "overhead fluorescent," "window
  light, overcast," "lamp only") -- lighting changes between clips are
  a common unannounced confound in pose-estimation fidelity.
- **subject**: who is in the clip (a name or id, consistent across
  that subject's reference/calibration/eval clips).
- **clothing**: sleeve length and colour (relevant to the
  contrast-with-background point above, and to whether the elbow/wrist
  landmarks stay visible).

## Clip roles and filenames

Filename convention: `<prefix>_<role>_<intended>_<nn>.mp4`, with prefix
`abd` (abduction) or `rot` (rotation), and `nn` a 2-digit clip index,
for when a role/intended combination needs more than one clip (e.g. an
eval session split across two files). Files go in a folder per subject,
`data/recordings/<subject>/`, because different subjects' clips share
filenames. The manifest's `exercise` column says which exercise a row
belongs to (rows without it fall back to the filename prefix), and
`scripts/evaluate_own_clips.py --exercise <exercise> --subject
<subject>` evaluates one exercise for one subject.

### Shoulder abduction (`abd_`)

| role | intended | reps | purpose |
|---|---|---|---|
| `reference` | `correct` | 3 | The "therapist" recording -- the first 3 reps become the per-patient Reference (`src.rules.build_reference()`). |
| `calibration` | `correct` | 8 | Used to derive `reference_relative` tolerances (deviation of each rep from the reference median) -- see `scripts/derive_reference_tolerances.py`'s method, applied to these clips by `scripts/evaluate_own_clips.py`. |
| `eval` | `correct` | 10 | Scored against both the demo (absolute) and the derived `reference_relative` config -- used for the false-fail rate. |
| `eval` | `fault_lowarm` | 5 | Arm raised deliberately too low -- expected to fail `peak_angle`. |
| `eval` | `fault_trunk` | 5 | Deliberate excessive trunk lean -- expected to fail `trunk_lean`. |
| `eval` | `fault_elbow` | 5 | Deliberate elbow bend during the raise -- expected to fail `elbow_straight`. |
| `eval` | `fault_fast` | 5 | Deliberately rushed tempo -- expected to fail `tempo`. |

Example filenames: `abd_reference_correct_01.mp4`,
`abd_calibration_correct_01.mp4`, `abd_eval_correct_01.mp4`,
`abd_eval_fault_lowarm_01.mp4`, `abd_eval_fault_trunk_01.mp4`,
`abd_eval_fault_elbow_01.mp4`, `abd_eval_fault_fast_01.mp4`.

### Shoulder internal-external rotation (`rot_`)

Upper arm out to the side at shoulder height, elbow bent at about 90
degrees, forearm rotating forward and down from pointing straight up and
back (UI-PRMD movement 9). Same roles and rep counts as abduction; the
faults differ.

**Start position, every rotation clip:** forearm pointing straight up,
held still for about 1 s before the first rep, and back to it after every
rep. The rep detector measures each rep against the angle held at the
start, so clips started from different positions can't be compared
(own clips once started forearm-midway in one clip and forearm-up in
another, and the derived tempo tolerance came out at 0.77). The clip
check now re-records any clip whose start angle is more than 20 degrees
from the subject's reference clip.

| role | intended | reps | purpose |
|---|---|---|---|
| `reference` | `correct` | 3 | The per-patient Reference, as for abduction. |
| `calibration` | `correct` | 8 | Derives `reference_relative` tolerances (`tol_range_deg`, `tol_elbow_dev_deg`, `tol_trunk_deg`, `tol_tempo_frac`). |
| `eval` | `correct` | 10 | False-fail rate. |
| `eval` | `fault_smallarc` | 5 | Forearm rotated through only a small arc -- expected to fail `rotation_range`. |
| `eval` | `fault_elbow` | 5 | Elbow opened well past 90 degrees during the rotation -- expected to fail `elbow_bent`. |
| `eval` | `fault_trunk` | 5 | Deliberate trunk lean -- expected to fail `trunk_lean`. |
| `eval` | `fault_fast` | 5 | Deliberately rushed tempo -- expected to fail `tempo`. |

Example filenames: `rot_reference_correct_01.mp4`,
`rot_eval_fault_smallarc_01.mp4`, `rot_eval_fault_elbow_01.mp4`.

Rotation is the less reliable exercise to score: its angle depends on
MediaPipe's depth estimate (see `config/exercises/shoulder_rotation.json`),
and its thresholds are untested placeholders. These clips are the first
real test of them.

## Manifest columns

`data/own_manifest.csv` has one row per clip:
`clip,role,intended,expected_reps,subject,exercise,notes`. The record
mode fills `notes` with the sitting's setup notes plus the recorded
format (resolution, header and measured fps, frame count, dropped
frames) and the time. If you write rows by hand, keep `clip` relative
to the repository root, since the evaluator opens it from there.
