# Open questions

Found by reading the code while writing the design docs, then re-checked
against the code on 2026-12-01. Each item names the file/function so it
can be checked without re-deriving it. Most open items are deliberate or
harmless current behaviour that should be stated in the report rather
than necessarily changed.

## Still open

1. **Smoothing runs before the confidence gate, not after.**
   `src/pipeline.py`'s `process_frame()` calls `smoother.update(landmarks, t)`
   first, then `check_confidence(...)` on the result. If any design
   intent says "gate, then smooth," the code does the opposite.

2. **`compute_elbow_angle`/`compute_trunk_lean_deg` run unconditionally**,
   on every frame that has landmarks at all, *regardless of whether the
   confidence gate passed* — only whether the result gets **appended**
   into the per-rep buffers (and therefore ever reaches `score_rep`) is
   gated by `visible`. The values themselves are computed on
   possibly-low-confidence landmarks either way.

3. **`compute_trunk_lean_deg`'s "live landmarks only" invariant is not
   enforced in code.** Its docstring says it "must only be called on
   live landmarks, never on UI-PRMD's Y-up FK positions" (it assumes Y
   increases downward). Today that's true only because
   `dataset_loader.py` happens to never call it — there's no assertion,
   type distinction, or runtime guard that would catch a future caller
   doing so.

4. **`extract_features()` re-runs `check_confidence()` with the default
   (non-rules) role set, even when the caller already ran a stricter
   check.** In `process_frame`, `check_confidence(..., required_roles)`
   is called once, and then (only if that passed) `extract_features()`
   calls `check_confidence()` *again* internally with no `required_roles`
   override, i.e. against `BASE_REQUIRED_ROLES`. Today this is
   logically redundant (the rules' role set is a superset of the base
   set for both `shoulder_abduction` and `shoulder_rotation`), but the two tables
   (`BASE_REQUIRED_ROLES` and `REQUIRED_ROLES_BY_RULE`) are maintained
   independently in two files — nothing stops them from drifting apart.

5. **The two config files use different schemas for the same kind of
    value.** `config/exercises/shoulder_abduction.json` wraps every
    numeric key as `{"value": ..., "status": "provisional"}`;
    `config/smoothing.json` stores plain numbers
    (`config["min_cutoff"]`, not `config["min_cutoff"]["value"]`). Both
    are read by code in the same project; the access pattern differs
    accordingly (`src/rules.py`'s `_value()` helper vs. direct
    `dict[key]` elsewhere).

6. **Rotation rep counting and the rotation_range/elbow_bent/trunk_lean
    rules are not reliable on webcam video (decision 2026-12-02).**
    Own clips, subject demo, one person: rotation eval clips detect
    correct 15/10, fault_elbow 1/5, fault_smallarc 6/5, fault_trunk 5/5,
    fault_fast 4/5 reps. Cause, seen on `rot_eval_correct_01.mp4`: the
    rest baseline sits ~120 deg and each rep swings to ~158 deg one way
    and ~60 deg the other, crossing the rest band in between, so
    `RepDetector`'s out-and-back model splits one rep into half-reps
    (partly fixed, see the half-rep merge below);
    the angles also depend on MediaPipe depth (demo config at c8a4102:
    elbow_bent fired on 15/15 correct reps, rotation_range caught 1/6
    small-arc reps, trunk_lean 1/5 trunk reps). Two fixes were tried and dropped:
    - a RESTING->MOVING debounce (dcec10f, reverted in b0d0409): counts
      identical for N=1..8 frames on rotation, abduction and REHAB24-6
      front view; N=12 loses correct reps (7/10). Not a blip problem.
    - a depth-free proxy, asin((wrist_x - elbow_x) / forearm_len_2d)
      (`scripts/rotation_proxy_own_clips.py`): 3/5 eval clips exact vs
      1/5, but only 4/10 on the correct clip, and with a frontal camera
      the forearm points at the lens at neutral, so its 2D length
      collapses and the proxy flips between about +80 and -80 deg
      frame to frame. Its small-arc separation (86-92 vs 103-174 deg)
      rests on 4 reps and on those flips; fast/trunk reps (47-81 deg)
      fall below the small-arc ones. Not clearly better, not wired in.
    **Decision:** for rotation only tempo and the rep count are
    reported as reliable, the rep count with the caveat above. Tempo
    (detected-rep frames / video fps, c8a4102): fault_fast reps
    0.57-0.86 s, correct-clip reps 0.61-2.17 s (one split half-rep at
    0.61 s); the demo config's tempo rule caught 4/4 detected fast reps
    and wrongly fired on 1/15 correct reps. `rotation_range`, `elbow_bent`
    and `trunk_lean` stay in `experimental_rules` (shown, excluded from the
    verdict and spoken cues).
    **Half-rep merge (de47993, kept):** `src.pipeline.HalfRepMerger`,
    enabled by `"merge_half_reps": true` in the rotation config only,
    merges a rep with the next one on the opposite side of the baseline
    that starts within 8 frames. `evaluate_own_clips.py` at de47993
    (clean): eval correct 15 -> 8/10 reps, reference clip 5 -> 3/3,
    every fault clip unchanged (1/5, 6/5, 5/5, 4/5); abduction 30/30
    and REHAB24-6 front view 2/9 exact, +1.56, both unchanged.
    Because the reference now holds whole reps, reference_relative
    scoring changed: false-fail on correct reps 9/15 -> 0/8 (95% CI
    [0%, 32.4%]), rotation_range caught 1/6 -> 4/6 small-arc reps (CI
    [30.0%, 90.3%]), tempo 1/4 fast reps (unchanged). Absolute mode is
    unchanged in kind (elbow_bent wrong on 8/8 correct reps,
    rotation_range 1/6). rotation_range stays experimental: 6 small-arc
    reps from one person, and only in reference_relative mode. Still
    undercounting correct reps (8/10) and fault_elbow (1/5); a side
    camera was not tried.

7. **Calibration recovery pops one sample, not the whole window, on a
    high-stdev window.** `if stdev(calib_window) > 6.0: calib_window.popleft()`
    removes only the oldest sample and retries — if noisy samples keep
    arriving as fast as they're trimmed, there's no fallback (e.g. a
    max-retry count) that would force a full restart or surface a
    different hint; `calibration_hint()`'s 150-frame stall threshold is
    the only backstop (shown in both the Streamlit and `--video` paths).

8. **`OneEuroFilter`'s parameters are unvalidated.** `min_cutoff`,
    `beta`, `d_cutoff` accept any float, including zero or negative
    values, with no bounds check — the smoothing-factor formula's
    behavior at e.g. `cutoff <= 0` isn't guarded against or documented.

9. **`LandmarkSmoother` never filters `visibility`.** Each landmark's
    4th field (`visibility`) is passed through from the raw (or
    held-over) frame unchanged; only x/y/z go through a `OneEuroFilter`.
    This is a reasonable design (visibility isn't a spatial coordinate)
    but isn't stated as a deliberate choice anywhere in the module
    docstring — it's only inferable from the tuple-construction line in
    `update()`.

10. **`select_side()`'s tie-break is `>=` (left wins on an exact tie).**
    A minor, undocumented convention: `LEFT if left_visibility >=
    right_visibility else RIGHT` — not wrong, just never stated as
    intentional anywhere outside the code itself.

11. **Abduction `trunk_lean` and `elbow_straight` on webcam video
    (2026-12-02).** Per-rep features on own clips (subject demo) showed
    `trunk_lean` did not measure lean: with MediaPipe depth included,
    correct reps read 14-17 deg and trunk-lean reps 16-20 deg, with the
    low-arm/elbow clips at 10-12 deg (a per-clip offset). Reference-
    relative mode caught 0/5 trunk faults with it (peak_angle flagged
    those reps instead).
    - **Fixed (f091e1e):** `compute_trunk_lean_deg()` is now x/y only.
      Own clips: correct/other reps 3.9-6.9 deg vs trunk-lean reps
      11.1-19.2. Checked on REHAB24-6 first (configs re-derived from
      calibration subjects 1-2, held-out subjects 3,4,5,7,8,9 scored):
      reference_relative balanced accuracy 82.5% -> 82.5%, absolute
      benchmark config 56.2% -> 57.8% (9f640d2, clean). Own clips at
      9f640d2: reference_relative trunk_lean 0/5 -> 5/5 trunk faults,
      false-fail 0/10 (unchanged); demo (absolute) false-fail 7/10 ->
      0/10, but trunk_lean there now catches 3/5 trunk faults (was 5/5)
      because `max_trunk_lean_deg` = 15 is a placeholder set for the old
      angle. REHAB24-6's correct reps put p95 at 4.1 deg (benchmark
      config) and own correct reps reach 6.9 deg, so a new absolute value
      needs more than one subject; left at 15. Rotation's trunk_lean is
      still 0/5 in reference_relative mode and stays experimental.
    - **Not fixed:** `elbow_straight` caught 3/5 own elbow faults in
      reference_relative mode; the 3D elbow minimum overlaps (faults
      130-144 deg, correct 140-147). A depth-free (x/y) elbow angle
      separated own clips but dropped REHAB24-6 reference_relative
      balanced accuracy 82.5% -> 64.1% (detection 29/31 -> 22/31), so it
      was rejected: a single-subject result that does not transfer.

## Resolved

Original numbering, with the commit that addressed each.

- **`RepDetector`'s RESTING->MOVING transition has no debounce.** -- dcec10f, reverted in b0d0409 -- measured instead of fixed: requiring N consecutive out-of-band frames changed no rep count for N=1..8 on own clips (both exercises) or REHAB24-6 front view (`scripts/sweep_move_debounce.py` at dcec10f), so single-frame starts are not what goes wrong; left without a debounce. See item 6.

- **`run_headless()` never surfaces `RepDetector.calibration_hint()`.** -- 947aed6 -- run_headless() now prints the calibration hint.
- **`run_headless()` never constructs a `CueCooldown` or reads `cue_cooldown_s`/`cues` from config at all.** -- 947aed6 -- run_headless() builds a CueCooldown and prints cues.
- **Two independent message-building implementations for the same 3 statuses.** -- 947aed6 -- one shared builder, src/feedback.py message_for_rules_result().
- **`RepRecord.status` and `DiscardRecord.reason_code` are plain `str` fields** -- fc0e133 (partly) -- values come from src/statuses.py RuleStatus/DiscardReason enums; the dataclass fields are still annotated `str`.
- **`SessionTracker.save()` can write a 0-byte, header-less reps CSV.** -- a9d7570 -- save() always writes a header row.
- **`config/exercises/shoulder_rotation.json` does not exist.** -- 476d2e3 -- config/exercises/shoulder_rotation.json added, with a rotation rule set in src/rules.py (provisional, unvalidated).
- **`compute_angle()` has no zero-length-vector guard.** -- e451e93 -- compute_angle() returns NaN for a zero-length vector; callers treat it as an invalid frame.
- **Test coverage gaps.** -- largely -- tests now cover feature_extraction, pose_estimation (landmark space), feedback, tracking, rules (both exercises), smoothing, pipeline (segmenter, NaN frames, Session), the classifier metadata guard, app hardening and the evaluation scripts. Still untested: src/dataset_loader.py and scripts/train_classifier.py (both need UI-PRMD data).
- **`app.py` reads `models/{exercise}.metadata.json` with no schema check.** -- 1be9045 -- src/pipeline.py load_classifier_for_live_use() refuses a model whose metadata feature_names/feature_source don't match the live path.
- **Per-clip results depended on which clips ran earlier in the same process.** -- this commit -- the VIDEO-mode PoseLandmarker was created once at import and carried tracking state from one video into the next (rot_eval_fault_smallarc_01.mp4: 6 reps run first, 5 after rot_eval_fault_elbow_01.mp4). pose_estimation.reset_tracking() now runs before every video in the evaluation, QC, cache and diagnostic scripts; the landmark cache key carries CACHE_FORMAT so entries built before this are rebuilt, not reused. Any REHAB24-6 or own-clip number produced before this commit must be re-run.
