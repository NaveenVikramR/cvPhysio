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

6. **`RepDetector`'s RESTING→MOVING transition has no debounce.** A
    single frame whose angle exceeds `REST_BAND_DEG` from baseline
    immediately starts a new `rep_buffer` (state becomes `MOVING`) —
    there's no requirement that the excursion persist for more than one
    frame before being treated as the start of a real rep. Whether a
    single noisy frame can therefore spuriously start (and then, via
    `too_short`, silently discard) a rep is not addressed in any comment.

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

## Resolved

Original numbering, with the commit that addressed each.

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
