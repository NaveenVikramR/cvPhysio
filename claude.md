# cvPhysio — AI Rehabilitation Coach

## What this is
Real-time webcam-based rehabilitation coach. Pose estimation → joint angle
computation → correctness scoring → feedback. University semester project,
past Review 3: the full live pipeline is implemented and tested, the
REHAB24-6 benchmark has been run, and both exercises have been evaluated on
our own recorded clips (docs/recording_protocol.md,
scripts/evaluate_own_clips.py). The app is a multipage Streamlit frontend
for patient and therapist. Remaining work: the final report and submission.

## Scope (do not expand without asking)
Exactly two exercises, matching UI-PRMD's official names:
- Standing Shoulder Abduction (UI-PRMD movement 7)
- Standing Shoulder Internal-External Rotation (UI-PRMD movement 9)
No other exercises. No lower-body movements. This is a deliberate scope cut
for camera-framing and elderly-cohort safety reasons — do not suggest adding
squats/lunges/leg raises back in.

## Architecture (6 modules, do not restructure)
1. Video Capture & Pose Estimation — src/pose_estimation.py — MediaPipe Pose
2. Biomechanical Feature Extraction — src/feature_extraction.py — joint angles
3. Correctness Classification — src/rules.py (default: rule-based scorer,
   absolute or reference-relative, per-exercise rule sets) and
   src/classifier.py (Random Forest on UI-PRMD, kept as `--scorer
   classifier`; shown to be biased on live webcam reps)
4. Real-Time Feedback Engine — src/feedback.py — visual overlay + TTS
5. Progress Tracking — src/tracking.py — session logs
6. UI — app.py + ui/ (page modules, rendering only; app.py is their only
   importer) — Streamlit multipage app
Shared live orchestration (RepDetector, process_frame, Session) lives in
src/pipeline.py; app.py and every script import it from there.

## Current status (update when this changes)
- Abduction: benchmarked on REHAB24-6 (reference-relative scoring 82.5%
  balanced accuracy on unseen subjects, commit 37f4b74) and on own clips.
  The live app scores reference-relative whenever the patient has a
  recorded reference.
- Rotation: evaluated on own clips (commit f1a1203); only tempo and the rep
  count are usable. rotation_range, elbow_bent and trunk_lean are listed in
  the config's "experimental_rules": shown in the UI, left out of the
  verdict and spoken cues. Its angle depends on MediaPipe depth.
- Every per-video script resets MediaPipe tracking state first
  (pose_estimation.reset_tracking); numbers from before f1a1203 are stale.
- Every threshold is a developer placeholder or derived from REHAB24-6;
  none is physiotherapist-set.
- REHAB24-6 data, the landmark cache and results/ are gitignored — numbers
  in commit messages must be re-produced by running the scripts, per the
  hard rules below.
- Known issues and resolved ones: docs/open_questions.md.

## Dataset
UI-PRMD (https://webpages.uidaho.edu/ui-prmd/) — 10 subjects, each movement
performed both correctly and incorrectly. Use ONLY movements 7 and 9.
Cross-subject splits only — never split by repetition, subjects must not
appear in more than one of train/validation/test. Only 10 subjects total,
so say so if the split leaves any subject group very small.

## Hard rules
- Never report an accuracy/precision/recall number that wasn't just produced
  by actually running the code. If asked "what's the accuracy", run it and
  paste the real output — do not estimate or round to a "reasonable" number.
- Confidence gating: if MediaPipe visibility score for a required landmark
  is below 0.5, do not classify that rep — say so instead.
- Keep modules independent — feature_extraction.py should not import
  anything from classifier.py, etc. Each module's output is the next
  module's only input.

## Stack
Python, OpenCV, MediaPipe, scikit-learn, pandas, Streamlit, pyttsx3.
No deep learning (no PyTorch/TensorFlow) — classical ML only, this is a
deliberate scope decision, not a gap to fill.