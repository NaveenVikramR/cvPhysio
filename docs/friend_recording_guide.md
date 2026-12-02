# Recording guide for volunteers

Thank you for helping test cvPhysio, a webcam coach for two shoulder
exercises. You record 14 short phone videos (about 20 minutes in total)
and send them back; nothing needs installing.

**Only take part if your shoulders are healthy and pain-free.** Every
movement is gentle. The "deliberate mistake" clips are mild
exaggerations: never force a position, and stop if anything hurts.

The videos show your body and are used only to test this university
project. They are not shared publicly and are deleted after the
project. If you agree to that, carry on.

## Set up once

- **Phone:** landscape (sideways), propped steady at **chest height**,
  about **2 m** away, facing you straight on, not from an angle.
- **Video setting:** 1080p at **30 fps** if your phone lets you choose
  (not 60 fps, not slow motion). No zoom, no filters, no beauty mode.
- **Framing:** your head, both arms fully raised, and your hips must
  stay inside the picture the whole time. Check by raising both arms
  out to the side before you start.
- **Room:** bright and even light, plain background, nobody else in
  the picture.
- **Clothes:** fitted, short sleeves, a colour that stands out from the
  background.
- **One arm:** use the same arm (your choice) for every clip.

## Every clip, the same way

1. Press record and **stand still for 2 seconds**, arm in the starting
   position. (The software calibrates on this still moment.)
2. Do the reps, **pausing briefly in the starting position between
   reps**. Count them; the number matters.
3. Stand still for 2 seconds, then stop recording.

If you lose count or step out of the picture, just record that clip
again.

## Exercise 1: shoulder abduction

Starting position: standing facing the camera, arm relaxed at your
side. A correct rep: raise the arm out sideways, elbow straight, to
about shoulder height or a little above, then lower it slowly. Torso
upright. About 2-3 seconds per rep.

| file name | reps | what to do |
|---|---|---|
| `abd-reference` | 3 | Your best correct form. |
| `abd-calibration` | 8 | Normal correct form. |
| `abd-correct` | 10 | Normal correct form. |
| `abd-lowarm` | 5 | Raise the arm only to about chest height. Everything else normal. |
| `abd-lean` | 5 | Lean your torso to the side, away from the raised arm, as you lift. Arm height normal. |
| `abd-elbow` | 5 | Bend your elbow clearly (about a right angle) while raising. Arm height normal. |
| `abd-fast` | 5 | Rushed: each rep up and down in under a second. Normal height. |

## Exercise 2: shoulder rotation

Starting position: standing facing the camera, upper arm out to the
side at shoulder height, elbow bent at a right angle, forearm pointing
**straight up**. Start every rotation clip this way. A correct rep:
rotate the forearm forward and down through a comfortable full arc, then
back up to pointing straight up. Keep the elbow bent and the
torso upright. About 2-3 seconds per rep.

| file name | reps | what to do |
|---|---|---|
| `rot-reference` | 3 | Your best correct form. |
| `rot-calibration` | 8 | Normal correct form. |
| `rot-correct` | 10 | Normal correct form. |
| `rot-smallarc` | 5 | Rotate through only about a third of your normal arc. |
| `rot-elbow` | 5 | Let the elbow open up, well past a right angle, while rotating. |
| `rot-lean` | 5 | Lean your torso to the side as you rotate. Normal arc. |
| `rot-fast` | 5 | Rushed: each rotation up and down in under a second. Normal arc. |

## Sending the videos

- Rename each video to the file name in the tables (the phone's
  extension, `.mp4` or `.mov`, is fine), e.g. `abd-lean.mp4`.
- Upload all 14 files to the shared folder you were given (Google
  Drive or similar) **as files**. Please don't send them through
  WhatsApp or similar apps, which shrink the video.
- Tell us your phone model and roughly how far away it was.

---

*For the project team:* ingest a volunteer's folder with
`python scripts/ingest_friend_clips.py <folder> --subject s02`, then
`python scripts/evaluate_own_clips.py --exercise shoulder_abduction --subject s02`
(and the same for `shoulder_rotation`).
