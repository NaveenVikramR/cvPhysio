# Similar products and research, compared with cvPhysio

Written 2026-12-26 for the project review. It covers camera-based (computer
vision) physiotherapy products and research papers, and where cvPhysio stands
next to them.

**In short:** products like this already exist, and the commercial ones are
far ahead in exercise range and clinical use. cvPhysio can't claim that webcam
physio coaching is new. Its strengths are that it is open, explainable and
tested on people who weren't used for tuning.

**How far to trust this page:** it comes from a short web search, not a full
literature review. The "Read" column says how each source was read:

- **Page:** the source page was opened, at least in part.
- **Search:** only a search summary was seen. Read the full source before
  citing it.

## Products

Most product details are the companies' own claims.

| Product | Tracks with | What it offers | Public accuracy evidence found | Read |
|---|---|---|---|---|
| [Hinge Health TrueMotion][hinge] | Phone camera | 100+ body landmarks, live form feedback | No error figure on the page | Page |
| [Kaia Health][kaia] | Phone camera | Live audio and visual correction | Study with 24 patients (see Papers) | Page |
| [Kemtai][kemtai] | Phone, tablet or laptop camera | Live correction, reports for clinicians | [ALYN Hospital study][alyn] against motion capture. The page gives no error figures; the full report wasn't opened. ALYN also lists Kemtai in its own innovation portfolio | Page |
| [Exer Health][exer] | iPhone or iPad camera | Range of motion (including shoulder), rep counting, form correction | None on the app page | Page |
| [Sword Health][sword] | Wearable sensors, according to a competitor's article | AI guidance plus clinicians | Not checked; Sword's own site couldn't be read | Page (competitor's) |
| [Phyt.Health][phyt] (Pune, India) | Phone camera | Live feedback, remote monitoring by a physio | Company claims only | Search |

## Papers

| Paper | What they did | Result | Read |
|---|---|---|---|
| [Kaia app vs physiotherapists, 2021][kaia] | 24 patients with knee or hip osteoarthritis, 6 exercises, 2 physios | Agreement with the physios 82.8%; between the two physios 83.3%. Three authors work for Kaia | Page |
| [Action scoring system, 2025][scirep] | MediaPipe compared with a reference movement; includes shoulder abduction; 6 healthy adults | About 7.5% rep-count error | Page |
| [Physical therapy at home app, 2023][pereira] | MediaPipe compared with physiotherapists' videos | Validated against motion capture; figures not seen | Search |
| [Shoulder abduction angle, 2023][abduction] | MediaPipe + classical ML, 10 people, 6 camera angles, goniometer as the truth | R² 0.988, mean absolute percentage error 1.539% | Search |
| [Shoulder rotation angle, 2024][rotation] | MediaPipe + classical ML, 10 people, one front camera | Mean error 0.945 in the abstract, 1.464 in the discussion (taken as degrees). Random split of images, so it was tested on **the same people it was trained on** | Page |
| [Track-UL, 2026][trackul] | MediaPipe tool vs Kinovea video analysis, 27 people after stroke | Shoulder limits of agreement in the lab: −3.18° to 6.41° | Search |

## Where cvPhysio stands

| | Commercial products | cvPhysio |
|---|---|---|
| Exercises | Often many | 2; rotation doesn't work reliably on webcam yet (`docs/rotation_diagnosis.md`) |
| Hardware | Mostly just a camera | Just a webcam |
| Live voice and visual feedback | Common | Yes |
| Personal reference for each user | Not checked | Yes |
| Shows which rule failed | Not checked | Yes |
| Published angle error | None found in degrees | 6.28° average shoulder error: abduction, front view, 9,291 frames from evaluation subjects (`docs/review_before_after.md`) |
| Clinical testing | Some, such as Kaia | None |
| Physiotherapist involved | Usually | Not yet; the thresholds still need a physiotherapist's review |
| Code | Closed | Public |

**Don't rank these error figures against each other.** Each study used
different people, movements and ground truth. cvPhysio's 6.28° comes from
people who weren't used for tuning, which is a harder test than the 2024
rotation paper's.

### Our weak points

- Rotation isn't working reliably on webcam.
- Rep counting was exactly right in 2 of 8 evaluation recordings.
- Bent-elbow detection is too weak for a pass/fail rule, so it is advisory.
- No clinical testing, and small test groups.

## What we can say in the review

- **Position:** "An open, explainable, low-cost prototype for two shoulder
  exercises, tested on unseen people."
- **Avoid:** "first", "clinically validated", or "better than" any product.
- **The approach is an accepted one:** Kaia also combines body tracking with
  rules. The difference is that its tracking uses its own neural network,
  while cvPhysio uses MediaPipe.

## Ideas worth borrowing

These are suggestions, not planned work.

1. **Rotation:** the 2024 paper estimates the angle from a front camera using
   body measurements and classical ML, which fits this project's
   no-deep-learning rule. If tried here, it must be split by subject, never
   by image.
2. **Physiotherapist agreement test:** as in the Kaia study, ask one or two
   physiotherapists to mark reps right or wrong, then compare with the app.

[hinge]: https://www.hingehealth.com/resources/articles/truemotion-turning-a-phone-camera-into-a-3d-motion-lab/
[kaia]: https://pmc.ncbi.nlm.nih.gov/articles/PMC8317029
[kemtai]: https://kemtai.com/product/computer-vision-fitness
[alyn]: https://www.alyn.org/Kemtai-more-info
[exer]: https://apps.apple.com/lu/app/exer-health/id1505858367
[sword]: https://www.physitrack.com/en-gb/insights/hinge-health-vs-sword-health
[phyt]: https://yourstory.com/2021/12/pune-based-physiotherapy-startup-uses-technology-to-help-patients-recover-faster-and-reduce-medical-expenses
[scirep]: https://pmc.ncbi.nlm.nih.gov/articles/PMC12749503
[pereira]: https://pmc.ncbi.nlm.nih.gov/articles/PMC10781250
[abduction]: https://mdpi.com/1424-8220/23/14/6445
[rotation]: https://www.mdpi.com/1424-8220/24/9/2912
[trackul]: https://rehab.jmir.org/2026/1/e87128
