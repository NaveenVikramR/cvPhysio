# Collecting teammates' tests automatically

    phone page -> Google script -> your private Google Sheet -> evaluator on the PC

A teammate picks a numbered test, follows the voice, types how many reps they
really did and presses Send. The app's own count is hidden until then, so it
can't influence them.

| Part | File |
|---|---|
| The tests, their timing and the expected verdict | `web/tests.json` |
| The collector's address (not secret) | `web/collector.json` |
| Google script | `collector/Code.gs` |
| Evaluator | `scripts/evaluate_web_tests.py` |
| Downloaded tests and the read key (gitignored) | `data/web_tests/` |
| Reports (gitignored) | `results/web_tests/` |

## Set up once (about 10 minutes)

1. Open <https://sheets.new> and name the Sheet `cvPhysio tests`. Don't share it.
2. In that Sheet: **Extensions > Apps Script**.
3. Delete what is in the editor, paste all of `collector/Code.gs`, and save.
4. Choose **setup** next to the Run button and press **Run**. Google asks for
   permission. It may say the app isn't verified, because it is your own
   script: **Advanced > Go to (project name)**. The permission should cover only
   the spreadsheet the script is in. If it asks for all your files, stop.
5. The log now shows two keys:
   - the **team key**: goes at the end of the link you send to teammates;
   - the **read key**: save it in a new file `data/web_tests/read_key.txt` on the
     PC. Don't paste it in a chat or send it to anyone, because it can download
     every test.
6. **Deploy > New deployment**, type **Web app**, Execute as **Me**, Who has access
   **Anyone**. Press Deploy and copy the **Web app URL**.
   Check it in a private window: it must say `cvPhysio collector is running`.
   If a sign-in page appears, tick **Project Settings > Show "appsscript.json"
   manifest file in editor**, paste `collector/appsscript.json` over that file,
   save, and make a new deployment.
7. Put that URL in `web/collector.json`, then rebuild and publish the page.

If `Code.gs` changes later: paste it again, then **Deploy > Manage deployments >
Edit > New version**. A *new deployment* would change the address.

## Codes

| Codes | Who | Use |
|---|---|---|
| P01-P49 | development people | scored any time, used to fix the app |
| P50-P99 | held-out people | only counted until the final evaluation |

- Decide each person's code before they start, and keep it. The list of names
  stays out of this repo.
- The recording friend (`s02`) does not use the page.
- Healthy adults only.
- The held-out people are scored once (`--held-out`), after the code is frozen
  and that evaluation is pre-registered.

## Score

    python -m scripts.evaluate_web_tests --fetch

Every test is replayed through the current code, so running it again after a
change lists which tests got better or worse. The report also splits results by
test, person, device and speed.

## What the results can and can't show

- **Rep counting:** well supported. The voice sets when each rep happens and the
  tester confirms the number, so a missed and a false rep can't cancel out.
- **Verdicts:** weaker. A test asks for "too low", but nobody checks that it was.
- **Angles:** not at all. A phone gives no true angle to compare with.
- **Bent elbow:** the app gives a tip, not a fail, so this test shows how often
  the tip appears. The camera reads elbows 13-18 degrees too bent.
- **Slow reps:** a quick raise that is then held doesn't test them. The report
  marks such tests "NOT SLOW".
- The voice sets the pace, so these reps are more regular than free exercise.

## Delete someone's data

Delete their rows in the Sheet, and their files in `data/web_tests/`. Google
keeps old versions of a Sheet for a while (File > Version history).
