// Camera -> MediaPipe (this file) -> Python engine (worker.js) -> screen and voice.
// Local testing only: ?video=<path> plays a clip instead of the camera and skips the
// countdown; &step=<fps> goes through it frame by frame, so results do not depend on speed.
const VISION = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35"; // same version as the PC app
const EXERCISE = "shoulder_abduction";
const POSITION_HINT_EVERY_MS = 6000;
// The rep detector's limits are in frames and were set at about 30 frames/s, so faster
// cameras are thinned to that. See docs/web_app.md, "First phone test".
// Paced against a schedule, not "at least N ms since the last frame": an iPhone delivering
// 41 frames/s fell just under such a limit and was cut to 18.
const FRAME_INTERVAL_MS = 1000 / 30;
const EARLY_OK_MS = 4; // frames arrive a little unevenly
const CALIBRATE_BEFORE_GO_S = 3; // learn the rest position during the end of the countdown

const $ = (id) => document.getElementById(id);
const video = $("video"), overlay = $("overlay"), pen = overlay.getContext("2d");
const query = new URLSearchParams(location.search);
const clip = query.get("video");
const stepFps = Number(query.get("step")) || 0;
// CPU is the default: on an old PC graphics card (GeForce GT 710) GPU mode put the
// whole skeleton on the face, with no error, while CPU mode tracked it correctly.
const mode = query.get("mode") === "GPU" ? "GPU" : "CPU";

const newRun = () => ({ frames: 0, delivered: 0, startedAt: performance.now(), endedAt: null, poseMs: [], engineMs: [], roundTripMs: [], reps: [], discards: [], trace: [] });
let run = newRun();
const device = { loadS: null, camera: null };
window.testRun = () => run;

// off -> preview -> countdown -> (position) -> exercise -> done -> countdown ...
let phase = "off", landmarker, stream = null, target = [0, 0], goAt = 0, lastCount = null, lastHintAt = 0, wasCalibrating = true, warmState = null;

const build = new URL(import.meta.url).search; // "?v=<hash>", added by scripts/build_web.py
const VERSION = `5 (${build.slice(3) || "unbuilt"})`;
$("version").textContent = `Version ${VERSION}`;
const worker = new Worker(`worker.js${build}`, { type: "module" });
let waiting = null;
worker.onmessage = ({ data }) => {
  const { resolve, reject } = waiting;
  waiting = null;
  data.type === "error" ? reject(new Error(data.message)) : resolve(data);
};
worker.onerror = (event) => waiting?.reject(new Error(event.message || "worker failed to load"));
const ask = (message) => new Promise((resolve, reject) => { waiting = { resolve, reject }; worker.postMessage(message); });

const median = (list) => list.length ? [...list].sort((a, b) => a - b)[Math.floor(list.length / 2)] : null;
const show = (value, digits = 1) => value == null ? "-" : value.toFixed(digits);
const say = (text) => { $("message").textContent = text; };

function speak(text) {
  if (!$("voice").checked || !window.speechSynthesis) return;
  speechSynthesis.cancel(); // a late cue is worse than none
  const cue = new SpeechSynthesisUtterance(text);
  cue.lang = "en";
  speechSynthesis.speak(cue);
}

function setPhase(next) {
  phase = next;
  $("main").textContent = { off: "Start camera", preview: "Start exercise", done: "Start again" }[next] ?? "Stop";
  $("main").disabled = !landmarker;
  $("off").disabled = next === "off";
  $("big").hidden = !["countdown", "exercise", "done"].includes(next);
  $("gauge").hidden = next !== "exercise";
}

function report() {
  const seconds = ((run.endedAt ?? performance.now()) - run.startedAt) / 1000;
  const fps = run.frames ? run.frames / seconds : null;
  $("stats").textContent = [
    `Speed: ${show(fps)} camera frames/s used (at least 15 needed, 30 is ideal), ${show(run.delivered / seconds)} delivered by the camera`,
    `Body tracking: ${show(median(run.poseMs))} ms per frame (${mode} mode)`,
    `Python engine: ${show(median(run.engineMs))} ms per frame (${show(median(run.roundTripMs))} ms with messaging)`,
    `Loading took: ${show(device.loadS)} s   Frames: ${run.frames}   Camera: ${device.camera ?? "-"}`,
    `Browser: ${navigator.userAgent}`,
  ].join("\n");
  $("reps").textContent = [
    ...run.reps.map((r) => `Rep ${r.number}: ${r.status.toUpperCase()}  peak ${r.peak_deg.toFixed(1)} deg, ${r.duration_s.toFixed(1)} s, ${r.frames} frames  ${r.message}`),
    ...run.discards.map((d) => `Not counted at ${d.t.toFixed(1)} s (${d.reason_code}): ${d.message}`),
  ].join("\n") || "No reps yet.";
}

function draw(points) {
  if (overlay.width !== video.videoWidth || overlay.height !== video.videoHeight) {
    overlay.width = video.videoWidth; overlay.height = video.videoHeight;
  }
  pen.clearRect(0, 0, overlay.width, overlay.height);
  if (!points) return;
  pen.strokeStyle = "#3ddc84";
  pen.lineWidth = Math.max(3, overlay.width / 160);
  const xy = (i) => [points[i].x * overlay.width, points[i].y * overlay.height];
  for (const [a, b] of [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24]]) {
    pen.beginPath(); pen.moveTo(...xy(a)); pen.lineTo(...xy(b)); pen.stroke();
  }
}

async function createLandmarker(model) {
  const { FilesetResolver, PoseLandmarker } = await import(`${VISION}/vision_bundle.mjs`);
  const files = await FilesetResolver.forVisionTasks(`${VISION}/wasm`);
  // No silent GPU -> CPU fallback: a phone test must say which mode it really measured.
  return PoseLandmarker.createFromOptions(files, {
    baseOptions: {
      modelAssetPath: `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_${model}/float16/latest/pose_landmarker_${model}.task`,
      delegate: mode,
    },
    runningMode: "VIDEO", minPoseDetectionConfidence: 0.5, minTrackingConfidence: 0.5,
  });
}

// Gives each NEW camera frame once. Polling the screen refresh instead processed some
// frames twice. The camera is listened to all the time, so a frame that arrives while the
// previous one is still being processed is used next instead of being lost, which halved
// the speed. Returns the frame's arrival time, or null after 2 s without one (this lets
// the loop notice that the camera was turned off).
let arrivedAt = null, wake = null, listening = 0;
function listen() {
  const id = ++listening;
  const onFrame = () => {
    if (id !== listening) return;
    arrivedAt = performance.now();
    run.delivered += 1;
    wake?.();
    video.requestVideoFrameCallback(onFrame);
  };
  if (video.requestVideoFrameCallback) return void video.requestVideoFrameCallback(onFrame);
  let seen = -1; // older browsers: watch for the video time to change
  const poll = () => {
    if (id !== listening) return;
    if (video.currentTime !== seen) { seen = video.currentTime; arrivedAt = performance.now(); run.delivered += 1; wake?.(); }
    requestAnimationFrame(poll);
  };
  poll();
}

async function nextFrame() {
  if (stepFps) {
    const seeked = new Promise((resolve) => video.addEventListener("seeked", resolve, { once: true }));
    video.currentTime = (run.frames + 0.5) / stepFps; // middle of the frame, away from its edges
    await seeked;
    return performance.now();
  }
  if (arrivedAt === null) {
    await new Promise((resolve) => { const timer = setTimeout(resolve, 2000); wake = () => { clearTimeout(timer); resolve(); }; });
    wake = null;
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0)); // let the page repaint and taps through
  }
  const arrived = arrivedAt;
  arrivedAt = null;
  return arrived;
}

const startEngine = () => ask({ type: "start", exercise: EXERCISE, side: "auto" });

// ready: the engine already learned the rest position during the countdown.
async function beginExercise(ready = false) {
  if (!ready) await startEngine();
  run = newRun();
  wasCalibrating = !ready;
  $("actual").value = "";
  setPhase("exercise");
  $("big").textContent = "0";
  speak(ready ? "Go. Raise one arm to shoulder height, then lower it." : "Not yet. Arms down, hold still.");
}

// Last seconds of the countdown: returns true once the rest position is known. Any
// movement after that (still walking into place) starts the learning again.
async function warmUp(values, t) {
  if (warmState === null) await startEngine();
  const { result } = await ask({ type: "frame", values, t });
  warmState = result.state;
  if (warmState === "MOVING" || result.rep || result.discard) warmState = null;
  return warmState === "RESTING";
}

function finish() {
  run.endedAt = performance.now();
  const good = run.reps.filter((r) => r.status === "pass").length;
  setPhase("done");
  say(`Finished: ${run.reps.length} counted, ${good} good. Enter the reps you really did, then press Copy results.`);
  speak(`Finished. ${run.reps.length} counted, ${good} good.`);
  report();
}

async function beforeExercise(values, now, t) {
  const { ok, message } = await ask({ type: "position", values, exercise: EXERCISE });
  if (phase === "preview") return say(ok ? `${message} Press Start exercise.` : message);
  if (phase === "countdown") {
    const left = Math.ceil((goAt - now) / 1000);
    const ready = left <= CALIBRATE_BEFORE_GO_S && await warmUp(values, t);
    if (phase !== "countdown") return; // cancelled while the engine was busy
    if (left > 0) {
      say(ok ? "Get into place, arms down. Wait for Go." : message);
      $("big").textContent = left;
      if (left !== lastCount && (left <= 5 || left % 5 === 0)) speak(String(left));
      lastCount = left;
      return;
    }
    if (ok) return beginExercise(ready);
    setPhase("position");
  }
  if (phase === "position") { // countdown over, but not in view yet: wait instead of miscounting
    if (ok) return beginExercise();
    say(message);
    if (now - lastHintAt > POSITION_HINT_EVERY_MS) { speak(message); lastHintAt = now; }
  }
}

async function duringExercise(values, t) {
  const asked = performance.now();
  const { result, engineMs } = await ask({ type: "frame", values, t });
  run.engineMs.push(engineMs);
  run.roundTripMs.push(performance.now() - asked);
  run.frames += 1;
  if (phase !== "exercise") return; // stopped while the engine was busy
  run.trace.push(result.angle_deg);
  const calibrating = result.state === "CALIBRATING";
  if (wasCalibrating && !calibrating) speak("Go. Raise one arm to shoulder height, then lower it.");
  wasCalibrating = calibrating;
  if (result.discard) run.discards.push({ ...result.discard, t: (performance.now() - run.startedAt) / 1000 });
  if (result.angle_deg != null) $("needle").style.left = `${Math.min(100, result.angle_deg / 1.8)}%`;
  if (result.rep) {
    run.reps.push(result.rep);
    $("big").textContent = result.reps;
    speak(`${result.reps}. ${result.rep.say}`);
  }
  const last = run.reps.at(-1);
  const visible = result.angle_deg != null;
  say(visible && last && result.state === "RESTING" ? `Rep ${last.number}: ${last.say}` : result.message);
  if (result.rep || run.frames % 15 === 0) report();
  const goal = clip ? 0 : Number($("goal").value);
  if (goal && result.reps >= goal) finish();
}

let loopId = 0; // turning the camera off and quickly on again must not leave two loops running
async function loop() {
  const id = ++loopId;
  let lastStamp = 0, dueAt = -Infinity;
  while (phase !== "off" && id === loopId) {
    if (clip && (stepFps ? (run.frames + 0.5) / stepFps >= video.duration : video.ended)) return finish();
    const arrived = await nextFrame();
    const now = performance.now();
    if (phase === "off" || id !== loopId) break;
    if (arrived === null || video.readyState < 2 || (!stepFps && arrived < dueAt - EARLY_OK_MS)) continue;
    dueAt = Math.max(dueAt + FRAME_INTERVAL_MS, arrived);
    lastStamp = stepFps ? lastStamp + 33 : Math.max(lastStamp + 1, Math.round(now)); // must increase
    const pose = landmarker.detectForVideo(video, lastStamp);
    if (phase === "exercise") run.poseMs.push(performance.now() - now);
    draw(pose.landmarks[0]);
    const world = pose.worldLandmarks[0];
    const values = world ? Float64Array.from(world.flatMap((p) => [p.x, p.y, p.z, p.visibility])) : null;
    const t = stepFps ? run.frames / stepFps : clip ? video.currentTime : arrived / 1000;
    if (phase === "exercise") {
      await duringExercise(values, t);
    } else if (phase !== "done") {
      await beforeExercise(values, now, t);
    }
  }
}

async function cameraOn() {
  $("main").disabled = true;
  if (clip) {
    video.src = URL.createObjectURL(await (await fetch(clip)).blob()); // a blob can always seek
  } else {
    stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } } });
    video.srcObject = stream;
  }
  $("view").classList.toggle("mirror", !clip);
  await video.play();
  if (stepFps) video.pause(); else listen();
  device.camera = `${video.videoWidth}x${video.videoHeight}`;
  $("guide").open = false;
  navigator.wakeLock?.request("screen").catch(() => {}); // keep the phone awake; optional
  if (clip) await beginExercise(); else setPhase("preview");
  await loop();
}

function cameraOff() {
  if (phase === "exercise") finish();
  stream?.getTracks().forEach((track) => track.stop());
  stream = null;
  video.pause();
  setPhase("off");
}

function fail(error) {
  stream?.getTracks().forEach((track) => track.stop());
  stream = null;
  setPhase("off");
  say(`Problem: ${error.message}`);
}

$("main").onclick = () => {
  if (phase === "off") return void cameraOn().catch(fail);
  if (phase === "exercise") return finish();
  if (phase === "countdown" || phase === "position") return setPhase("preview");
  // Speaking inside the tap also unlocks voice on iPhones.
  const delay = Number($("delay").value);
  goAt = performance.now() + delay * 1000;
  lastCount = null;
  lastHintAt = 0;
  warmState = null;
  setPhase("countdown");
  $("big").textContent = delay;
  speak("Get into place.");
};
$("off").onclick = cameraOff;
$("mode").textContent = `Switch to ${mode === "CPU" ? "GPU" : "CPU"} mode`;
$("mode").onclick = () => { query.set("mode", mode === "CPU" ? "GPU" : "CPU"); location.search = query; };
let askedForActual = false;
$("copy").onclick = async () => {
  if (!$("actual").value && !askedForActual) { // ask once; a second press copies anyway
    askedForActual = true;
    say("First type how many reps you really did, then press Copy results again.");
    return $("actual").focus();
  }
  askedForActual = false;
  report();
  // Every frame's angle, so a miscount can be replayed through the detector. Numbers only, no video.
  const trace = run.trace.map((a) => a == null ? "-" : Math.round(a)).join(" ");
  const text = [`cvPhysio web test ${VERSION}   Reps really done: ${$("actual").value || "not entered"}   Counted: ${run.reps.length}`,
    $("reps").textContent, $("stats").textContent, `Arm angle, every frame: ${trace}`].join("\n");
  try { await navigator.clipboard.writeText(text); $("copy").textContent = "Copied"; }
  catch { $("copy").textContent = "Copy failed: take a screenshot"; }
  setTimeout(() => { $("copy").textContent = "Copy results"; }, 3000);
};

try {
  const began = performance.now();
  const pose = await (await fetch(`config/pose.json${build}`)).json();
  if (pose.landmark_space !== "world") throw new Error("this page supports only world landmarks");
  const [made] = await Promise.all([createLandmarker(pose.pose_model), ask({ type: "init" })]);
  target = (await ask({ type: "target", exercise: EXERCISE })).range;
  $("zone").style.left = `${target[0] / 1.8}%`;
  $("zone").style.width = `${(target[1] - target[0]) / 1.8}%`;
  landmarker = made;
  device.loadS = (performance.now() - began) / 1000;
  setPhase("off");
  say("Ready. Press Start camera.");
} catch (error) { fail(error); }
report();
