// Step 1 speed test: camera -> MediaPipe (this file) -> Python engine (worker.js).
// Local testing only: ?video=<path> plays a clip instead of the camera, and
// &step=<fps> goes through it frame by frame, so results do not depend on speed.
const VISION = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35"; // same version as the PC app
const $ = (id) => document.getElementById(id);
const video = $("video"), overlay = $("overlay"), pen = overlay.getContext("2d");
const query = new URLSearchParams(location.search);
const clip = query.get("video");
const stepFps = Number(query.get("step")) || 0;
// CPU is the default: on an old PC graphics card (GeForce GT 710) GPU mode put the
// whole skeleton on the face, with no error, while CPU mode tracked it correctly.
const mode = query.get("mode") === "GPU" ? "GPU" : "CPU";
const stats = { loadS: null, delegate: null, camera: null, frames: 0, startedAt: 0, poseMs: [], engineMs: [], roundTripMs: [], waitMs: [], reps: [], discards: [] };
window.testStats = stats;

const worker = new Worker("worker.js", { type: "module" });
let waiting = null;
worker.onmessage = ({ data }) => {
  const { resolve, reject } = waiting;
  waiting = null;
  data.type === "error" ? reject(new Error(data.message)) : resolve(data);
};
worker.onerror = (event) => waiting?.reject(new Error(event.message || "worker failed to load"));
const ask = (message) => new Promise((resolve, reject) => { waiting = { resolve, reject }; worker.postMessage(message); });

const median = (list) => list.length ? [...list].sort((a, b) => a - b)[Math.floor(list.length / 2)] : null;
const show = (value, digits = 1) => value === null ? "-" : value.toFixed(digits);
let landmarker, running = false, stream = null;

function report() {
  const seconds = (performance.now() - stats.startedAt) / 1000;
  const fps = running && stats.frames ? stats.frames / seconds : stats.finalFps ?? null;
  $("stats").textContent = [
    `Speed: ${show(fps)} frames/s (we need at least 15)`,
    `Body tracking: ${show(median(stats.poseMs))} ms per frame (${stats.delegate ?? "-"} mode)`,
    `Python engine: ${show(median(stats.engineMs))} ms per frame (${show(median(stats.roundTripMs))} ms with messaging)`,
    `Waiting for the next camera frame: ${show(median(stats.waitMs))} ms`,
    `Loading took: ${show(stats.loadS)} s`,
    `Frames: ${stats.frames}   Camera: ${stats.camera ?? "-"}`,
    `Browser: ${navigator.userAgent}`,
  ].join("\n");
  $("reps").textContent = [
    ...stats.reps.map((r) => `Rep ${r.number}: ${r.status.toUpperCase()}  peak ${r.peak_deg.toFixed(1)} deg, ${r.duration_s.toFixed(1)} s, ${r.frames} frames  ${r.message}`),
    ...stats.discards.map((d) => `Not counted (${d.reason_code}): ${d.message}`),
  ].join("\n") || "No reps yet.";
}

function draw(points) {
  if (overlay.width !== video.videoWidth) { overlay.width = video.videoWidth; overlay.height = video.videoHeight; }
  pen.clearRect(0, 0, overlay.width, overlay.height);
  if (!points) return;
  pen.strokeStyle = pen.fillStyle = "#3ddc84";
  pen.lineWidth = Math.max(3, overlay.width / 160);
  const xy = (i) => [points[i].x * overlay.width, points[i].y * overlay.height];
  for (const [a, b] of [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24]]) {
    pen.beginPath(); pen.moveTo(...xy(a)); pen.lineTo(...xy(b)); pen.stroke();
  }
}

async function createLandmarker(model) {
  const { FilesetResolver, PoseLandmarker } = await import(`${VISION}/vision_bundle.mjs`);
  const files = await FilesetResolver.forVisionTasks(`${VISION}/wasm`);
  const options = (delegate) => ({
    baseOptions: {
      modelAssetPath: `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_${model}/float16/latest/pose_landmarker_${model}.task`,
      delegate,
    },
    runningMode: "VIDEO", minPoseDetectionConfidence: 0.5, minTrackingConfidence: 0.5,
  });
  // No silent fallback: a phone test must say which mode it really measured.
  stats.delegate = mode;
  return PoseLandmarker.createFromOptions(files, options(mode));
}

async function loop() {
  let lastTime = -1, lastStamp = 0, waitingSince = performance.now();
  while (running) {
    if (stepFps) {
      const target = (stats.frames + 0.5) / stepFps; // middle of the frame, away from its edges
      if (target >= video.duration) return stop("Clip finished.");
      const seeked = new Promise((resolve) => video.addEventListener("seeked", resolve, { once: true }));
      video.currentTime = target;
      await seeked;
    } else {
      await new Promise(requestAnimationFrame);
    }
    if (clip && !stepFps && video.ended) return stop("Clip finished.");
    if (!running || video.readyState < 2 || video.currentTime === lastTime) continue;
    lastTime = video.currentTime;
    const now = performance.now();
    stats.waitMs.push(now - waitingSince);
    const stamp = stepFps ? stats.frames * 33 + 1 : Math.max(lastStamp + 1, Math.round(now)); // VIDEO mode needs increasing values
    lastStamp = stamp;
    const pose = landmarker.detectForVideo(video, stamp);
    stats.poseMs.push(performance.now() - now);
    const world = pose.worldLandmarks[0];
    const values = world ? Float64Array.from(world.flatMap((p) => [p.x, p.y, p.z, p.visibility])) : null;
    draw(pose.landmarks[0]);
    const asked = performance.now();
    const { result, engineMs } = await ask({ type: "frame", values, t: stepFps ? stats.frames / stepFps : clip ? lastTime : now / 1000 });
    stats.engineMs.push(engineMs);
    stats.roundTripMs.push(performance.now() - asked);
    stats.frames += 1;
    if (result.rep) stats.reps.push(result.rep);
    if (result.discard) stats.discards.push(result.discard);
    if (running) $("message").textContent = `${result.reps} reps. ${result.message}`;
    if (stats.frames % 10 === 0) report();
    waitingSince = performance.now();
  }
}

function stop(text = "Stopped. Press Copy results and send them.") {
  if (!running) return;
  stats.finalFps = stats.frames / ((performance.now() - stats.startedAt) / 1000);
  running = false;
  video.pause();
  stream?.getTracks().forEach((track) => track.stop());
  $("message").textContent = text;
  $("start").disabled = false; $("stop").disabled = true;
  report();
}

async function start() {
  $("start").disabled = true;
  try {
    if (clip) { video.src = URL.createObjectURL(await (await fetch(clip)).blob()); } // a blob can always seek
    else {
      stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } } });
      video.srcObject = stream;
    }
    $("view").classList.toggle("mirror", !clip);
    await video.play();
    if (stepFps) video.pause();
    stats.camera = `${video.videoWidth}x${video.videoHeight}`;
    await ask({ type: "start", exercise: "shoulder_abduction", side: "auto" });
    Object.assign(stats, { frames: 0, poseMs: [], engineMs: [], roundTripMs: [], waitMs: [], reps: [], discards: [], startedAt: performance.now() });
    running = true;
    $("stop").disabled = false;
    await loop();
  } catch (error) { fail(error); }
}

function fail(error) {
  running = false;
  stream?.getTracks().forEach((track) => track.stop());
  $("message").textContent = `Problem: ${error.message}`;
  $("start").disabled = !landmarker; $("stop").disabled = true;
}

$("mode").textContent = `Switch to ${mode === "CPU" ? "GPU" : "CPU"} mode`;
$("mode").onclick = () => { query.set("mode", mode === "CPU" ? "GPU" : "CPU"); location.search = query; };
$("start").onclick = start;
$("stop").onclick = () => stop();
$("copy").onclick = async () => {
  const text = `${$("stats").textContent}\n${$("reps").textContent}`;
  try { await navigator.clipboard.writeText(text); $("copy").textContent = "Copied"; }
  catch { $("copy").textContent = "Copy failed: take a screenshot"; }
};

try {
  const began = performance.now();
  const pose = await (await fetch("config/pose.json")).json();
  if (pose.landmark_space !== "world") throw new Error("this page supports only world landmarks");
  [landmarker] = await Promise.all([createLandmarker(pose.pose_model), ask({ type: "init" })]);
  stats.loadS = (performance.now() - began) / 1000;
  $("message").textContent = "Ready. Press Start camera.";
  $("start").disabled = false;
} catch (error) { fail(error); }
report();
