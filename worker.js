// Runs the Python engine off the main thread, so the camera view stays smooth.
// A module worker: this Pyodide version fails to load through importScripts().
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

let pyodide, processJson, positionJson;

async function init() {
  pyodide = await loadPyodide();
  await pyodide.loadPackage("numpy");
  const files = await (await fetch(`files.json${self.location.search}`)).json();
  await Promise.all(files.map(async (path) => {
    const response = await fetch(path + self.location.search);
    if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
    const text = await response.text();
    pyodide.FS.mkdirTree(path.split("/").slice(0, -1).join("/") || ".");
    pyodide.FS.writeFile(path, text);
  }));
  pyodide.runPython("import sys; sys.path.insert(0, '.'); import engine");
  processJson = pyodide.runPython(
    "lambda v, t: engine.process_json(None if v is None else v.to_py().tolist(), t)");
  positionJson = pyodide.runPython(
    "lambda v, exercise: engine.position_json(None if v is None else v.to_py().tolist(), exercise)");
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "init") {
      await init();
      postMessage({ type: "ready" });
    } else if (data.type === "start") {
      pyodide.globals.get("engine").start(data.exercise, data.side);
      postMessage({ type: "started" });
    } else if (data.type === "target") {
      const range = pyodide.globals.get("engine").target_range(data.exercise);
      postMessage({ type: "target", range: range.toJs() });
      range.destroy();
    } else if (data.type === "position") {
      postMessage({ type: "position", ...JSON.parse(positionJson(data.values ?? undefined, data.exercise)) });
    } else if (data.type === "frame") {
      const began = performance.now();
      // null would reach Python as JsNull, not None, so send undefined instead.
      const result = JSON.parse(processJson(data.values ?? undefined, data.t));
      postMessage({ type: "result", result, engineMs: performance.now() - began });
    }
  } catch (error) {
    postMessage({ type: "error", message: String(error) });
  }
};
