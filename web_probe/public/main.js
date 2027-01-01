import { BONES, handFeature } from "./pipeline.js";

const $ = (id) => document.getElementById(id);
const MODES = {
  wasm1: { file: "ort.wasm.min.mjs", ep: "wasm", threads: 1 },
  wasm4: { file: "ort.wasm.min.mjs", ep: "wasm", threads: 4 },
  webgpu: { file: "ort.webgpu.min.mjs", ep: "webgpu", threads: 1 },
};
const params = new URLSearchParams(location.search);
const mode = MODES[params.get("mode")] ? params.get("mode") : "wasm1";
const MEASURE_SECS = Number(params.get("secs")) || 60;
const TARGET_FPS = 7;

const report = {
  mode,
  userAgent: navigator.userAgent,
  crossOriginIsolated: self.crossOriginIsolated,
  cores: navigator.hardwareConcurrency,
  errors: [],
};

// ===== 推論(Worker)=====

const worker = new Worker("worker.js", { type: "module" });
const waiting = new Map();
let nextId = 0;
worker.onmessage = ({ data: { id, result, error } }) => {
  const w = waiting.get(id);
  waiting.delete(id);
  clearTimeout(w?.timer);
  if (error) w?.reject(new Error(error));
  else w?.resolve(result);
};
worker.onerror = (e) => showError(`Worker のエラー: ${e.message}`);

/** Worker に頼んで返事を待つ。返事が無いまま固まったら、黙って待ち続けずエラーにする */
function callWorker(message, transfer, timeoutSecs) {
  const id = nextId++;
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`推論が ${timeoutSecs} 秒間応答しません`)), timeoutSecs * 1000);
    waiting.set(id, { resolve, reject, timer });
    worker.postMessage({ id, ...message }, transfer);
  });
}
/** 1 フレームを処理する。画素のメモリはコピーせず Worker へ渡し切る */
const runPipeline = (rgba, w, h) => callWorker({ frame: { rgba, w, h } }, [rgba.buffer], 20);

// ===== 表示 =====

function showError(e) {
  const text = `${e?.name ?? "Error"}: ${e?.message ?? e}`;
  report.errors.push(text);
  $("error").hidden = false;
  $("error").textContent = report.errors.join("\n");
  showReport();
}
addEventListener("error", (e) => showError(e.error ?? e.message));
addEventListener("unhandledrejection", (e) => showError(e.reason));

function showReport() {
  $("report").textContent = JSON.stringify(report, null, 2);
  $("copy").disabled = false;
}

function table(head, rows) {
  const t = document.createElement("table");
  for (const [i, cells] of [head, ...rows].entries()) {
    const tr = t.insertRow();
    for (const c of cells) {
      const cell = document.createElement(i ? "td" : "th");
      cell.textContent = c;
      tr.append(cell);
    }
  }
  const box = document.createElement("div");
  box.className = "scroll";
  box.append(t);
  return box;
}

/** 計測値を Mac(web_probe/results/)へ保存する */
async function save(kind, body) {
  try {
    const r = await fetch(`result?kind=${kind}`, { method: "POST", body: JSON.stringify(body) });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    $("saved").textContent = `Mac に保存しました: web_probe/results/${await r.text()}`;
  } catch (e) {
    $("saved").textContent = `Mac に保存できませんでした(${e.message})。コピーを使ってください`;
  }
}

// ===== 準備 =====

async function load() {
  const { file, ep, threads } = MODES[mode];
  // 黙って別の方式に落ちると比較にならないので、使えないときはエラーにする
  if (threads > 1 && !self.crossOriginIsolated) {
    throw new Error("複数スレッドが使えません(crossOriginIsolated が false)");
  }
  if (ep === "webgpu" && !(await navigator.gpu?.requestAdapter())) {
    throw new Error("このブラウザでは WebGPU が使えません");
  }
  $("status").textContent = "モデルを読み込み中";
  const t0 = performance.now();
  Object.assign(report, await callWorker({ load: { file, ep, threads } }, [], 60));
  report.loadMs = Math.round(performance.now() - t0);
  $("status").textContent = `準備完了(読み込み ${(report.loadMs / 1000).toFixed(1)} 秒)`;
  $("camera").disabled = false;
  $("compare").disabled = false;
  showReport();
}

// ===== カメラ =====

const work = document.createElement("canvas");
const workCtx = work.getContext("2d", { willReadFrequently: true });

/** 学習データと同じ 3:2(1620x1080)になるよう中央を切り出し、画素を返す */
function grab(video) {
  const vw = video.videoWidth, vh = video.videoHeight;
  const w = Math.min(vw, Math.round(vh * 1.5)), h = Math.min(vh, Math.round(vw / 1.5));
  if (work.width !== w || work.height !== h) {
    work.width = w;
    work.height = h;
  }
  workCtx.drawImage(video, (vw - w) >> 1, (vh - h) >> 1, w, h, 0, 0, w, h);
  return { rgba: workCtx.getImageData(0, 0, w, h).data, w, h };
}

function draw(hands, w, h) {
  const c = $("overlay");
  if (c.width !== w || c.height !== h) {
    c.width = w;
    c.height = h;
  }
  const g = c.getContext("2d");
  g.clearRect(0, 0, w, h);
  g.lineWidth = w / 250;
  for (const hand of hands) {
    g.strokeStyle = hand.handedness >= 0.5 ? "#4fc3f7" : "#ffb74d";
    g.beginPath();
    for (const [a, b] of BONES) {
      g.moveTo(hand.points[a][0], hand.points[a][1]);
      g.lineTo(hand.points[b][0], hand.points[b][1]);
    }
    g.stroke();
  }
}

/** 新しい映像フレームだけを処理するための番号(同じフレームを 2 度処理して fps を水増ししない) */
const frames = { latest: 0, done: 0, wake: null };
function watchFrames(video) {
  const tick = () => {
    frames.latest++;
    frames.wake?.();
    video.requestVideoFrameCallback(tick);
  };
  video.requestVideoFrameCallback(tick);
}
async function nextFrame() {
  if (frames.latest === frames.done) await new Promise((r) => (frames.wake = r));
  frames.wake = null;
  frames.done = frames.latest;
}

let recording = null; // 60 秒計測中だけ { start, rows }

async function startCamera() {
  $("camera").disabled = true;
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { facingMode: "user", width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 30 } },
  });
  const video = $("video");
  video.srcObject = stream;
  await video.play();
  watchFrames(video);
  $("stage").hidden = false;
  $("measure").disabled = false;
  navigator.wakeLock?.request("screen").catch(() => {});
  stream.getVideoTracks()[0].addEventListener("ended", () => showError("カメラが止まりました"));

  let prev = null;
  const recent = [];
  for (;;) {
    await nextFrame();
    const start = performance.now();
    const { rgba, w, h } = grab(video);
    const read = performance.now() - start;
    const { hands, timing } = await runPipeline(rgba, w, h);
    const busy = performance.now() - start;
    draw(hands, w, h);

    // interval = 前のフレームの処理開始からの間隔。カメラ待ちも含む、実際の処理間隔
    if (prev) {
      const row = { t: start, hands: Math.min(prev.hands, 2), interval: start - prev.start, ...prev.row };
      recent.push(row.interval);
      if (recent.length > 15) recent.shift();
      if (recording && prev.start >= recording.start) recording.rows.push(row);
    }
    prev = { start, hands: hands.length, row: { read, busy, ...timing } };
    report.camera = {
      video: `${video.videoWidth}x${video.videoHeight}`,
      crop: `${w}x${h}`,
      cameraFps: stream.getVideoTracks()[0].getSettings().frameRate,
    };

    const fps = 1000 / median(recent);
    const left = recording ? Math.ceil(MEASURE_SECS - (start - recording.start) / 1000) : null;
    const portrait = video.videoHeight > video.videoWidth ? " / 縦向きです。横向きにしてください" : "";
    $("live").textContent =
      `毎秒 ${fps ? fps.toFixed(1) : "-"} 回 / 手 ${hands.length} / 映像 ${report.camera.video} → ${w}x${h}${portrait}` +
      (left !== null ? ` / 残り ${Math.max(0, left)} 秒` : "");
    if (left !== null && left <= 0) finishMeasure();
  }
}

// ===== 速度の集計 =====

const sorted = (a) => [...a].sort((x, y) => x - y);
const quantile = (a, q) => (a.length ? sorted(a)[Math.min(a.length - 1, Math.floor(a.length * q))] : NaN);
const median = (a) => quantile(a, 0.5);
const round = (x, d = 1) => (Number.isFinite(x) ? Number(x.toFixed(d)) : null);
const STAGES = ["read", "palmPre", "palmInfer", "handPre", "handInfer", "busy"];

function finishMeasure() {
  const { rows, start } = recording;
  recording = null;
  $("measure").disabled = false;
  const groups = [0, 1, 2].map((n) => {
    const g = rows.filter((r) => r.hands === n);
    const iv = g.map((r) => r.interval);
    return {
      hands: n === 2 ? "2以上" : String(n),
      frames: g.length,
      fps: round(1000 / median(iv)),
      slowFps: round(1000 / quantile(iv, 0.9)), // 遅い方から 1 割の境目
      ms: Object.fromEntries(STAGES.map((s) => [s, round(median(g.map((r) => r[s])))])),
    };
  });
  // 発熱で落ちるかを見る: 両手が写ったフレームの、最初と最後の 1/4
  const both = rows.filter((r) => r.hands === 2);
  const part = (from, to) => {
    const iv = both.filter((r) => (r.t - start) / 1000 >= from && (r.t - start) / 1000 < to).map((r) => r.interval);
    return iv.length >= 10 ? round(1000 / median(iv)) : null;
  };
  const two = groups[2];
  const verdict =
    two.frames < 30 ? "判定できません(両手が写ったフレームが30枚未満)"
    : two.fps >= TARGET_FPS ? `目安を満たしています(両手で毎秒 ${two.fps} 回)`
    : `目安に届きません(両手で毎秒 ${two.fps} 回)`;
  report.speed = {
    secs: MEASURE_SECS, frames: rows.length, verdict, groups,
    bothHandsFps: { first: part(0, MEASURE_SECS / 4), last: part((MEASURE_SECS * 3) / 4, Infinity) },
    camera: report.camera,
  };

  const p = document.createElement("p");
  const { first, last } = report.speed.bothHandsFps;
  p.textContent = `${verdict}。両手の速度: 最初 ${first ?? "-"} → 最後 ${last ?? "-"} 回/秒`;
  $("speed").replaceChildren(
    p,
    table(
      ["手", "枚数", "回/秒", "遅い1割", "画素読出", "Palm前", "Palm推論", "Hand前", "Hand推論", "合計ms"],
      groups.map((g) => [g.hands, g.frames, g.fps ?? "-", g.slowFps ?? "-", ...STAGES.map((s) => g.ms[s] ?? "-")]),
    ),
  );
  showReport();
  save("speed", report);
}

// ===== Mac との一致 =====

async function loadReference() {
  const r = await fetch("reference/reference.json");
  if (!r.ok) return; // --with-reference なしで起動している
  $("match").hidden = false;
  return r.json();
}

/** 左右の手の有無("L" / "R" / "LR" / "-") */
const slots = (f) => (f.slice(0, 63).some(Boolean) ? "L" : "") + (f.slice(63).some(Boolean) ? "R" : "") || "-";

async function compare(reference) {
  $("compare").disabled = true;
  const tags = {};
  const diffs = [];
  const results = [];
  for (const take of reference.takes) {
    const sequence = [];
    const mismatch = [];
    let max = 0;
    for (const [i, name] of take.frames.entries()) {
      $("matchResult").textContent = `${take.name} ${i + 1}/${take.frames.length}`;
      const blob = await (await fetch(`reference/${name}`)).blob();
      const bmp = await createImageBitmap(blob, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
      const w = (work.width = bmp.width), h = (work.height = bmp.height);
      workCtx.drawImage(bmp, 0, 0);
      bmp.close();
      const { hands } = await runPipeline(workCtx.getImageData(0, 0, w, h).data, w, h);
      const mine = handFeature(hands, w, h), mac = take.sequence[i];
      sequence.push(mine);
      if (slots(mine) !== slots(mac)) {
        mismatch.push(`${i}枚目 Mac ${slots(mac)} / 端末 ${slots(mine)}`);
        continue;
      }
      if (slots(mac) === "-") continue;
      for (let k = 0; k < mac.length; k++) {
        if (mac[k] === 0 && mine[k] === 0) continue;
        const d = Math.abs(mac[k] - mine[k]);
        diffs.push(d);
        max = Math.max(max, d);
      }
    }
    tags[take.name] = { sequence, left_hand_coverage: cover(sequence, 0), right_hand_coverage: cover(sequence, 63) };
    results.push({ take: take.name, slots: take.sequence.map(slots).join(" "), mismatch, maxDiff: round(max, 6) });
  }
  const frames = results.length * reference.takes[0].frames.length;
  const wrong = results.reduce((n, r) => n + r.mismatch.length, 0);
  report.match = { frames, slotMismatch: wrong, medianDiff: round(median(diffs), 7), maxDiff: round(quantile(diffs, 1), 6), takes: results };

  const p = document.createElement("p");
  p.textContent = `左右の手の検出が Mac と同じ: ${frames - wrong}/${frames} 枚。座標の差(画面幅=1): 中央値 ${report.match.medianDiff} / 最大 ${report.match.maxDiff}`;
  $("matchResult").replaceChildren(
    p,
    table(["テイク", "食い違い", "座標の最大差"], results.map((r) => [r.take, r.mismatch.join("、") || "なし", r.maxDiff])),
  );
  $("compare").disabled = false;
  showReport();
  await save("match", report);
  // Mac の --predict-pose にそのまま渡せる pose dict
  await save("dict", { metadata: { ...reference.metadata, source: `web_probe ${mode}`, tag_count: results.length }, tags });
}
const cover = (seq, o) => seq.filter((f) => f.slice(o, o + 63).some(Boolean)).length / seq.length;

// ===== 起動 =====

$("mode").value = mode;
$("mode").onchange = (e) => {
  params.set("mode", e.target.value);
  location.search = params;
};
$("camera").onclick = () => startCamera().catch((e) => {
  showError(e);
  $("camera").disabled = false;
});
$("measure").onclick = () => {
  $("measure").disabled = true;
  recording = { start: performance.now(), rows: [] };
};
$("copy").onclick = async () => {
  await navigator.clipboard.writeText($("report").textContent);
  $("saved").textContent = "コピーしました";
};
const reference = await loadReference();
$("compare").onclick = () => compare(reference).catch(showError);
showReport();
await load().catch((e) => {
  $("status").textContent = "この方式では動きません";
  showError(e);
});
