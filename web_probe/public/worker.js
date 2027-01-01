// 推論を画面とは別のスレッドで動かす。推論中も画面が止まらず、推論が固まっても画面にエラーを出せる。
//
// 複数スレッドの WASM は、Mac 上の WebKit 26(iPhone の Safari と同系統)で最初の推論から返ってこないことを
// 確認している(原因は未特定。onnxruntime-web 1.22.0 / 1.31.1 とも)。iPhone の実機でどうなるかは未確認。

import { HandPipeline } from "./pipeline.js";

let pipeline = null;

async function load({ file, ep, threads }) {
  const ort = await import(`./ort/${file}`);
  ort.env.wasm.wasmPaths = new URL("./ort/", import.meta.url).href;
  ort.env.wasm.numThreads = threads;
  const bytes = async (name) => {
    const r = await fetch(`models/${name}`);
    if (!r.ok) throw new Error(`${name} を読めません(HTTP ${r.status})`);
    return r.arrayBuffer();
  };
  const [palm, hand, anchors] = await Promise.all(["palm.onnx", "hand.onnx", "palm_anchors.bin"].map(bytes));
  const options = { executionProviders: [ep], graphOptimizationLevel: "all" };
  pipeline = new HandPipeline(
    ort,
    await ort.InferenceSession.create(palm, options),
    await ort.InferenceSession.create(hand, options),
    new Float32Array(anchors),
  );
  return { ortVersion: ort.env.versions?.web };
}

onmessage = async ({ data: { id, load: config, frame } }) => {
  try {
    postMessage({ id, result: config ? await load(config) : await pipeline.run(frame.rgba, frame.w, frame.h) });
  } catch (e) {
    postMessage({ id, error: `${e?.name ?? "Error"}: ${e?.message ?? e}` });
  }
};
