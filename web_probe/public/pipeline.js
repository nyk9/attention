// 手検出パイプライン(Palm 検出 → Hand ランドマーク → 126 次元特徴量)。
// pose_extractor/src/main.rs と triangle_resize.rs の移植。対応する Rust の関数名を各所に書いてある。
// 映像は RGBA(canvas の getImageData)で受けるので、画素の刻みは 4(Rust 側は RGB で 3)。

const PALM_SIZE = 192;
const PALM_SCORE_THRESHOLD = 0.5;
const PALM_NMS_THRESHOLD = 0.3;
const HAND_SIZE = 224;
const HAND_CROP_ENLARGE = 3.0;
const HAND_CROP_SHIFT_Y = -0.4;
const HAND_CONF_THRESHOLD = 0.5;
const POINTS = 21;

// ===== Palm の前処理 =====

/** 1 軸分の Triangle リサンプリング重み(triangle_axis) */
function triangleAxis(src, dst) {
  const ratio = Math.fround(src / dst);
  const support = Math.max(1, ratio);
  const left = new Int32Array(dst);
  const weights = [];
  for (let out = 0; out < dst; out++) {
    const c = (out + 0.5) * ratio;
    const l = Math.min(Math.max(Math.floor(c - support), 0), src - 1);
    const r = Math.min(Math.max(Math.ceil(c + support), l + 1), src);
    const ws = new Float32Array(r - l);
    let sum = 0;
    for (let i = l; i < r; i++) {
      const w = Math.max(0, 1 - Math.abs((i - (c - 0.5)) / support));
      ws[i - l] = w;
      sum += w;
    }
    for (let i = 0; i < ws.length; i++) ws[i] /= sum;
    left[out] = l;
    weights.push(ws);
  }
  return { left, weights };
}

/** フレーム全体を 192x192 にレターボックスする(preprocess_for_palm_roi の FullFrame) */
class PalmPreprocessor {
  constructor(w, h) {
    this.w = w;
    this.h = h;
    const ratio = Math.min(PALM_SIZE / w, PALM_SIZE / h);
    this.newW = Math.round(w * ratio);
    this.newH = Math.round(h * ratio);
    this.left = Math.floor((PALM_SIZE - this.newW) / 2);
    this.top = Math.floor((PALM_SIZE - this.newH) / 2);
    this.padLeft = this.left / ratio;
    this.padTop = this.top / ratio;
    this.scale = Math.max(w, h);
    this.ax = triangleAxis(w, this.newW);
    this.ay = triangleAxis(h, this.newH);
    this.acc = new Float32Array(w * 3);
  }

  run(rgba) {
    const { w, acc, ax, ay } = this;
    const data = new Float32Array(PALM_SIZE * PALM_SIZE * 3);
    for (let y = 0; y < this.newH; y++) {
      // 縦: 複数行の重み付き和
      acc.fill(0);
      const wy = ay.weights[y];
      for (let r = 0; r < wy.length; r++) {
        const k = wy[r];
        let s = (ay.left[y] + r) * w * 4;
        for (let d = 0; d < acc.length; d += 3, s += 4) {
          acc[d] += rgba[s] * k;
          acc[d + 1] += rgba[s + 1] * k;
          acc[d + 2] += rgba[s + 2] * k;
        }
      }
      // 横
      let o = ((y + this.top) * PALM_SIZE + this.left) * 3;
      for (let x = 0; x < this.newW; x++, o += 3) {
        const wx = ax.weights[x];
        let r = 0, g = 0, b = 0;
        for (let i = 0, p = ax.left[x] * 3; i < wx.length; i++, p += 3) {
          r += acc[p] * wx[i];
          g += acc[p + 1] * wx[i];
          b += acc[p + 2] * wx[i];
        }
        data[o] = Math.round(Math.min(255, r)) / 255;
        data[o + 1] = Math.round(Math.min(255, g)) / 255;
        data[o + 2] = Math.round(Math.min(255, b)) / 255;
      }
    }
    return data;
  }

  /** palm_norm_to_orig */
  toOrig(nx, ny) {
    return [nx * this.scale - this.padLeft, ny * this.scale - this.padTop];
  }
}

// ===== Palm の後処理 =====

function iou(a, b) {
  const iw = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const ih = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const area = (r) => Math.max(0, r[2] - r[0]) * Math.max(0, r[3] - r[1]);
  const inter = iw * ih;
  const union = area(a) + area(b) - inter;
  return union > 0 ? inter / union : 0;
}

/** palm_candidates_above + nms_palm_candidates */
function decodePalms(boxes, scores, anchors, pre) {
  if (scores.length * 2 !== anchors.length) {
    throw new Error(`アンカー数が合いません: score ${scores.length} / anchor ${anchors.length / 2}`);
  }
  const found = [];
  for (let i = 0; i < scores.length; i++) {
    const score = 1 / (1 + Math.exp(-scores[i]));
    if (score < PALM_SCORE_THRESHOLD) continue;
    const o = i * 18;
    const v = (k) => boxes[o + k] / PALM_SIZE;
    const ax = anchors[i * 2], ay = anchors[i * 2 + 1];
    const [x1, y1] = pre.toOrig(v(0) - v(2) / 2 + ax, v(1) - v(3) / 2 + ay);
    const [x2, y2] = pre.toOrig(v(0) + v(2) / 2 + ax, v(1) + v(3) / 2 + ay);
    const kps = [];
    for (let k = 0; k < 7; k++) kps.push(pre.toOrig(v(4 + k * 2) + ax, v(5 + k * 2) + ay));
    found.push({ score, box: [x1, y1, x2, y2], kps });
  }
  found.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const c of found) {
    if (!kept.some((k) => iou(k.box, c.box) > PALM_NMS_THRESHOLD)) kept.push(c);
  }
  return kept;
}

// ===== Hand の前処理 =====

/** 手首→中指の付け根が上を向くように回転して 224x224 に切り出す(preprocess_for_hand_landmark) */
function preprocessHand(rgba, w, h, palm) {
  const [x1, y1, x2, y2] = palm.box;
  const [wrist, , middle] = palm.kps;
  const raw = Math.PI / 2 - Math.atan2(-(middle[1] - wrist[1]), middle[0] - wrist[0]);
  const theta = raw - 2 * Math.PI * Math.floor((raw + Math.PI) / (2 * Math.PI));
  const cos = Math.cos(theta), sin = Math.sin(theta);
  const crop = Math.max(1, Math.max(x2 - x1, y2 - y1) * HAND_CROP_ENLARGE);
  const shift = HAND_CROP_SHIFT_Y * (y2 - y1);
  const cx = (x1 + x2) / 2 - sin * shift;
  const cy = (y1 + y2) / 2 + cos * shift;

  const data = new Float32Array(HAND_SIZE * HAND_SIZE * 3);
  let o = 0;
  for (let my = 0; my < HAND_SIZE; my++) {
    const dy = (my + 0.5) / HAND_SIZE - 0.5;
    for (let mx = 0; mx < HAND_SIZE; mx++, o += 3) {
      const dx = (mx + 0.5) / HAND_SIZE - 0.5;
      const x = crop * (cos * dx - sin * dy) + cx;
      const y = crop * (sin * dx + cos * dy) + cy;
      // 双線形サンプリング。画面の外は黒(sample_bilinear)
      const x0 = Math.floor(x), y0 = Math.floor(y);
      const fx = x - x0, fy = y - y0;
      let r = 0, g = 0, b = 0;
      for (let j = 0; j < 2; j++) {
        const yy = y0 + j;
        if (yy < 0 || yy >= h) continue;
        const wy = j ? fy : 1 - fy;
        for (let i = 0; i < 2; i++) {
          const xx = x0 + i;
          if (xx < 0 || xx >= w) continue;
          const k = wy * (i ? fx : 1 - fx);
          const p = (yy * w + xx) * 4;
          r += rgba[p] * k;
          g += rgba[p + 1] * k;
          b += rgba[p + 2] * k;
        }
      }
      data[o] = r / 255;
      data[o + 1] = g / 255;
      data[o + 2] = b / 255;
    }
  }
  return { data, crop, cos, sin, cx, cy };
}

/** モデル出力を元画像の座標へ戻す(run_hand_landmark) */
function decodeHand(ld, confidence, handedness, pre) {
  const points = [];
  for (let i = 0; i < POINTS; i++) {
    const dx = ld[i * 3] / HAND_SIZE - 0.5;
    const dy = ld[i * 3 + 1] / HAND_SIZE - 0.5;
    points.push([
      pre.crop * (pre.cos * dx - pre.sin * dy) + pre.cx,
      pre.crop * (pre.sin * dx + pre.cos * dy) + pre.cy,
      (ld[i * 3 + 2] * pre.crop) / HAND_SIZE,
    ]);
  }
  return { confidence, handedness, points };
}

/** 左手枠 [0..63] + 右手枠 [63..126] に入れる(frame_hand_feature)。z も幅で割る */
export function handFeature(hands, w, h) {
  const feature = new Array(POINTS * 6).fill(0);
  const filled = [false, false];
  const top = [...hands].sort((a, b) => b.confidence - a.confidence).slice(0, 2);
  for (const hand of top) {
    let slot = hand.handedness >= 0.5 ? 1 : 0;
    if (filled[slot]) slot = 1 - slot;
    if (filled[slot]) continue;
    filled[slot] = true;
    hand.points.forEach(([x, y, z], k) => {
      const o = slot * POINTS * 3 + k * 3;
      feature[o] = x / w;
      feature[o + 1] = y / h;
      feature[o + 2] = z / w;
    });
  }
  return feature;
}

// ===== 全体 =====

export class HandPipeline {
  /** ort: onnxruntime-web / palm, hand: InferenceSession / anchors: Float32Array */
  constructor(ort, palm, hand, anchors) {
    Object.assign(this, { ort, palm, hand, anchors });
    this.pre = null;
  }

  /** 1 フレームを処理する。timing は各段階のミリ秒 */
  async run(rgba, w, h) {
    if (!this.pre || this.pre.w !== w || this.pre.h !== h) this.pre = new PalmPreprocessor(w, h);
    const timing = { palmPre: 0, palmInfer: 0, handPre: 0, handInfer: 0 };
    let t = performance.now();
    const lap = (key) => {
      const now = performance.now();
      timing[key] += now - t;
      t = now;
    };

    const input = this.pre.run(rgba);
    lap("palmPre");
    const out = await this.palm.run({ input_1: new this.ort.Tensor("float32", input, [1, PALM_SIZE, PALM_SIZE, 3]) });
    lap("palmInfer");
    const palms = decodePalms(out.Identity.data, out.Identity_1.data, this.anchors, this.pre);
    lap("palmPre");

    const hands = [];
    for (const palm of palms) {
      const p = preprocessHand(rgba, w, h, palm);
      lap("handPre");
      const r = await this.hand.run({ input_1: new this.ort.Tensor("float32", p.data, [1, HAND_SIZE, HAND_SIZE, 3]) });
      lap("handInfer");
      const confidence = r.Identity_1.data[0];
      if (confidence >= HAND_CONF_THRESHOLD) {
        hands.push(decodeHand(r.Identity.data, confidence, r.Identity_2.data[0], p));
      }
    }
    return { hands, palmCount: palms.length, timing };
  }
}

/** 骨格の線(main.rs の HAND_CONNECTIONS) */
export const BONES = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
];
