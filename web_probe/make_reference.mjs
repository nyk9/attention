// 「Mac との一致」用の正解データを作る: node make_reference.mjs [テイク名...]
//
// build-dict と同じ 10 フレームを、同じ ffmpeg の rgb24 変換で取り出して可逆の PNG にする。
// 正解の座標は pose dict(Mac で作ったもの)から写す。PNG には顔が写るので git に入れない。
import { execFileSync, spawn } from "node:child_process";
import { mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const here = import.meta.dirname;
const data = join(here, "../transformer_burn/data");
const out = join(here, "reference");
// 両手・片手(左 / 右)・手なしのフレームが混ざるように選んだもの
const DEFAULT_TAKES = ["konnichiwa-08", "samui-kowai-02", "ookii-10", "nomu-05", "dekinai-muzukashii-03", "juu-05", "iku-02", "sumimasen-09"];
const names = process.argv.length > 2 ? process.argv.slice(2) : DEFAULT_TAKES;

const dict = JSON.parse(readFileSync(join(data, "pose_dict_t10_full.json"), "utf8"));
const rawDir = join(data, "raw_jsl");
const wordDirs = readdirSync(rawDir);

function videoPath(name) {
  const [, romaji, rep] = name.match(/^(.+)-(\d+)$/) ?? [];
  const dir = wordDirs.find((d) => d.replace(/^\d+_/, "") === romaji);
  if (!dir) throw new Error(`撮影フォルダが見つかりません: ${name}`);
  return join(rawDir, dir, `${rep}.mp4`);
}

/** 全フレームを rawvideo で流し、indices のフレームだけ返す(extract_frames_filtered と同じ引数) */
async function readFrames(path, size, indices) {
  const ff = spawn("ffmpeg", ["-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], { stdio: ["ignore", "pipe", "inherit"] });
  const exit = new Promise((r) => ff.on("close", r));
  const want = new Set(indices), got = new Map();
  let buf = Buffer.allocUnsafe(size), filled = 0, index = 0;
  for await (const chunk of ff.stdout) {
    for (let o = 0; o < chunk.length; ) {
      const n = Math.min(size - filled, chunk.length - o);
      chunk.copy(buf, filled, o, o + n);
      filled += n;
      o += n;
      if (filled === size) {
        if (want.has(index)) {
          got.set(index, buf);
          buf = Buffer.allocUnsafe(size);
        }
        filled = 0;
        index++;
      }
    }
  }
  if ((await exit) !== 0) throw new Error(`ffmpeg が失敗しました: ${path}`);
  return got;
}

rmSync(out, { recursive: true, force: true });
mkdirSync(out);
const takes = await Promise.all(names.map(async (name) => {
  const entry = dict.tags[name];
  if (!entry) throw new Error(`pose dict に無いテイクです: ${name}`);
  const path = videoPath(name);
  const [w, h, count] = execFileSync("ffprobe", ["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,nb_frames", "-of", "csv=p=0", path], { encoding: "utf8" }).trim().split(",").map(Number);
  const target = entry.sequence.length;
  const indices = Array.from({ length: target }, (_, i) => Math.floor((i * (count - 1)) / (target - 1))); // downsample_indices
  const got = await readFrames(path, w * h * 3, indices);
  const frames = indices.map((index, i) => {
    const raw = got.get(index);
    if (!raw) throw new Error(`${name}: ${index} 枚目が取り出せません`);
    const file = `${name}_${i}.png`;
    execFileSync("ffmpeg", ["-v", "fatal", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", `${w}x${h}`, "-i", "-", join(out, file)], { input: raw });
    const back = execFileSync("ffmpeg", ["-v", "error", "-i", join(out, file), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], { maxBuffer: raw.length + 1024 });
    if (!back.equals(raw)) throw new Error(`${file}: PNG の画素が元と一致しません`);
    return file;
  });
  console.log(`${name}: ${w}x${h}、${count} フレーム中 ${frames.length} 枚`);
  return { name, frames, sequence: entry.sequence };
}));
writeFileSync(join(out, "reference.json"), JSON.stringify({ metadata: dict.metadata, takes }));

// 同じテイクだけの pose dict(Mac 側の答え。--predict-pose で端末の結果と並べて見る)
const tags = Object.fromEntries(names.map((n) => [n, dict.tags[n]]));
writeFileSync(join(out, "mac_dict.json"), JSON.stringify({ metadata: { ...dict.metadata, tag_count: names.length }, tags }));
console.log(`作成しました: web_probe/reference/(${takes.length} テイク)`);
