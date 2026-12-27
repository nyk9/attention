// スマホへ検証ページを配る小さなサーバー。
//   node server.mjs                    同じ Wi-Fi のスマホ向け(HTTPS、自己署名証明書)
//   node server.mjs --with-reference   「Mac との一致」用のフレーム(顔が写っている)も配る
//   node server.mjs --local            この Mac と、adb reverse でつないだ Android 向け(127.0.0.1 の HTTP)
//
// 配るのは下の許可リストにあるファイルだけ。URL に起動ごとのランダムな文字列を入れ、知らない人には 404 を返す。
import { execFileSync } from "node:child_process";
import { randomBytes } from "node:crypto";
import { createReadStream, existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import http from "node:http";
import https from "node:https";
import { networkInterfaces } from "node:os";
import { extname, join } from "node:path";
import qrcode from "qrcode-terminal";

const here = import.meta.dirname;
const pose = join(here, "../pose_extractor");
const args = process.argv.slice(2);
const unknown = args.filter((a) => !["--with-reference", "--local"].includes(a));
if (unknown.length) fail(`知らないオプションです: ${unknown.join(" ")}`);
const local = args.includes("--local");
const withReference = args.includes("--with-reference");
const port = Number(process.env.PORT) || 8443;
const MAX_BODY = 5 * 1024 * 1024;

function fail(message) {
  console.error(message);
  process.exit(1);
}

// ===== 許可リスト(URL のパス → ファイル)=====

const files = new Map([
  ["models/palm.onnx", join(pose, "models/palm_detection_mediapipe.onnx")],
  ["models/hand.onnx", join(pose, "models/handpose_estimation_mediapipe.onnx")],
  ["models/palm_anchors.bin", join(pose, "assets/palm_anchors.bin")],
]);
const addDir = (prefix, dir, keep) => {
  if (!existsSync(dir)) return;
  for (const f of readdirSync(dir)) if (keep.test(f)) files.set(prefix + f, join(dir, f));
};
addDir("", join(here, "public"), /\.(html|css|js)$/);
files.set("", join(here, "public/index.html"));
addDir("ort/", join(here, "node_modules/onnxruntime-web/dist"), /^ort(\.(wasm|webgpu)\.min|-wasm-simd-threaded(\.\w+)?)\.(mjs|wasm)$/);
if (withReference) {
  addDir("reference/", join(here, "reference"), /\.(json|png)$/);
  if (!files.has("reference/reference.json")) fail("先に node make_reference.mjs を実行してください");
}
if (!files.has("ort/ort.wasm.min.mjs")) fail("先に npm install を実行してください");
for (const f of files.values()) if (!existsSync(f)) fail(`ファイルがありません: ${f}`);

// ===== 応答 =====

const TYPES = {
  ".html": "text/html; charset=utf-8", ".css": "text/css", ".js": "text/javascript", ".mjs": "text/javascript",
  ".wasm": "application/wasm", ".json": "application/json", ".png": "image/png",
};
const token = randomBytes(8).toString("hex");
const base = `/${token}/`;

function handle(req, res) {
  // COOP / COEP: WASM の複数スレッド(SharedArrayBuffer)に必要
  res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
  res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
  res.setHeader("Cache-Control", "no-store");
  const url = new URL(req.url, "http://localhost");
  const name = url.pathname.startsWith(base) ? url.pathname.slice(base.length) : null;
  if (req.method === "POST" && name === "result") return saveResult(req, res, url.searchParams.get("kind"));
  const file = req.method === "GET" && name !== null ? files.get(name) : undefined;
  if (!file) return res.writeHead(404).end();
  res.writeHead(200, { "Content-Type": TYPES[extname(file)] ?? "application/octet-stream" });
  createReadStream(file).on("error", () => res.destroy()).pipe(res);
}

function saveResult(req, res, kind) {
  if (!["speed", "match", "dict"].includes(kind)) return res.writeHead(400).end();
  const chunks = [];
  let size = 0;
  req.on("data", (c) => {
    size += c.length;
    if (size > MAX_BODY) return req.destroy();
    chunks.push(c);
  });
  req.on("end", () => {
    try {
      const body = JSON.parse(Buffer.concat(chunks).toString("utf8"));
      const dir = join(here, "results");
      mkdirSync(dir, { recursive: true });
      const out = `${new Date().toISOString().replace(/[:.]/g, "-")}_${kind}.json`;
      writeFileSync(join(dir, out), JSON.stringify(body, null, 1));
      console.log(`保存: web_probe/results/${out}`);
      res.end(out);
    } catch (e) {
      console.error(`保存に失敗: ${e.message}`);
      res.writeHead(400).end();
    }
  });
}

// ===== 起動 =====

function lanAddress() {
  if (process.env.HOST) return process.env.HOST;
  const all = Object.entries(networkInterfaces()).flatMap(([name, a]) => a.map((x) => ({ name, ...x })));
  const v4 = all.filter((a) => a.family === "IPv4" && !a.internal && /^(10|192\.168|172\.(1[6-9]|2\d|3[01]))\./.test(a.address));
  return (v4.find((a) => a.name.startsWith("en")) ?? v4[0])?.address ?? fail("Wi-Fi の IP アドレスが見つかりません(HOST=... で指定できます)");
}

/** カメラは HTTPS でしか使えないので、この IP 用の証明書を作る(IP が変わったら作り直す) */
function certificate(ip) {
  const dir = join(here, ".cert");
  const key = join(dir, `${ip}.key`), cert = join(dir, `${ip}.crt`);
  if (!existsSync(cert)) {
    mkdirSync(dir, { recursive: true, mode: 0o700 });
    execFileSync("openssl", [
      "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "90", "-subj", "/CN=attention web probe",
      "-addext", `subjectAltName=IP:${ip}`, "-addext", "extendedKeyUsage=serverAuth", "-keyout", key, "-out", cert,
    ], { stdio: "ignore" });
  }
  return { key: readFileSync(key), cert: readFileSync(cert) };
}

const host = local ? "127.0.0.1" : lanAddress();
const server = local ? http.createServer(handle) : https.createServer(certificate(host), handle);
server.on("error", (e) => fail(`起動できません: ${e.message}`));
server.listen(port, host, () => {
  const url = `${local ? "http" : "https"}://${host}:${port}${base}`;
  if (!local) qrcode.generate(url, { small: true });
  console.log(url);
  if (withReference) console.log("注意: 顔が写ったフレームも配っています。終わったら Ctrl+C で止めてください");
});
