# web_probe: スマホのブラウザで手検出が動くかの検証ページ

iPhone / Android のブラウザで、手検出(Palm + Hand)が実用速度で動くか、Mac と同じ結果になるかを測る。
使い捨てに近い検証用で、単語の認識は**しない**(手の座標を出すところまで)。アプリ本体でもない。

判断したいこと:

- 両手が写った状態で**毎秒 7 回以上**処理できるか(`docs/live-demo-design.md` §3.1 の目安)
- 同じフレームから Mac と同じ手の座標が出るか

## 使い方

初回だけ、この Mac で準備する(ONNX 2 個は `pose_extractor/models/` のものを使う)。

```bash
cd web_probe
npm ci
node make_reference.mjs   # 「Mac との一致」用(約 35 秒)。速度だけ測るなら不要
```

サーバーを起動し、同じ Wi-Fi のスマホで QR コードを読む。

```bash
node server.mjs --with-reference   # 一致も確認する(顔が写ったフレームを Wi-Fi 内に配る)
node server.mjs                    # 速度だけ
```

1. 自己署名証明書の警告が出る。iPhone は「詳細を表示」→「このWebサイトを閲覧」、Android は「詳細設定」→「アクセスする」
2. スマホを**横向きに固定**し、「カメラを開始」→ 両手を写したまま「60秒計測」
3. 「一致を確認」
4. 実行方式を変えて 2〜3 を繰り返す(WASM 1スレッド / WASM 4スレッド / WebGPU)
5. 終わったら Mac で Ctrl+C

結果は自動で `web_probe/results/` に保存される。保存に失敗したら「結果をコピー」を使う。

つながらないとき: Mac とスマホが同じ Wi-Fi か、Mac のファイアウォールが node を止めていないかを確かめる。
警告を通してもカメラが使えないとき、Android は USB でつなぎ、証明書なしで試せる。

```bash
node server.mjs --local
adb reverse tcp:8443 tcp:8443   # スマホで、表示された http://127.0.0.1:8443/... を開く
```

## 結果の見方

- 判定は「2以上」の行の「回/秒」で見る。「最初 → 最後」が大きく下がれば発熱の影響を疑う
- 「画素読出」「Palm前」「Hand前」が長ければ前処理(JavaScript)、「推論」が長ければ ONNX の実行が遅い。
  前処理は Rust の WASM などで速くする余地があるので、合計だけで「動かない」と決めない
  (Palm の前処理は、Mac の Rust 実装の 1.2 ms に対し、同じ Mac のブラウザで約 22 ms)
- 単語認識への影響は、保存された `*_dict.json` を Mac のモデルに通し、`reference/mac_dict.json` の結果と比べる

  ```bash
  cd ../transformer_burn
  ./target/release/transformer_burn --load models/rec_t10_full --predict-pose ../web_probe/reference/mac_dict.json
  ./target/release/transformer_burn --load models/rec_t10_full --predict-pose ../web_probe/results/<保存された名前>_dict.json
  ```

  `rec_t10_full` はこれらのテイクで学習済みなので、正解しても**精度の証拠ではない**(Mac と同じ答えになるかだけを見る)

## Mac 上での確認(2026-12-28)

スマホの実機では**未確認**。Mac(Air M2)の Chromium / WebKit 26 で、撮影済み動画を偽のカメラとして流した値。

| ブラウザ | 方式 | Mac との一致 | 両手の回/秒 |
|---|---|---|---|
| Chromium | WASM 1スレッド | 80/80 枚 | 7.4〜7.5 |
| Chromium | WASM 4スレッド | 80/80 枚 | 9.4〜12.1(実行中に 15 → 9 へ低下) |
| Chromium | WebGPU | 80/80 枚 | 12.1〜12.3 |
| WebKit | WASM 1スレッド | 80/80 枚 | 未測定(偽のカメラが使えない) |
| WebKit | WASM 4スレッド | 最初の推論で停止(原因は未特定) | - |
| WebKit | WebGPU | この版では使えない | - |

- 一致 = 左右の手の検出の有無。座標の差は中央値 2e-7、最大 0.00024(画面幅を 1 とした値)
- WebGPU だけは 60 秒でも計測し、最初 12.1 → 最後 12.2 で落ちなかった。ほかは 6〜10 秒の計測
- 8 テイクを Mac のモデルに通した結果は、端末側(Chromium)の座標でも top-1 が 8/8 で同じ

## 注意

- `reference/` の PNG には顔が写る。`.cert/`(鍵)、`results/` とともに git には入れない
- 配るのは `server.mjs` の許可リストのファイルだけ。URL は起動のたびに変わる
