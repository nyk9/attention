# Windows でデスクトップアプリを動かす手順

実際の PC と本物のカメラでも、下の「実機確認チェックリスト」をユーザーが確認済みです(2027-01-01 に本人から確認済みと報告。機種などの詳細は記録していません)。GitHub Actions の Windows(`.github/workflows/windows.yml`)では、次を確認しています。

- 両方の release ビルドとテスト
- アプリの起動、日本語の表示、動画入力での「録画 → 停止 → 判定 → 採用」、終了後に ffmpeg とエンジンが残らないこと
- 仮想カメラ(1024x768)での、カメラの一覧・形式の自動選択・映像の取り込み(エンジン単体)

学習済みモデルを使うライブ認識とクイズは、モデルを公開していないので CI では確認していません。
この手順と違うことがあれば、実機の結果で直してください。

## 必要なもの

- Rust(`stable-x86_64-pc-windows-msvc`)。gpui 0.2.2 は edition 2024 なので新しい版が要る(`rustup update` しておく)
- Visual Studio Build Tools の「C++ によるデスクトップ開発」と Windows SDK
  - SDK の `rc.exe`: gpui がマニフェストを埋め込むのに使う
  - SDK の `fxc.exe`: gpui が **release ビルドで**シェーダをコンパイルするのに使う
- git
- ffmpeg と ffprobe(`PATH` に入れる。エンジンが子プロセスとして起動する)
  - `(Get-Command ffmpeg).Source` で場所を確かめる。Chocolatey などの中継用 exe だと、停止しても本体が残る可能性がある(未確認)。
    その場合は、ffmpeg 本体のある `bin` フォルダを `PATH` の先頭に置く

gpui が `fxc.exe` を探す順番は、環境変数 `GPUI_FXC_PATH` → `where.exe fxc.exe` → SDK 10.0.26100.0 の既定の場所です。
「Failed to find fxc.exe」や fxc の起動失敗が出たら、場所を明示します(版の番号は手元のものに合わせる)。

```powershell
$env:GPUI_FXC_PATH = "C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\fxc.exe"
```

## Mac から持ってくるファイル(git に入っていない)

置き場所はリポジトリの直下からの相対パスです。Mac と同じ場所に置きます。

| ファイル | 用途 |
|---|---|
| `pose_extractor/models/palm_detection_mediapipe.onnx` | 手の検出 |
| `pose_extractor/models/handpose_estimation_mediapipe.onnx` | 手のランドマーク |
| `transformer_burn/models/rec_t10_full/`(中身すべて) | 認識モデル |
| `transformer_burn/data/raw_jsl/words.tsv` | 日本語の語名の表示、撮影ガイドのお題 |
| `pose_extractor/Cargo.lock`(推奨) | 依存の版を Mac とそろえる(無いと新しい版が選ばれる。`ort` だけは `Cargo.toml` で固定済み) |

- ONNX と認識モデルは、`lan_handoff` の `onnx` / `rec-model` プリセットで渡せます。
- `words.tsv` と `Cargo.lock` は `--path` で 1 ファイルずつ指定します。`raw-jsl` プリセットは顔が写った撮影動画の全量なので、ここでは使いません。
- `rec_t10_full` の `preprocess.json` は `full-frame` なので、人物検出と BlazePose の ONNX は要りません。
- `desktop/Cargo.lock` は git に入っています。
- pose dict は要りません(dict は Mac だけで作る決まりです。Windows では build-dict で作らない)。

## ビルドと起動(PowerShell)

先にエンジン(`pose_extractor`)を release でビルドし、次に画面(`desktop`)をビルドします。

```powershell
cd <リポジトリ>\pose_extractor
cargo build --release

cd <リポジトリ>\desktop
cargo test --locked
cargo run --release --locked
```

- 画面は `pose_extractor\target\release\pose-extract.exe` を起動します。
- リポジトリをビルド後に移動した場合は、`$env:ATTENTION_ROOT = "<リポジトリ>"` を指定します。
- 終了はウィンドウを閉じるか `Ctrl+Q` です。

## カメラの選び方

既定は番号 `0` です。別のカメラを使うときは、環境変数 `ATTENTION_CAMERA_DEVICE` に番号かデバイス名を指定します。

```powershell
ffmpeg -hide_banner -list_devices true -f dshow -i dummy   # デバイス名の一覧
$env:ATTENTION_CAMERA_DEVICE = "HD Pro Webcam C920"        # 名前は一覧に出たとおりに
cargo run --release --locked
```

番号は、映像デバイスを一覧の順に 0 から数えたもので、エンジンが DirectShow のデバイス名に置き換えます。
同じ名前のカメラが複数あるときは、番号か、一覧の "Alternative name" で指定します。

カメラが使えないときは、Windows の「設定 > プライバシーとセキュリティ > カメラ」で、
デスクトップアプリのカメラ利用が許可されているかを確かめます。

カメラが 1920x1080 / 30fps に対応していないときは、対応する形式から近いもの(例: 1280x720 / 30fps)を自動で選び、
中央を 3:2 に切って 1620x1080 に拡大します。画面に警告が出ます。学習データは 1920x1080 で撮っているので、
認識の精度が下がる可能性があります(影響は未測定)。**学習用の撮影には、対応しているカメラを使ってください。**
対応する形式は `ffmpeg -f dshow -list_options true -i video="<デバイス名>"` で調べられます。

## 止め方の違い(Mac との差)

- Windows には SIGTERM が無いので、エンジンが 5 秒で終わらなければ、ffmpeg ごと強制終了します(Job Object)。
- アプリが異常終了した場合は、エンジンと ffmpeg がその場で強制終了されます。
  撮影中だと、一時録画が `%TEMP%\attention-capture-<番号>\` に残る可能性があります(顔が写る)。
  エンジンは次に撮影を始めるときに、終了済みプロセスの一時録画を掃除します。それまで残したくなければ手で消します。

## 実機確認チェックリスト

- [x] `cargo build --release`(両方)と `desktop` の `cargo test --locked` が通る
- [x] アプリが起動する。起動直後やモード切り替えで落ちない(スタック不足なら `STATUS_STACK_OVERFLOW` で終わる)
- [x] 窓が画面に収まり、画面の部品が切れていない(拡大率 125% / 150% でも)
- [x] 日本語が化けずに表示される(`$env:ATTENTION_APP_DEBUG = "1"` でフォントの診断が出る)
- [x] 余分な黒いコンソール窓が出ない(アプリを `.exe` のダブルクリックで起動した場合も。エンジン、ffmpeg)
- [x] カメラの利用が許可され、映像が出る(左右が鏡像になっている)
- [x] 手の骨格が重なり、認識結果が出る
- [x] クイズが進み、判定される
- [x] 撮影(録画)ができる。**試すときは本物の番号と混ざらないように**、`words.tsv` を写した空のフォルダを
      `$env:ATTENTION_DATA_DIR` に指定する
- [x] 停止ボタンの後と、アプリ終了の後に `ffmpeg.exe` と `pose-extract.exe` が残らない
      (`Get-Process ffmpeg, pose-extract -ErrorAction SilentlyContinue`)
- [x] タスクマネージャーでアプリを強制終了しても、上の 2 つが残らない
- [x] カメラが 1920x1080 30fps に対応していない場合、警告が出て、別の形式で映像が出る
- [x] Ctrl+Q で終了する

release の `.exe` は、ダブルクリックで起動してもコンソール窓が出ない作りです。
PowerShell から起動したときは、診断出力がその PowerShell に出ます(実際の PC では未確認)。
