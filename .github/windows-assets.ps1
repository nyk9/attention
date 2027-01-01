# CI 用: ffmpeg、公開の ONNX、手の動画を用意する
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true

function Get-Checked($Url, $Out, $Sha256) {
    New-Item -ItemType Directory -Force (Split-Path $Out) | Out-Null
    curl.exe -sSfL --retry 3 -o $Out $Url
    $actual = (Get-FileHash $Out -Algorithm SHA256).Hash
    if ($actual -ne $Sha256) { throw "$Out のハッシュが違います: $actual" }
}

choco install ffmpeg-full -y --no-progress | Select-Object -Last 3
# Chocolatey の中継用 exe ではなく、本体のあるフォルダを PATH の先頭に置く
$bin = Get-ChildItem "$env:ChocolateyInstall\lib\ffmpeg-full" -Recurse -Filter ffmpeg.exe | Select-Object -First 1
$env:PATH = "$($bin.DirectoryName);$env:PATH"
$bin.DirectoryName | Out-File $env:GITHUB_PATH -Append
ffmpeg -hide_banner -version | Select-Object -First 1

$hf = "https://huggingface.co/opencv"
Get-Checked "$hf/palm_detection_mediapipe/resolve/main/palm_detection_mediapipe_2023feb.onnx" `
    "pose_extractor/models/palm_detection_mediapipe.onnx" "78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c"
Get-Checked "$hf/handpose_estimation_mediapipe/resolve/main/handpose_estimation_mediapipe_2023feb.onnx" `
    "pose_extractor/models/handpose_estimation_mediapipe.onnx" "db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c"

# MediaPipe のテスト画像(Apache License 2.0)。ノイズは、録画のビットレートを実際の撮影に近づけるため
$hands = "$env:RUNNER_TEMP\hands"
Get-Checked "https://storage.googleapis.com/mediapipe-assets/right_hands.jpg" `
    "$hands\hands.jpg" "4b5134daa4cb60465535239535f9f74c2842aba3aa5fd30bf04ef5678f93d87f"
ffmpeg -v error -y -loop 1 -framerate 30 -i "$hands\hands.jpg" -t 30 `
    -vf "scale=1200:-2,pad=1620:1080:(ow-iw)/2:(oh-ih)/2:white,noise=alls=20:allf=t" `
    -c:v libx264 -preset ultrafast -pix_fmt yuv420p "$hands\hands.mp4"
"ENGINE_JSON_VIDEO=$hands\hands.mp4" | Out-File $env:GITHUB_ENV -Append
