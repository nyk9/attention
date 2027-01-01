# CI 用: 仮想カメラ(画面を映す DirectShow デバイス)で、カメラの一覧 → 形式の選択 → 映像の取り込みを確かめる
$ErrorActionPreference = "Stop"
$installer = "$env:RUNNER_TEMP\camera-setup.exe"
curl.exe -sSfL --retry 3 -o $installer `
    "https://github.com/rdp/screen-capture-recorder-to-video-windows-free/releases/download/v0.13.3/Setup.Screen.Capturer.Recorder.v0.13.3.exe"
$hash = (Get-FileHash $installer -Algorithm SHA256).Hash
if ($hash -ne "263e1bfdfc057beff5553fe6398ff0c578f95f33469175a924d8395dc03d85ae") { throw "仮想カメラのハッシュが違います: $hash" }
$setup = Start-Process $installer "/VERYSILENT /SUPPRESSMSGBOXES /NORESTART" -PassThru
if (-not $setup.WaitForExit(120000)) { throw "仮想カメラのインストールが終わりません" }

New-Item -ItemType Directory -Force smoke | Out-Null
$name = "screen-capture-recorder"
"--- 一覧と対応する形式 ---"
cmd /c "ffmpeg -hide_banner -f dshow -list_devices true -i dummy 2>&1"
cmd /c "ffmpeg -hide_banner -f dshow -list_options true -i video=$name 2>&1"

$data = "$env:RUNNER_TEMP\raw_jsl_camera"
New-Item -ItemType Directory -Force $data | Out-Null
"word_id`tromaji`tlabel_ja`tstage`ttarget_takes`n001`ttest`tテスト`t1`t3" | Out-File "$data\words.tsv" -Encoding utf8NoBOM

$info = [Diagnostics.ProcessStartInfo]::new((Resolve-Path pose_extractor/target/release/pose-extract.exe), "--engine-json")
$info.WorkingDirectory = "$PWD\pose_extractor"
$info.RedirectStandardInput = $info.RedirectStandardOutput = $true
$info.StandardInputEncoding = $info.StandardOutputEncoding = [Text.UTF8Encoding]::new($false)
$engine = [Diagnostics.Process]::Start($info)
$start = @{ cmd = "start"; mode = "capture"; source = @{ kind = "camera"; device = "0" }; data_dir = $data; countdown_secs = 0 }
$engine.StandardInput.WriteLine(($start | ConvertTo-Json -Compress))

# プレビューが 20 枚届くまで読む
$counts = @{}
$deadline = (Get-Date).AddSeconds(60)
while ($counts["preview"] -lt 20 -and (Get-Date) -lt $deadline) {
    $read = $engine.StandardOutput.ReadLineAsync()
    if (-not $read.Wait(30000) -or $null -eq $read.Result) { break }
    $line = $read.Result
    $type = ($line | ConvertFrom-Json).type
    $counts[$type] = 1 + $counts[$type]
    if ($type -notin "preview", "status") { $line.Substring(0, [Math]::Min(400, $line.Length)) }
}
$counts | Format-Table -AutoSize
$engine.StandardInput.WriteLine('{"cmd":"quit"}')
$rest = $engine.StandardOutput.ReadToEndAsync()
if (-not $engine.WaitForExit(15000)) { throw "エンジンが終了しません" }
if ($counts["preview"] -lt 20) { throw "カメラの映像が届きません" }
if ($engine.ExitCode -ne 0) { throw "終了コード $($engine.ExitCode)" }
if (Get-Process ffmpeg -ErrorAction SilentlyContinue) { throw "ffmpeg が残っています" }
