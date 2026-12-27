# CI 用: release のアプリを起動し、動画入力で「録画 → 停止 → 判定 → 採用」を通す。画面を smoke/ に残す
$ErrorActionPreference = "Stop"
$out = New-Item -ItemType Directory -Force smoke
$data = "$env:RUNNER_TEMP\raw_jsl"
New-Item -ItemType Directory -Force $data | Out-Null
"word_id`tromaji`tlabel_ja`tstage`ttarget_takes`n001`ttest`tテスト`t1`t3" | Out-File "$data\words.tsv" -Encoding utf8NoBOM

# 画面のアプリ(サブシステム 2)として作られているか。3 だと、ダブルクリックで黒い窓が出る
$exe = Resolve-Path desktop/target/release/attention-app.exe
$bytes = [IO.File]::ReadAllBytes($exe)
$subsystem = [BitConverter]::ToUInt16($bytes, [BitConverter]::ToInt32($bytes, 0x3C) + 0x5C)
if ($subsystem -ne 2) { throw "サブシステムが $subsystem です" }

$env:ATTENTION_ROOT = $PWD
$env:ATTENTION_DATA_DIR = $data
$env:ATTENTION_APP_DEBUG = "1"
$env:ATTENTION_APP_MODE = "capture"
$env:ATTENTION_APP_VIDEO = $env:ENGINE_JSON_VIDEO
$env:ATTENTION_APP_CAPTURE_SCRIPT = "record:6,stop:14,accept:20,accept_yes:21"
$env:ATTENTION_APP_QUIT_AFTER = "26"
$app = Start-Process $exe -PassThru -RedirectStandardError smoke/app.log -RedirectStandardOutput smoke/app.out
$null = $app.Handle # これが無いと ExitCode を後から読めない

Add-Type -AssemblyName System.Windows.Forms, System.Drawing
foreach ($at in 5, 12, 19, 24) {
    $wait = $at - ((Get-Date) - $app.StartTime).TotalSeconds
    if ($wait -gt 0) { Start-Sleep -Seconds $wait }
    $s = [Windows.Forms.Screen]::PrimaryScreen.Bounds
    $bmp = New-Object Drawing.Bitmap $s.Width, $s.Height
    [Drawing.Graphics]::FromImage($bmp).CopyFromScreen(0, 0, 0, 0, $bmp.Size)
    $bmp.Save("$out\screen-$at.png")
}
$finished = $app.WaitForExit(20000)
Get-Content smoke/app.log -Encoding utf8
Get-ChildItem $data -Recurse -File | Select-Object FullName, Length | Format-Table -AutoSize
if (-not $finished) { throw "アプリが終了しません" }
if ($app.ExitCode -ne 0) { throw "終了コード $($app.ExitCode)" }
if (-not (Test-Path "$data\001_test\01.mp4")) { throw "採用したテイクが登録されていません" }
$left = Get-Process ffmpeg, pose-extract -ErrorAction SilentlyContinue
if ($left) { throw "プロセスが残っています: $($left.Name)" }
