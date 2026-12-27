//! Windows のカメラ指定(ffmpeg の dshow)。
//!
//! dshow はカメラを**番号ではなく名前**で指定するので、番号("0" など)は
//! `ffmpeg -list_devices true` の一覧から名前に直してから渡す。
//! 解析と選択は OS に依存しない純粋関数にしてあり、Mac でもテストできる。
//!
//! ffmpeg の仕様(libavdevice/dshow.c)で知っておくこと:
//! - 入力指定 `video=X:audio=Y` は ':' で区切られ、エスケープできない。名前に ':' があるカメラは
//!   名前では指定できないので、一覧の "Alternative name"(ffmpeg が ':' を '_' に置き換えて出すので安全)を使う
//! - 同じ名前のカメラが複数あるとき、名前指定では 1 台目しか選べない。Alternative name なら区別できる

use super::json_engine::StopRequested;
use super::CameraFormat;
use anyhow::{Context, Result};
use std::io::Read;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// 一覧の取得を待つ上限。調子の悪いドライバで返ってこないとき、無限に待たないため
const LISTING_TIMEOUT: Duration = Duration::from_secs(10);

/// 一覧の 1 台が何の機器か
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DshowKind {
    Video,
    Audio,
    /// "(none)": ffmpeg が種類を調べられなかった(仮想カメラがこう出ることがある)
    Unknown,
}

/// `-list_devices` の 1 台
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct DshowDevice {
    pub(super) name: String,
    pub(super) alt: Option<String>,
    pub(super) kind: DshowKind,
}

/// ログの行頭の "[dshow @ 000...] " / "[in#0 @ 000...] " を外す
fn log_body(line: &str) -> &str {
    match line.strip_prefix('[').and_then(|r| r.split_once("] ")) {
        Some((_, rest)) => rest.trim(),
        None => line.trim(),
    }
}

/// `ffmpeg -f dshow -list_devices true -i dummy` の標準エラーを解析する。
/// ffmpeg 5 以降の `"名前" (video)` 形式と、旧来の「DirectShow video devices」見出し形式の両方を読む
pub(super) fn parse_dshow_devices(stderr: &str) -> Vec<DshowDevice> {
    let mut devices: Vec<DshowDevice> = Vec::new();
    // 旧形式の見出しで決まる、いまの区画の種類
    let mut section: Option<DshowKind> = None;
    // 直前の行が機器だったか("Alternative name" をどの機器に付けるか)
    let mut last_is_device = false;
    for line in stderr.lines() {
        let body = log_body(line);
        if body.starts_with("DirectShow video devices") {
            section = Some(DshowKind::Video);
            last_is_device = false;
        } else if body.starts_with("DirectShow audio devices") {
            section = Some(DshowKind::Audio);
            last_is_device = false;
        } else if let Some(rest) = body.strip_prefix("Alternative name ") {
            if last_is_device {
                if let Some(d) = devices.last_mut() {
                    d.alt = Some(rest.trim().trim_matches('"').to_string());
                }
            }
            last_is_device = false;
        } else if let Some((name, suffix)) = body
            .strip_prefix('"')
            .and_then(|r| r.rsplit_once('"'))
        {
            let suffix = suffix.trim();
            let kind = if suffix.is_empty() {
                section
            } else if let Some(types) = suffix.strip_prefix('(').and_then(|s| s.strip_suffix(')')) {
                let types: Vec<&str> = types.split(',').map(str::trim).collect();
                Some(if types.contains(&"video") {
                    DshowKind::Video
                } else if types.contains(&"audio") {
                    DshowKind::Audio
                } else {
                    DshowKind::Unknown
                })
            } else {
                None // 一覧ではない行(エラー文など)
            };
            last_is_device = kind.is_some();
            if let Some(kind) = kind {
                devices.push(DshowDevice {
                    name: name.to_string(),
                    alt: None,
                    kind,
                });
            }
        } else {
            last_is_device = false;
        }
    }
    devices
}

/// エラー文言に載せる一覧。番号はカメラ指定に使える番号(映像デバイスだけを 0 から数える)
fn describe_devices(devices: &[DshowDevice]) -> String {
    let mut lines: Vec<String> = devices
        .iter()
        .filter(|d| d.kind == DshowKind::Video)
        .enumerate()
        .map(|(i, d)| format!("  {}: {}", i, d.name))
        .collect();
    lines.extend(
        devices
            .iter()
            .filter(|d| d.kind == DshowKind::Unknown)
            .map(|d| format!("  (番号なし・種類不明。名前で指定できます): {}", d.name)),
    );
    if lines.is_empty() {
        "  (映像デバイスが 1 台も見つかりません)".into()
    } else {
        lines.join("\n")
    }
}

/// 名前をそのまま dshow に渡せないとき(':' を含む)・一覧の番号から選んだときに、実際に渡す文字列
fn input_name(d: &DshowDevice) -> Option<String> {
    match &d.alt {
        Some(alt) => Some(alt.clone()),
        None if !d.name.contains(':') => Some(d.name.clone()),
        None => None,
    }
}

/// 指定が番号(数字だけ)か
fn is_number(spec: &str) -> bool {
    !spec.is_empty() && spec.chars().all(|c| c.is_ascii_digit())
}

/// 一覧を取って確かめる指定か(番号と名前。Alternative name の直接指定はそのまま渡せる)
fn needs_listing(spec: &str) -> bool {
    !spec.starts_with("@device")
}

/// 利用者の指定(番号か名前)を、`video=` の後ろに渡す文字列にする。純粋関数
pub(super) fn pick_dshow_device(
    spec: &str,
    devices: &[DshowDevice],
) -> std::result::Result<String, String> {
    let found = if is_number(spec) {
        spec.parse::<usize>().ok().and_then(|n| {
            devices
                .iter()
                .filter(|d| d.kind == DshowKind::Video)
                .nth(n)
        })
    } else if spec.starts_with("@device") {
        // Alternative name を直接指定。ffmpeg は ':' を '_' にした形で照合する
        return Ok(spec.replace(':', "_"));
    } else if !spec.contains(':') {
        // 一覧が 1 台も読めなかったとき(出力形式が変わった等)も、名前指定は使えるようにそのまま渡す
        let known = devices.is_empty()
            || devices
                .iter()
                .any(|d| d.kind != DshowKind::Audio && d.name == spec);
        if known {
            return Ok(spec.to_string());
        }
        None
    } else {
        devices
            .iter()
            .find(|d| d.kind != DshowKind::Audio && d.name == spec)
    };
    let Some(d) = found else {
        return Err(format!(
            "カメラ「{}」が見つかりません。見つかった映像デバイス:\n{}",
            spec,
            describe_devices(devices)
        ));
    };
    input_name(d).ok_or_else(|| {
        format!(
            "カメラ「{}」は名前に ':' を含み、Alternative name も無いため ffmpeg で指定できません。見つかった映像デバイス:\n{}",
            d.name,
            describe_devices(devices)
        )
    })
}

/// 一覧のコマンドを実行し、標準エラーの全文を返す。終了要求(`cancelled`)か時間切れなら、止めて引き返す
fn run_listing(cmd: &mut Command, timeout: Duration, cancelled: &dyn Fn() -> bool) -> Result<String> {
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .context("Failed to spawn ffmpeg (dshow のデバイス一覧)")?;
    let mut stderr = child.stderr.take().context("ffmpeg stderr not piped")?;
    let reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr.read_to_end(&mut buf);
        buf
    });
    let start = Instant::now();
    let failure = loop {
        if cancelled() {
            break StopRequested.into();
        }
        match child.try_wait() {
            Ok(Some(_)) => {
                let buf = reader.join().unwrap_or_default();
                return Ok(String::from_utf8_lossy(&buf).into_owned());
            }
            Ok(None) if start.elapsed() >= timeout => {
                break anyhow::anyhow!(
                    "カメラの一覧・形式を取得できませんでした({} 秒待っても ffmpeg が終わりません)",
                    timeout.as_secs()
                );
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(20)),
            Err(e) => break e.into(),
        }
    };
    let _ = child.kill();
    let _ = child.wait();
    Err(failure)
}

/// Windows: 利用者の指定をカメラの名前にする。必要なときだけ ffmpeg で一覧を取る(映像は開かない)
pub(super) fn resolve_dshow_device(spec: &str, cancelled: &dyn Fn() -> bool) -> Result<String> {
    if !needs_listing(spec) {
        return pick_dshow_device(spec, &[]).map_err(anyhow::Error::msg);
    }
    // このコマンドは一覧を出したあと「dummy は開けない」で**非 0 で終わるのが正常**なので、終了コードは見ない。
    // 一覧は標準エラーに info レベルで出る(-loglevel error を付けると消える)
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-f", "dshow", "-list_devices", "true", "-i", "dummy"]);
    let stderr = run_listing(&mut cmd, LISTING_TIMEOUT, cancelled)?;
    let devices = parse_dshow_devices(&stderr);
    pick_dshow_device(spec, &devices).map_err(|mut msg| {
        // 1 台も読めないときは、ffmpeg の出力そのものが手がかりになる
        if devices.is_empty() {
            let lines: Vec<&str> = stderr.lines().collect();
            let tail = lines[lines.len().saturating_sub(5)..].join("\n");
            msg.push_str(&format!("\nffmpeg の出力(末尾):\n{}", tail));
        }
        anyhow::Error::msg(msg)
    })
}

// ===== 映像の形式 =====

/// `-list_options` の 1 行: ある形式で選べる大きさと fps の範囲
#[derive(Debug, Clone, PartialEq)]
struct DshowMode {
    codec: (&'static str, String),
    min: (u32, u32, f64),
    max: (u32, u32, f64),
}

/// `ffmpeg -f dshow -list_options true -i video=...` の標準エラーを解析する。対象の行は次の形
/// `  vcodec=mjpeg  min s=1280x720 fps=5 max s=1280x720 fps=30 (pc, bt470bg/bt709/unknown, center)`
fn parse_dshow_modes(stderr: &str) -> Vec<DshowMode> {
    // "s=1280x720 fps=5 ..." → (1280, 720, 5.0)
    fn limit(text: &str) -> Option<(u32, u32, f64)> {
        let mut words = text.split_whitespace();
        let (w, h) = words.next()?.strip_prefix("s=")?.split_once('x')?;
        let fps = words.next()?.strip_prefix("fps=")?;
        Some((w.parse().ok()?, h.parse().ok()?, fps.parse().ok()?))
    }
    let parse = |line: &str| {
        let (codec, range) = log_body(line).split_once(" min ")?;
        let (min, max) = range.split_once(" max ")?;
        let (key, value) = codec.trim().split_once('=')?;
        let option = match key {
            "vcodec" => "-vcodec",
            "pixel_format" => "-pixel_format",
            _ => return None, // "unknown compression type" など、ffmpeg が扱えない形式
        };
        Some(DshowMode { codec: (option, value.to_string()), min: limit(min)?, max: limit(max)? })
    };
    stderr.lines().filter_map(parse).collect()
}

/// 選べる形式から、使うものを決める。純粋関数。
/// 1920x1080 / 30fps があればそれ。無ければ「24fps 以上 → 3:2 に切った後の高さ(1080 まで)→ fps」の順に良いもの
fn pick_format(modes: &[DshowMode]) -> CameraFormat {
    const MIN_SMOOTH_FPS: f64 = 24.0;
    let standard = CameraFormat::standard();
    let has_fps = |m: &DshowMode| (m.min.2..=m.max.2).contains(&f64::from(super::CAMERA_FPS));
    let covers_standard = |m: &DshowMode| {
        (m.min.0..=m.max.0).contains(&standard.width) && (m.min.1..=m.max.1).contains(&standard.height)
    };
    if modes.iter().any(|m| covers_standard(m) && has_fps(m)) {
        return standard;
    }
    let score = |m: &DshowMode| {
        let (w, h, fps) = m.max;
        let height = h.min(w * 2 / 3).min(standard.height);
        // 同点なら、むだに大きくない方
        (fps >= MIN_SMOOTH_FPS, height, fps.min(30.0).round() as u32, std::cmp::Reverse(w * h))
    };
    match modes.iter().filter(|m| m.max.0 > 0 && m.max.1 > 0).max_by_key(|m| score(m)) {
        // 一覧を読めなかったときは、標準の形式のまま試す
        None => standard,
        // 30fps を選べないときは fps を指定せず、代わりに形式を固定してその既定の fps に任せる
        // (29.97 などを指定しても、丸めの差で「対応していない」と断られることがあるため)
        Some(m) => CameraFormat {
            width: m.max.0,
            height: m.max.1,
            fps: has_fps(m).then_some(super::CAMERA_FPS),
            codec: Some(m.codec.clone()),
        },
    }
}

/// Windows: カメラが対応する形式を調べて選ぶ。`name` は `resolve_dshow_device` の戻り値
pub(super) fn choose_camera_format(name: &str, cancelled: &dyn Fn() -> bool) -> Result<CameraFormat> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-f", "dshow", "-list_options", "true", "-i"])
        .arg(format!("video={name}"));
    Ok(pick_format(&parse_dshow_modes(&run_listing(&mut cmd, LISTING_TIMEOUT, cancelled)?)))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODES: &str = concat!(
        "[dshow @ 01] DirectShow video device options (from video devices)\r\n",
        "[dshow @ 01]  Pin \"キャプチャ\" (alternative pin name \"0\")\r\n",
        "[dshow @ 01]   pixel_format=yuyv422  min s=640x480 fps=5 max s=640x480 fps=30\r\n",
        "[dshow @ 01]   pixel_format=yuyv422  min s=1280x720 fps=5 max s=1280x720 fps=10\r\n",
        "[dshow @ 01]   vcodec=mjpeg  min s=1280x720 fps=5 max s=1280x720 fps=30 (pc, bt470bg/bt709/unknown, center)\r\n",
        "[dshow @ 01]   unknown compression type 0x30313050  min s=1920x1080 fps=5 max s=1920x1080 fps=30\r\n",
        "video=cam: Immediate exit requested\r\n",
    );

    fn mode(codec: &str, w: u32, h: u32, min_fps: f64, max_fps: f64) -> DshowMode {
        DshowMode { codec: ("-vcodec", codec.into()), min: (w, h, min_fps), max: (w, h, max_fps) }
    }

    #[test]
    fn camera_modes_are_parsed_and_720p_mjpeg_wins() {
        let modes = parse_dshow_modes(MODES);
        assert_eq!(modes.len(), 3, "{modes:?}");
        assert_eq!(modes[0].codec, ("-pixel_format", "yuyv422".to_string()));
        assert_eq!(modes[2], mode("mjpeg", 1280, 720, 5.0, 30.0));
        assert_eq!(
            pick_format(&modes),
            CameraFormat { width: 1280, height: 720, fps: Some(30), codec: Some(("-vcodec", "mjpeg".into())) }
        );
    }

    #[test]
    fn standard_format_is_kept_when_supported_or_unknown() {
        let hd = mode("mjpeg", 1920, 1080, 5.0, 30.0);
        assert_eq!(pick_format(&[mode("h264", 3840, 2160, 30.0, 30.0), hd]), CameraFormat::standard());
        assert_eq!(pick_format(&[]), CameraFormat::standard());
        // 大きさに幅があるカメラ(仮想カメラなど)
        let range = DshowMode { codec: ("-pixel_format", "nv12".into()), min: (320, 240, 1.0), max: (4096, 2304, 60.0) };
        assert_eq!(pick_format(&[range]), CameraFormat::standard());
    }

    #[test]
    fn slow_full_hd_loses_to_smooth_720p_and_odd_fps_is_left_to_the_camera() {
        let slow = mode("raw", 1920, 1080, 5.0, 5.0);
        assert_eq!(pick_format(&[slow.clone(), mode("mjpeg", 1280, 720, 30.0, 30.0)]).height, 720);
        assert_eq!(pick_format(&[slow]).height, 1080); // それしか無ければ使う
        let ntsc = pick_format(&[mode("mjpeg", 1920, 1080, 29.97, 29.97)]);
        assert_eq!((ntsc.height, ntsc.fps), (1080, None));
        assert_eq!(ntsc.codec, Some(("-vcodec", "mjpeg".into())));
    }

    const NEW_FORMAT: &str = concat!(
        "[dshow @ 000001] \"Integrated Camera\" (video)\r\n",
        "[dshow @ 000001]   Alternative name \"@device_pnp_\\\\?\\usb#vid_1\\global\"\r\n",
        "[dshow @ 000001] \"OBS Virtual Camera\" (none)\r\n",
        "[dshow @ 000001]   Alternative name \"@device_sw_{860}\\{A3F}\"\r\n",
        "[dshow @ 000001] \"マイク (Realtek)\" (audio)\r\n",
        "[dshow @ 000001]   Alternative name \"@device_cm_{33D}\\wave_{1}\"\r\n",
        "[in#0 @ 000002] \"USB カメラ 日本語\" (audio, video)\r\n",
        "[in#0 @ 000002]   Alternative name \"@device_pnp_2\"\r\n",
        "[in#0 @ 000002] Error opening input: Immediate exit requested\r\n",
        "Error opening input file dummy.\r\n",
    );

    const OLD_FORMAT: &str = concat!(
        "[dshow @ 01] DirectShow video devices (some may be both video and audio)\n",
        "[dshow @ 01]  \"Integrated Camera\"\n",
        "[dshow @ 01]     Alternative name \"@device_pnp_1\"\n",
        "[dshow @ 01]  \"Cam: Pro\"\n",
        "[dshow @ 01] DirectShow audio devices\n",
        "[dshow @ 01]  \"Microphone\"\n",
        "[dshow @ 01]     Alternative name \"@device_cm_mic\"\n",
        "dummy: Immediate exit requested\n",
    );

    // 一覧が返ってこなくても、終了要求か時間切れで引き返す(`sleep` を ffmpeg の代わりにする)
    #[cfg(unix)]
    #[test]
    fn listing_stops_on_cancel_and_timeout() {
        let start = Instant::now();
        let mut cmd = Command::new("sleep");
        cmd.arg("30");
        let e = run_listing(&mut cmd, Duration::from_secs(20), &|| true).unwrap_err();
        assert!(e.downcast_ref::<StopRequested>().is_some(), "{e}");
        let e = run_listing(&mut cmd, Duration::from_millis(50), &|| false).unwrap_err();
        assert!(e.to_string().contains("取得できません"), "{e}");
        assert!(start.elapsed() < Duration::from_secs(10));
        // 非 0 で終わっても標準エラーを返す
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "echo listed >&2; exit 1"]);
        assert_eq!(run_listing(&mut cmd, Duration::from_secs(20), &|| false).unwrap(), "listed\n");
    }

    #[test]
    fn parses_suffix_format() {
        let d = parse_dshow_devices(NEW_FORMAT);
        let got: Vec<(&str, DshowKind)> = d.iter().map(|d| (d.name.as_str(), d.kind)).collect();
        assert_eq!(
            got,
            vec![
                ("Integrated Camera", DshowKind::Video),
                ("OBS Virtual Camera", DshowKind::Unknown),
                ("マイク (Realtek)", DshowKind::Audio),
                ("USB カメラ 日本語", DshowKind::Video),
            ]
        );
        assert_eq!(d[0].alt.as_deref(), Some("@device_pnp_\\\\?\\usb#vid_1\\global"));
        assert_eq!(d[3].alt.as_deref(), Some("@device_pnp_2"));
    }

    #[test]
    fn parses_heading_format() {
        let d = parse_dshow_devices(OLD_FORMAT);
        let got: Vec<(&str, DshowKind)> = d.iter().map(|d| (d.name.as_str(), d.kind)).collect();
        assert_eq!(
            got,
            vec![
                ("Integrated Camera", DshowKind::Video),
                ("Cam: Pro", DshowKind::Video),
                ("Microphone", DshowKind::Audio),
            ]
        );
        assert_eq!(d[1].alt, None);
    }

    #[test]
    fn number_counts_video_devices_only() {
        let d = parse_dshow_devices(NEW_FORMAT);
        assert_eq!(pick_dshow_device("0", &d).unwrap(), "@device_pnp_\\\\?\\usb#vid_1\\global");
        // 音声と種類不明は番号に数えない
        assert_eq!(pick_dshow_device("1", &d).unwrap(), "@device_pnp_2");
        let old = parse_dshow_devices(OLD_FORMAT);
        assert_eq!(pick_dshow_device("0", &old).unwrap(), "@device_pnp_1");
    }

    #[test]
    fn names_are_passed_through_unless_they_contain_a_colon() {
        let listed = parse_dshow_devices(NEW_FORMAT);
        for name in ["USB カメラ 日本語", "OBS Virtual Camera"] {
            assert_eq!(pick_dshow_device(name, &listed).unwrap(), name);
        }
        // 一覧が読めなければ、名前はそのまま
        assert_eq!(pick_dshow_device("USB カメラ 日本語", &[]).unwrap(), "USB カメラ 日本語");
        assert!(needs_listing("Integrated Camera") && needs_listing("0") && needs_listing("Cam: Pro"));
        assert!(!needs_listing("@device_pnp_1"));
        assert_eq!(pick_dshow_device("@device_pnp_a:b", &[]).unwrap(), "@device_pnp_a_b");
        // ':' を含む名前は Alternative name に置き換える。無ければ指定できない
        let mut d = parse_dshow_devices(OLD_FORMAT);
        let e = pick_dshow_device("Cam: Pro", &d).unwrap_err();
        assert!(e.contains("指定できません"), "{e}");
        d[1].alt = Some("@device_pnp_cam".into());
        assert_eq!(pick_dshow_device("Cam: Pro", &d).unwrap(), "@device_pnp_cam");
    }

    #[test]
    fn not_found_lists_the_devices() {
        let d = parse_dshow_devices(NEW_FORMAT);
        for spec in ["2", "99999999999999999999999", "No: Such", "Integrated Camra", "マイク (Realtek)"] {
            let e = pick_dshow_device(spec, &d).unwrap_err();
            assert!(e.contains("見つかりません"), "{e}");
            assert!(e.contains("0: Integrated Camera") && e.contains("1: USB カメラ 日本語"), "{e}");
            // 1 行目は指定した名前そのもの。2 行目以降の一覧に音声機器は出さない
            let listed = e.split_once('\n').unwrap().1;
            assert!(listed.contains("OBS Virtual Camera") && !listed.contains("Realtek"), "{e}");
        }
        let e = pick_dshow_device("0", &[]).unwrap_err();
        assert!(e.contains("1 台も見つかりません"), "{e}");
    }
}
