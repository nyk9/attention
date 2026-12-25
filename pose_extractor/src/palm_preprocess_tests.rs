//! `preprocess_for_palm_roi` が旧実装(`preprocess_for_palm_roi_reference`)と
//! **ビット単位で同じ**テンソル・座標パラメータを返すことの確認と、速さの対比較。
//!
//! 失敗時は寸法・ROI・不一致の要素数と最初の位置だけを出す(画像は書き出さない)。

use super::*;
use ndarray::{Axis, ShapeBuilder, Slice};
use std::collections::BTreeSet;
use std::hint::black_box;
use std::time::Instant;

/// 新旧の出力をビット単位で比べる唯一の入口。両方 Ok を求める(両方 Err は「比べていない」ので
/// 一致に数えない。Err になる入力は専用のテストで見る)。
/// 不一致なら、どこが違うかの短い説明を返す。
fn compare(frame: &Array3<u8>, roi: Roi) -> std::result::Result<(), String> {
    let (old, new) = match (
        preprocess_for_palm_roi_reference(frame, roi),
        preprocess_for_palm_roi(frame, roi),
    ) {
        (Ok(old), Ok(new)) => (old, new),
        (old, new) => {
            return Err(format!("Err になった: 旧 ok={} 新 ok={}", old.is_ok(), new.is_ok()))
        }
    };
    if old.shape != new.shape || old.data.len() != new.data.len() {
        return Err(format!(
            "形が違う: 旧 {:?} ({}) 新 {:?} ({})",
            old.shape,
            old.data.len(),
            new.shape,
            new.data.len()
        ));
    }
    let params = |p: &PalmPreprocess| {
        [p.pad_left_orig, p.pad_top_orig, p.scale, p.offset_x, p.offset_y].map(f32::to_bits)
    };
    if params(&old) != params(&new) {
        return Err("pad / scale / offset が違う".into());
    }
    let mut bad = old
        .data
        .iter()
        .zip(&new.data)
        .enumerate()
        .filter(|(_, (a, b))| a.to_bits() != b.to_bits());
    if let Some((i, (a, b))) = bad.next() {
        let n = 1 + bad.count();
        return Err(format!(
            "data が {n}/{} 要素で違う(最初は [{i}] 旧 {a} 新 {b})",
            old.data.len()
        ));
    }
    Ok(())
}

#[track_caller]
fn assert_same(label: &str, frame: &Array3<u8>, roi: Roi) {
    if let Err(e) = compare(frame, roi) {
        panic!("{label} {:?} {roi:?}: {e}", frame.shape());
    }
}

#[track_caller]
fn assert_same_full(label: &str, frame: &Array3<u8>) {
    let roi = Roi::full(frame.shape()[1] as u32, frame.shape()[0] as u32);
    assert_same(label, frame, roi);
}

/// 決定的な擬似乱数(xorshift64)。
struct Rng(u64);
impl Rng {
    fn byte(&mut self) -> u8 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 24) as u8
    }
}

fn random_frame(w: usize, h: usize) -> Array3<u8> {
    let mut r = Rng(0x9E37_79B9_7F4A_7C15 ^ ((w as u64) << 32 | h as u64));
    Array3::from_shape_fn((h, w, 3), |_| r.byte())
}

/// 画素が `k` か `k + 1` だけの画像。加重平均が k + 0.5 付近に集まり、丸めの同点が出やすい。
fn tie_frame(w: usize, h: usize, k: u8) -> Array3<u8> {
    let mut r = Rng(0xD1B5_4A32_D192_ED03 ^ ((w as u64) << 32 | h as u64));
    Array3::from_shape_fn((h, w, 3), |_| k + (r.byte() & 1))
}

#[test]
fn palm_eq_sizes() {
    for (w, h) in [
        (1620, 1080), // 撮影データの実寸
        (270, 405),   // 縦長
        (300, 300),   // 正方形
        (192, 192),   // 同寸(再標本化せずコピー)
        (192, 128),   // 同寸 + 上下の余白
        (191, 191),   // わずかに拡大
        (193, 192),   // わずかに縮小
        (100, 60),    // 拡大
        (3, 2),
        (1, 1),
        (737, 432), // 1474x864 と同じ比率
        // 短辺が丸めで 1 になる / 0 になる境目
        (384, 1),
        (385, 1),
        (1620, 1),
        (1, 1080),
    ] {
        assert_same_full("乱数", &random_frame(w, h));
    }
}

#[test]
fn palm_eq_contents() {
    // 比 2(重みが厳密)と比 6・比 1.5(重みに誤差が出る)の両方で同点を作る。
    // 比 2 だけだと加算順や FMA の違いが端の画素にしか現れない。
    for (w, h) in [(384, 384), (1152, 288), (288, 288)] {
        for k in [0, 100, 254] {
            assert_same_full("同点", &tie_frame(w, h, k));
        }
    }
    let (w, h) = (405usize, 270usize);
    let make = |f: &dyn Fn(usize, usize, usize) -> u8| {
        Array3::from_shape_fn((h, w, 3), |(y, x, c)| f(y, x, c))
    };
    assert_same_full("全部 0", &make(&|_, _, _| 0));
    assert_same_full("全部 255", &make(&|_, _, _| 255));
    assert_same_full("0 か 255", &random_frame(w, h).mapv(|v| if v & 1 == 0 { 0 } else { 255 }));
    assert_same_full("縦縞", &make(&|_, x, _| (x % 2 * 255) as u8));
    assert_same_full("横縞", &make(&|y, _, _| (y % 2 * 255) as u8));
    assert_same_full("市松", &make(&|y, x, _| ((x / 3 + y / 3) % 2 * 255) as u8));
    assert_same_full("RGB 別", &make(&|y, x, c| [(x % 256) as u8, 255, (y % 7) as u8][c]));
    assert_same_full("グラデーション", &make(&|y, x, c| (x * 200 / w + y * 50 / h + c) as u8));
}

#[test]
fn palm_eq_rois() {
    let (w, h) = (405u32, 270u32); // 1620x1080 の 1/4
    let frame = random_frame(w as usize, h as usize);
    let person = PalmRoiMode::Person {
        region: PersonRegion::UpperBody,
        scale: PERSON_ROI_SCALE,
    };
    for mode in [
        PalmRoiMode::FullFrame,
        PalmRoiMode::CenterSquare,
        SIGN_ROI,
        PalmRoiMode::Tiles { count: 1 },
        PalmRoiMode::Tiles { count: 3 },
        person,
    ] {
        for roi in palm_rois(mode, w, h) {
            assert_same(&mode.label(), &frame, roi);
        }
    }
    let roi = |x, y, w, h| Roi { x, y, w, h };
    for (label, r) in [
        ("左上の角", roi(0, 0, 50, 40)),
        ("右下の角", roi(355, 230, 50, 40)),
        ("右下の 1 画素", roi(404, 269, 1, 1)),
        ("1 列", roi(3, 0, 1, 270)),
        ("1 行", roi(0, 3, 405, 1)),
        ("同寸", roi(11, 7, 192, 192)),
        ("同寸 + 余白", roi(11, 7, 192, 90)),
        ("右下へはみ出し", roi(300, 200, 300, 300)),
        ("右へはみ出し", roi(300, 0, 300, 100)),
        ("大きさが u32 の上限", roi(1, 1, u32::MAX, u32::MAX)),
        ("完全に枠外", roi(1000, 1000, 10, 10)),
        ("右端ちょうど", roi(405, 0, 10, 10)),
        ("幅 0", roi(5, 5, 0, 10)),
        ("高さ 0", roi(5, 5, 10, 0)),
        ("幅も高さも 0", roi(5, 5, 0, 0)),
    ] {
        assert_same(label, &frame, r);
    }
    for (cx, cy, side) in [
        (200.0, 130.0, 150.0),
        (-20.0, 10.0, 120.3),
        (404.0, 269.0, 99.5),
        (200.0, 100.0, 5000.0),
        (33.4, 77.7, 0.0),
    ] {
        assert_same("square_to_roi", &frame, square_to_roi(cx, cy, side, w, h));
    }
}

#[test]
fn palm_eq_memory_layouts() {
    let (w, h) = (321usize, 211usize);
    let base = random_frame(w, h);
    let roi = Roi { x: 20, y: 10, w: 250, h: 180 };
    let check = |label: &str, f: &Array3<u8>| {
        assert!(f.as_slice().is_none(), "{label}: 標準配置になっていて確認にならない");
        assert_same_full(label, f);
        assert_same(label, f, roi);
    };

    let mut fortran = Array3::<u8>::zeros((h, w, 3).f());
    fortran.assign(&base);
    check("Fortran 順", &fortran);

    // (3, h, w) の配列を (h, w, 3) として見る
    let planar = Array3::from_shape_fn((3, h, w), |(c, y, x)| base[[y, x, c]]);
    check("permuted_axes", &planar.permuted_axes([1, 2, 0]));

    for axis in 0..3 {
        let mut inverted = base.clone();
        inverted.invert_axis(Axis(axis));
        check("invert_axis", &inverted);
    }

    for axis in 0..2 {
        // 1 つ飛ばしにした後も `roi` が収まる大きさから作る
        let mut stepped = random_frame(w * 2, h * 2);
        stepped.slice_axis_inplace(Axis(axis), Slice::new(0, None, 2));
        check("1 つ飛ばし", &stepped);
    }
}

#[test]
fn palm_eq_repeated_calls_keep_no_state() {
    let a = random_frame(405, 270);
    let b = tie_frame(100, 160, 3); // 寸法も明るさも違う
    let first = preprocess_for_palm(&a).unwrap();
    assert_same_full("A", &a);
    assert_same_full("B", &b);
    assert_same_full("A 2 回目", &a);
    let again = preprocess_for_palm(&a).unwrap();
    let bits = |p: &PalmPreprocess| p.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert!(bits(&first) == bits(&again), "同じ入力で結果が変わった");
}

#[test]
fn palm_single_channel_is_an_error_in_both() {
    let gray = Array3::<u8>::zeros((60, 100, 1));
    let roi = Roi::full(100, 60);
    assert!(preprocess_for_palm_roi_reference(&gray, roi).is_err());
    assert!(preprocess_for_palm_roi(&gray, roi).is_err());
}

// === 実データ(#[ignore]、release で実行)===

/// `index.tsv` で quality_flag が ok の全テイクのパス。1 本でも動画が無ければ失敗させる
/// (黙って減らすと「全部で一致した」と読み違えるため)。index.tsv は読むだけ。
fn all_ok_takes() -> Vec<PathBuf> {
    let root = Path::new(RAW_JSL_DIR);
    let takes: Vec<PathBuf> = progress::load_index(&root.join("index.tsv"))
        .unwrap()
        .iter()
        .filter(|r| r.quality_flag == "ok")
        .map(|r| root.join(&r.file_path))
        .collect();
    assert!(!takes.is_empty(), "ok テイクが 0 本: {}", root.display());
    for t in &takes {
        assert!(t.exists(), "動画が無い: {}", t.display());
    }
    takes
}

/// build-dict(Uniform、10 枚)が選ぶフレーム番号。
fn build_dict_indices(video: &PathBuf) -> (VideoInfo, BTreeSet<usize>) {
    let info = probe_video(video).unwrap();
    assert!(info.frame_count > 0, "フレーム数が 0 または不明: {}", video.display());
    let indices = downsample_indices(info.frame_count as usize, 10)
        .into_iter()
        .collect();
    (info, indices)
}

/// 全 ok テイクについて、build-dict が選ぶフレーム × full / center で新旧が一致すること。
/// 動画が無い・0 枚のときは skip せず失敗する。
///
/// 手動実行: `cargo test --release --locked palm_eq_real_selected_frames -- --ignored --nocapture`
#[test]
#[ignore]
fn palm_eq_real_selected_frames() {
    const THREADS: usize = 4;
    let takes = all_ok_takes();
    // スレッドごとの (フレーム数, 比較枚数, 取れなかったフレーム数, 不一致の説明)
    let results: Vec<(usize, usize, usize, Vec<String>)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..THREADS)
            .map(|t| {
                let takes = &takes;
                s.spawn(move || {
                    let (mut frames, mut compared, mut missing) = (0, 0, 0);
                    let mut bad = Vec::new();
                    for video in takes.iter().skip(t).step_by(THREADS) {
                        let (info, wanted) = build_dict_indices(video);
                        let mut got = 0;
                        extract_frames_filtered(
                            video,
                            info.width,
                            info.height,
                            |i| wanted.contains(&i),
                            |i, frame| {
                                got += 1;
                                for mode in [PalmRoiMode::FullFrame, PalmRoiMode::CenterSquare] {
                                    for roi in palm_rois(mode, info.width, info.height) {
                                        compared += 1;
                                        if let Err(e) = compare(&frame, roi) {
                                            bad.push(format!(
                                                "{} frame={i} {}: {e}",
                                                video.display(),
                                                mode.label()
                                            ));
                                        }
                                    }
                                }
                                Ok(())
                            },
                        )
                        .unwrap();
                        assert!(got > 0, "1 枚も読めない: {}", video.display());
                        frames += got;
                        missing += wanted.len() - got;
                    }
                    (frames, compared, missing, bad)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let frames: usize = results.iter().map(|r| r.0).sum();
    let compared: usize = results.iter().map(|r| r.1).sum();
    let missing: usize = results.iter().map(|r| r.2).sum();
    let bad: Vec<&String> = results.iter().flat_map(|r| &r.3).collect();
    eprintln!(
        "テイク {} 本 / フレーム {frames} 枚 / 比較 {compared} 件(full + center)/ 不一致 {} 件 / 読めなかった選択フレーム {missing} 枚",
        takes.len(),
        bad.len()
    );
    assert_eq!(missing, 0, "読めなかった選択フレームがある");
    assert_eq!(compared, frames * 2);
    assert!(bad.is_empty(), "不一致(先頭 10 件): {:#?}", &bad[..bad.len().min(10)]);
}

type Preprocess = fn(&Array3<u8>, Roi) -> Result<PalmPreprocess>;

/// a と b を同じフレームで続けて測る。順番はフレーム・周ごとに入れ替える。
/// 返り値は (a の ms, b の ms) の組。
fn time_pairs(
    frames: &[Array3<u8>],
    mode: PalmRoiMode,
    rounds: usize,
    a: Preprocess,
    b: Preprocess,
) -> Vec<(f64, f64)> {
    let run = |f: Preprocess, frame: &Array3<u8>, roi: Roi| {
        let t = Instant::now();
        let out = black_box(f)(black_box(frame), black_box(roi)).unwrap();
        black_box(&out);
        t.elapsed().as_secs_f64() * 1e3
    };
    let mut pairs = Vec::with_capacity(frames.len() * rounds);
    for round in 0..rounds {
        for (i, frame) in frames.iter().enumerate() {
            let roi = palm_rois(mode, frame.shape()[1] as u32, frame.shape()[0] as u32)[0];
            pairs.push(if (round + i) % 2 == 0 {
                let ta = run(a, frame, roi);
                (ta, run(b, frame, roi))
            } else {
                let tb = run(b, frame, roi);
                (run(a, frame, roi), tb)
            });
        }
    }
    pairs
}

fn report_pairs(title: &str, names: [&str; 2], pairs: &[(f64, f64)]) {
    let stats = |values: Vec<f64>| {
        let mut v = values;
        v.sort_by(f64::total_cmp);
        [0.5, 0.1, 0.9].map(|q| tests::percentile(&v, q))
    };
    let a = stats(pairs.iter().map(|p| p.0).collect());
    let b = stats(pairs.iter().map(|p| p.1).collect());
    let diff = stats(pairs.iter().map(|p| p.0 - p.1).collect());
    eprintln!("[{title}] n={}", pairs.len());
    for (name, s) in [(names[0], a), (names[1], b), ("同じフレームでの差", diff)] {
        eprintln!("  {name}: 中央値 {:.3} ms / p10 {:.3} / p90 {:.3}", s[0], s[1], s[2]);
    }
    eprintln!("  中央値の比({} / {}): {:.2}", names[0], names[1], a[0] / b[0]);
}

/// 前処理 → Palm 推論を続けて実行し、それぞれと合計の時間を新旧で出す(full-frame)。
/// `interval_ms` > 0 なら 1 回ごとにその間隔まで待ち、カメラのように間が空く条件にする。
/// 新旧は同じフレームで続けて測り、順番はフレーム・周ごとに入れ替える。
fn report_with_inference(
    frames: &[Array3<u8>],
    rounds: usize,
    interval_ms: u64,
    arms: [(&str, Preprocess); 2],
) {
    let mut palm = Session::builder().unwrap().commit_from_file(PALM_MODEL).unwrap();
    let mut times: [[Vec<f64>; 3]; 2] = Default::default();
    for round in 0..rounds + 1 {
        for (i, frame) in frames.iter().enumerate() {
            let roi = Roi::full(frame.shape()[1] as u32, frame.shape()[0] as u32);
            for k in 0..2 {
                let arm = (round + i + k) % 2;
                let start = Instant::now();
                let pre = (arms[arm].1)(black_box(frame), roi).unwrap();
                let t_pre = start.elapsed().as_secs_f64() * 1e3;
                let input = Value::from_array((pre.shape, pre.data)).unwrap();
                black_box(palm.run(ort::inputs!["input_1" => input]).unwrap());
                let total = start.elapsed().as_secs_f64() * 1e3;
                if round > 0 {
                    // 最初の 1 周は慣らし
                    for (v, t) in times[arm].iter_mut().zip([t_pre, total - t_pre, total]) {
                        v.push(t);
                    }
                }
                let wait = std::time::Duration::from_millis(interval_ms);
                std::thread::sleep(wait.saturating_sub(start.elapsed()));
            }
        }
    }
    eprintln!("[full-frame: 前処理 → 推論、間隔 {interval_ms} ms] n={}", times[0][0].len());
    for ((name, _), v) in arms.iter().zip(&mut times) {
        let m = v.each_mut().map(|v| {
            v.sort_by(f64::total_cmp);
            [0.5, 0.1, 0.9].map(|q| tests::percentile(v, q))
        });
        eprintln!(
            "  {name}: 前処理 {:.2} / 推論 {:.2} / 合計 中央値 {:.2} ms(p10 {:.2}、p90 {:.2})",
            m[0][0], m[1][0], m[2][0], m[2][1], m[2][2]
        );
    }
}

/// 旧実装と現行実装の所要時間を、同じプロセス・同じ実フレームで対比較する。
/// 旧同士の比較も同じ形で出すので、その差を測定の誤差幅の目安として読む。
/// フレームは先に全部メモリへ読み、ffmpeg が終わってから測る。**他の重い処理が無い状態で実行すること**。
///
/// 環境変数: PALM_BENCH_FRAMES(既定 64)/ PALM_BENCH_ROUNDS(既定 10)
/// 手動実行: `cargo test --release --locked palm_preprocess_bench -- --ignored --nocapture`
#[test]
#[ignore]
fn palm_preprocess_bench() {
    assert!(!cfg!(debug_assertions), "--release で実行すること");
    let env = |name: &str, default: usize| match std::env::var(name) {
        Ok(v) => v.parse::<usize>().unwrap().max(1),
        Err(_) => default,
    };
    let n_frames = env("PALM_BENCH_FRAMES", 64);
    let rounds = env("PALM_BENCH_ROUNDS", 10);

    // 語彙全体に散らしたテイクから 1 本あたり最大 4 枚
    let takes = all_ok_takes();
    let stride = (takes.len() / n_frames.div_ceil(4)).max(1);
    let mut frames: Vec<Array3<u8>> = Vec::with_capacity(n_frames);
    for video in takes.iter().step_by(stride) {
        if frames.len() >= n_frames {
            break;
        }
        let (info, indices) = build_dict_indices(video);
        let wanted: BTreeSet<usize> = indices.into_iter().skip(3).take(4).collect();
        extract_frames_filtered(
            video,
            info.width,
            info.height,
            |i| wanted.contains(&i),
            |_, frame| {
                if frames.len() < n_frames {
                    frames.push(frame);
                }
                Ok(())
            },
        )
        .unwrap();
    }
    assert_eq!(frames.len(), n_frames, "実フレームが足りない");
    eprintln!("実フレーム {} 枚 × {rounds} 周", frames.len());

    let old: Preprocess = preprocess_for_palm_roi_reference;
    let new: Preprocess = preprocess_for_palm_roi;
    // 前処理だけ速くても直後の推論が遅くなれば意味がないので、続けて実行した合計も見る
    for interval_ms in [0, 33] {
        report_with_inference(&frames, rounds.min(4), interval_ms, [("旧", old), ("新", new)]);
    }
    for mode in [PalmRoiMode::FullFrame, PalmRoiMode::CenterSquare] {
        time_pairs(&frames[..1], mode, 3, old, new); // 慣らし(結果は捨てる)
        let label = mode.label();
        let pairs = time_pairs(&frames, mode, rounds, old, new);
        report_pairs(&format!("{label}: 旧と新"), ["旧", "新"], &pairs);
        let pairs = time_pairs(&frames, mode, rounds, old, old);
        report_pairs(&format!("{label}: 旧と旧(誤差幅)"), ["旧 A", "旧 B"], &pairs);
    }
}
