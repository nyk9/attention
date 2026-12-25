//! 192x192 へのレターボックス(`preprocess_for_palm_roi`)用の Triangle リサイズ部品。
//!
//! # `image` 0.25.10 とのビット一致が契約
//!
//! ここにある関数は `image::imageops::resize(.., FilterType::Triangle)`
//! (`image` 0.25.10 `imageops/sample.rs` の `vertical_sample` → `horizontal_sample`)と
//! **同じ式・同じ演算順**で計算し、結果をビット単位で一致させる。近似してはいけない:
//! 過去に画素の丸め差だけで 510 本中 43 本のテイクで手検出の有無が変わっており、
//! 既存の pose dict・学習済みモデルとの整合が崩れる可能性があるため。
//!
//! 速くなるのは計算の並べ方(行単位の累積、出力 1 行ごとの縦→横、アルファの省略)を変えたからで、
//! 要素ごとに見た浮動小数の演算列は変えていない。次の書き換えは一見同値でも丸めが変わるので禁止:
//!
//! - `a + b * c` を `mul_add`(FMA)にする(丸めが 2 回から 1 回になる)
//! - `x / y` を逆数 `1.0 / y` の乗算にする
//! - 重みの式(`center` の `+ 0.5` / `- 0.5`、`sratio`、正規化)を整理・共通化する
//! - 足す順番を変える(行・列とも添字の昇順。f32 の加算は結合則が成り立たない)
//! - 縦パスの結果を丸める(丸めるのは横パスの後の 1 回だけ)
//!
//! 一致は `palm_preprocess_tests.rs` が、旧実装(`image` をそのまま呼ぶ
//! `preprocess_for_palm_roi_reference`)との比較で固定している。

/// 1 軸分の Triangle リサンプリング重み。
/// 出力 `i` は、入力の `left[i]` から始まる連続した画素を
/// `weights[start[i]..start[i + 1]]` で重み付けした和になる。
pub(crate) struct TriangleAxis {
    left: Vec<usize>,
    start: Vec<usize>,
    weights: Vec<f32>,
}

impl TriangleAxis {
    /// 出力 `i` の (入力の開始位置, 重み)。
    #[inline]
    pub(crate) fn taps(&self, i: usize) -> (usize, &[f32]) {
        (
            self.left[i],
            &self.weights[self.start[i]..self.start[i + 1]],
        )
    }
}

/// 入力長 `src` を出力長 `dst` へ変換する重みを作る(`src` は 1 以上)。
/// `sample.rs` の `vertical_sample` / `horizontal_sample` が出力 1 画素ごとに行う計算と同じ式・同じ順。
// [TEST向き] 純粋関数。image 0.25.10 とのビット一致
pub(crate) fn triangle_axis(src: u32, dst: u32) -> TriangleAxis {
    let ratio = src as f32 / dst as f32;
    let sratio = if ratio < 1.0 { 1.0 } else { ratio };
    let support = 1.0f32 * sratio; // Triangle の support = 1.0
    let mut axis = TriangleAxis {
        left: Vec::with_capacity(dst as usize),
        start: Vec::with_capacity(dst as usize + 1),
        weights: Vec::new(),
    };
    axis.start.push(0);
    for out in 0..dst {
        let center = (out as f32 + 0.5) * ratio;
        let left = ((center - support).floor() as i64).clamp(0, src as i64 - 1);
        let right = ((center + support).ceil() as i64).clamp(left + 1, src as i64);
        let center = center - 0.5;
        let first = axis.weights.len();
        let mut sum = 0.0f32;
        for i in left..right {
            let x = (i as u32 as f32 - center) / sratio;
            let w = if x.abs() < 1.0 { 1.0 - x.abs() } else { 0.0 };
            axis.weights.push(w);
            sum += w;
        }
        for w in &mut axis.weights[first..] {
            *w /= sum;
        }
        axis.left.push(left as usize);
        axis.start.push(axis.weights.len());
    }
    axis
}

/// 縦パスの出力 1 行分(丸めない)。`src[first..]` から `stride` おきに `ws.len()` 行を読み、
/// 要素ごとに `((0 + r0*w0) + r1*w1) + ...` を行の昇順で計算して `acc` に入れる。
#[inline(never)]
pub(crate) fn accumulate_rows(
    acc: &mut [f32],
    src: &[u8],
    first: usize,
    stride: usize,
    ws: &[f32],
) {
    acc.fill(0.0);
    for (i, &w) in ws.iter().enumerate() {
        let row = &src[first + i * stride..][..acc.len()];
        for (a, &p) in acc.iter_mut().zip(row) {
            *a += p as f32 * w; // mul_add にしない(丸めが変わる)
        }
    }
}

/// 横パスの出力 1 画素分(RGB、丸め前)。左から右へ順に足す。
#[inline(always)]
fn sample_row(acc: &[f32], left: usize, ws: &[f32]) -> [f32; 3] {
    let mut t = [0.0f32; 3];
    for (p, &w) in acc[left * 3..(left + ws.len()) * 3].chunks_exact(3).zip(ws) {
        t[0] += p[0] * w; // mul_add にしない(丸めが変わる)
        t[1] += p[1] * w;
        t[2] += p[2] * w;
    }
    t
}

/// 横パスの出力 1 行分。clamp → round(.5 は 0 から遠い側)→ u8 → /255 の順で [0, 1] にする。
#[inline(never)]
pub(crate) fn resample_row(dst: &mut [f32], acc: &[f32], ax: &TriangleAxis) {
    for (i, px) in dst.chunks_exact_mut(3).enumerate() {
        let (left, ws) = ax.taps(i);
        let t = sample_row(acc, left, ws);
        for c in 0..3 {
            px[c] = t[c].clamp(0.0, 255.0).round() as u8 as f32 / 255.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{imageops::FilterType, ImageBuffer, Rgb};

    /// u8 に丸める**前**の値も `image` とビット一致すること。
    /// 丸め後の比較では、丸めの境目に当たらない誤差(FMA 化など)が隠れるため別に見る。
    /// `image` 側は画素を 1/256(2 の冪なので厳密)にした f32 画像で呼ぶと、丸めが入らない値を返す。
    #[test]
    fn unrounded_values_match_image_crate_bits() {
        for (w, h, nw, nh) in [
            (405usize, 270usize, 192usize, 128usize),
            (100, 60, 192, 115),
            (288, 288, 192, 192),
        ] {
            let mut s = 1u32;
            let src: Vec<u8> = (0..w * h * 3)
                .map(|_| {
                    s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                    (s >> 24) as u8
                })
                .collect();
            let img: ImageBuffer<Rgb<f32>, Vec<f32>> = ImageBuffer::from_raw(
                w as u32,
                h as u32,
                src.iter().map(|&v| v as f32 / 256.0).collect(),
            )
            .unwrap();
            let want: Vec<u32> =
                image::imageops::resize(&img, nw as u32, nh as u32, FilterType::Triangle)
                    .into_raw()
                    .iter()
                    .map(|v| (v * 256.0).to_bits())
                    .collect();

            let ay = triangle_axis(h as u32, nh as u32);
            let ax = triangle_axis(w as u32, nw as u32);
            let mut acc = vec![0.0f32; w * 3];
            let mut got: Vec<u32> = Vec::with_capacity(want.len());
            for y in 0..nh {
                let (top, ws) = ay.taps(y);
                accumulate_rows(&mut acc, &src, top * w * 3, w * 3, ws);
                for x in 0..nw {
                    let (left, ws) = ax.taps(x);
                    got.extend(sample_row(&acc, left, ws).map(f32::to_bits));
                }
            }
            let bad = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            assert_eq!(got.len(), want.len());
            assert_eq!(bad, 0, "{w}x{h}->{nw}x{nh}: {bad}/{} 要素が不一致", want.len());
        }
    }
}
