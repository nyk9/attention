//! ライブ/撮影画面用の、手の追跡(補完型)。
//!
//! Palm 検出は 1 枚ごとに独立なので、速い動きや手の向きの変化で 1〜数枚だけ手が抜けることがある。
//! 抜けた手だけ、**直前の骨格の位置**から切り出して Hand をもう一度実行して補う。
//!
//! - Palm 検出は毎フレーム行う(大きく動いた手は Palm の方が正確なため、置き換えはしない)
//! - 補った手も presence の閾値を毎回通す。直前の座標を写して「手あり」にすることはない
//! - **build-dict・撮影の合否判定では使わない**(学習用の特徴量を変えないため)

use crate::{normalize_radians, Hand, HandLandmarkPoint, PalmBox, HAND_CONF_THRESHOLD, HAND_CROP_ENLARGE, HAND_CROP_SHIFT_Y};
use anyhow::Result;

/// `0` で追跡を切る環境変数(見比べ用)
pub(crate) const TRACKING_ENV: &str = "ATTENTION_HAND_TRACKING";

/// 1 フレームで扱う手の最大数(`frame_hand_feature` と同じ)
const MAX_HANDS: usize = 2;
/// 直前の手と今の手を同じ手とみなす、中心間の距離の上限(手の大きさに対する比)
const MATCH_DIST: f32 = 1.5;
/// 補った手が、既にある手と同じ手(二重検出)とみなす中心間の距離(手の大きさに対する比)。
/// 両手が重なるサインで片手を消さないよう、外接矩形の重なりでは判定しない
const DUPLICATE_DIST: f32 = 0.35;
/// 補った手の大きさが、直前の手に対してこの範囲を外れたら採らない
const SIZE_RATIO: (f32, f32) = (0.5, 2.0);
/// クロップの作り方(MediaPipe の landmarks→ROI と同じ): 外接正方形の 2 倍、指先側へ 0.1 ずらす
const TRACK_CROP_SCALE: f32 = 2.0;
const TRACK_SHIFT_Y: f32 = -0.1;
/// クロップの範囲を決める点(開閉で大きく動く指先側を除く)
const TRACK_POINTS: [usize; 12] = [0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18];

#[derive(Default)]
pub(crate) struct HandTracker {
    prev: Vec<Hand>,
    disabled: bool,
}

impl HandTracker {
    pub(crate) fn from_env() -> Self {
        Self {
            prev: Vec::new(),
            disabled: std::env::var(TRACKING_ENV).is_ok_and(|v| v.trim() == "0"),
        }
    }

    /// Palm 由来の手(presence の閾値を通ったもの)を受け取り、抜けた手を補って返す。
    /// `run` は、枠を渡すと Hand を実行する(閾値未満でも返す)。
    pub(crate) fn step(
        &mut self,
        mut hands: Vec<Hand>,
        mut run: impl FnMut(&PalmBox) -> Result<Hand>,
    ) -> Result<Vec<Hand>> {
        if self.disabled {
            return Ok(hands);
        }
        for p in unmatched(&self.prev, &hands) {
            if hands.len() >= MAX_HANDS {
                break;
            }
            let p = &self.prev[p];
            let t = run(&palm_from_landmarks(&p.landmarks))?;
            if acceptable(&t, p, &hands) {
                hands.push(t);
            }
        }
        // 次のフレームで追うのは、特徴量に入る手(presence の高い順に 2 本)だけ
        let mut next = hands.clone();
        next.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
        next.truncate(MAX_HANDS);
        self.prev = next;
        Ok(hands)
    }
}

/// 直前の手のうち、今の手と対応が付かなかったものの添字。近い組から 1 対 1 で対応させる
fn unmatched(prev: &[Hand], cur: &[Hand]) -> Vec<usize> {
    let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
    for (i, p) in prev.iter().enumerate() {
        for (j, c) in cur.iter().enumerate() {
            let d = center_dist(p, c) / size(p).max(size(c));
            if d < MATCH_DIST {
                pairs.push((d, i, j));
            }
        }
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut pu, mut cu) = (vec![false; prev.len()], vec![false; cur.len()]);
    for (_, i, j) in pairs {
        if !pu[i] && !cu[j] {
            pu[i] = true;
            cu[j] = true;
        }
    }
    (0..prev.len()).filter(|&i| !pu[i]).collect()
}

fn acceptable(t: &Hand, prev: &Hand, existing: &[Hand]) -> bool {
    let ratio = size(t) / size(prev);
    t.confidence >= HAND_CONF_THRESHOLD
        && ratio >= SIZE_RATIO.0
        && ratio <= SIZE_RATIO.1
        && existing
            .iter()
            .all(|e| center_dist(t, e) / size(t).max(size(e)) > DUPLICATE_DIST)
}

fn center(h: &Hand) -> (f32, f32) {
    let n = h.landmarks.len().max(1) as f32;
    let (x, y) = h.landmarks.iter().fold((0.0, 0.0), |a, l| (a.0 + l.x, a.1 + l.y));
    (x / n, y / n)
}

fn center_dist(a: &Hand, b: &Hand) -> f32 {
    let (a, b) = (center(a), center(b));
    (a.0 - b.0).hypot(a.1 - b.1)
}

/// 手の大きさ = 21 点の外接矩形の長辺(px)
fn size(h: &Hand) -> f32 {
    let (mut x0, mut x1, mut y0, mut y1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
    for l in &h.landmarks {
        x0 = x0.min(l.x);
        x1 = x1.max(l.x);
        y0 = y0.min(l.y);
        y1 = y1.max(l.y);
    }
    (x1 - x0).max(y1 - y0).max(1.0)
}

/// 骨格 21 点から、次のフレームで手を探す枠を作る。
/// `preprocess_for_hand_landmark` が狙いのクロップになるように、枠の中心と大きさを逆算する。
pub(crate) fn palm_from_landmarks(l: &[HandLandmarkPoint]) -> PalmBox {
    let wrist = [l[0].x, l[0].y];
    // 手の向き: 手首 → 人差し指・中指・薬指の第二関節の加重平均
    let mid = [
        ((l[6].x + l[14].x) / 2.0 + l[10].x) / 2.0,
        ((l[6].y + l[14].y) / 2.0 + l[10].y) / 2.0,
    ];
    let theta = normalize_radians(
        std::f32::consts::FRAC_PI_2 - (-(mid[1] - wrist[1])).atan2(mid[0] - wrist[0]),
    );
    let (cs, sn) = (theta.cos(), theta.sin());
    // 手の向きに合わせて回した座標 (u, v) での外接矩形
    let (mut u0, mut u1, mut v0, mut v1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
    for i in TRACK_POINTS {
        let u = cs * l[i].x + sn * l[i].y;
        let v = -sn * l[i].x + cs * l[i].y;
        u0 = u0.min(u);
        u1 = u1.max(u);
        v0 = v0.min(v);
        v1 = v1.max(v);
    }
    let crop = (u1 - u0).max(v1 - v0).max(1.0) * TRACK_CROP_SCALE;
    let cu = (u0 + u1) / 2.0;
    let cv = (v0 + v1) / 2.0 + TRACK_SHIFT_Y * (v1 - v0);
    let side = crop / HAND_CROP_ENLARGE;
    let bv = cv - HAND_CROP_SHIFT_Y * side;
    let (bx, by) = (cs * cu - sn * bv, sn * cu + cs * bv);
    PalmBox {
        score: 1.0,
        x1: bx - side / 2.0,
        y1: by - side / 2.0,
        x2: bx + side / 2.0,
        y2: by + side / 2.0,
        // palm_rotation が使うのは [0]=手首 と [2]=手の向きの先
        keypoints: vec![wrist, mid, mid],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 上向きに開いた手。(x, y) = 手首、s = 手の高さ
    fn hand(x: f32, y: f32, s: f32, conf: f32) -> Hand {
        let mut p = vec![[0.0f32, 0.0]; 21];
        for f in 0..5 {
            for j in 0..4 {
                p[1 + f * 4 + j] = [(f as f32 - 2.0) * 0.15, -0.4 - 0.2 * j as f32];
            }
        }
        Hand {
            confidence: conf,
            handedness: 0.9,
            landmarks: p.iter().map(|q| HandLandmarkPoint { x: x + q[0] * s, y: y + q[1] * s, z: 0.0 }).collect(),
        }
    }

    fn must_not_run(_: &PalmBox) -> Result<Hand> {
        panic!("Hand を追加で実行してはいけない")
    }

    #[test]
    fn no_extra_inference_when_hand_is_still_detected() {
        let mut t = HandTracker::default();
        t.step(vec![hand(100.0, 300.0, 100.0, 0.9)], must_not_run).unwrap();
        let out = t.step(vec![hand(130.0, 300.0, 100.0, 0.9)], must_not_run).unwrap();
        assert_eq!(out.len(), 1);
    }

    #[test]
    fn missing_hand_is_filled_and_chained() {
        let mut t = HandTracker::default();
        t.step(vec![hand(100.0, 300.0, 100.0, 0.9)], must_not_run).unwrap();
        let out = t.step(vec![], |_| Ok(hand(110.0, 300.0, 100.0, 0.8))).unwrap();
        assert_eq!(out.len(), 1);
        // 補った手をさらに次で追える
        assert_eq!(t.step(vec![], |_| Ok(hand(120.0, 300.0, 100.0, 0.8))).unwrap().len(), 1);
    }

    #[test]
    fn low_presence_ends_the_track() {
        let mut t = HandTracker::default();
        t.step(vec![hand(100.0, 300.0, 100.0, 0.9)], must_not_run).unwrap();
        assert!(t.step(vec![], |_| Ok(hand(100.0, 300.0, 100.0, 0.49))).unwrap().is_empty());
        // 一度切れたら、もう追わない
        assert!(t.step(vec![], must_not_run).unwrap().is_empty());
    }

    #[test]
    fn filled_hand_that_lands_on_the_other_hand_is_dropped() {
        let mut t = HandTracker::default();
        let (a, b) = (hand(100.0, 300.0, 100.0, 0.9), hand(260.0, 300.0, 100.0, 0.9));
        t.step(vec![a.clone(), b], must_not_run).unwrap();
        let out = t.step(vec![a.clone()], |_| Ok(a.clone())).unwrap();
        assert_eq!(out.len(), 1);
    }

    #[test]
    fn size_jump_is_rejected() {
        let mut t = HandTracker::default();
        t.step(vec![hand(100.0, 300.0, 100.0, 0.9)], must_not_run).unwrap();
        assert!(t.step(vec![], |_| Ok(hand(100.0, 300.0, 30.0, 0.9))).unwrap().is_empty());
    }

    #[test]
    fn two_hands_are_matched_one_to_one() {
        // 2 本が近くにいて片方だけ検出されたとき、残った方だけを補う
        let (a, b) = (hand(100.0, 300.0, 100.0, 0.9), hand(180.0, 300.0, 100.0, 0.9));
        assert_eq!(unmatched(&[a.clone(), b.clone()], &[b]), vec![0]);
    }

    #[test]
    fn disabled_tracker_passes_hands_through() {
        let mut t = HandTracker { disabled: true, ..Default::default() };
        t.step(vec![hand(100.0, 300.0, 100.0, 0.9)], must_not_run).unwrap();
        assert!(t.step(vec![], must_not_run).unwrap().is_empty());
    }

    /// 枠から作られる実際のクロップが、手の向きによらず手全体を含む
    #[test]
    fn crop_contains_the_hand_for_any_orientation() {
        let base = hand(0.0, 0.0, 100.0, 0.9);
        let frame = ndarray::Array3::<u8>::zeros((8, 8, 3));
        for deg in [0.0f32, 45.0, 90.0, 180.0, 270.0] {
            let (s, c) = deg.to_radians().sin_cos();
            let pts: Vec<HandLandmarkPoint> = base.landmarks.iter()
                .map(|l| HandLandmarkPoint { x: 500.0 + c * l.x - s * l.y, y: 500.0 + s * l.x + c * l.y, z: 0.0 })
                .collect();
            let pre = crate::preprocess_for_hand_landmark(&frame, &palm_from_landmarks(&pts)).unwrap();
            for p in &pts {
                let (dx, dy) = (p.x - pre.cx_orig, p.y - pre.cy_orig);
                let u = pre.cos_r * dx + pre.sin_r * dy;
                let v = -pre.sin_r * dx + pre.cos_r * dy;
                assert!(u.abs().max(v.abs()) < pre.crop_size / 2.0, "{deg}度でクロップから出た");
            }
        }
    }
}
