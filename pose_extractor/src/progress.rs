//! 撮影進捗ツール(progress / session サブコマンド)
//!
//! - progress: data_dir をスキャンして words.tsv(語彙マスタ)と照合し、
//!   index.tsv を自動生成・更新して進捗表を表示する
//! - session: 録画フォルダ(OBS/QuickTime の保存先)を監視し、新しい録画を
//!   自動で命名・振り分け・記帳・手検出チェックまで行うガイド付きモード
//!
//! 設計方針: ファイルシステムが正、index.tsv は生成物。ただし
//! quality_flag / notes の2列だけは人が書く欄なので再スキャンでも保持する。

use anyhow::{Context, Result};
use ort::session::Session;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::BufRead;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

/// words.tsv の1行 = 撮影対象の単語
#[derive(Debug, Clone)]
pub struct WordSpec {
    pub word_id: String, // "001" のようなゼロ埋め文字列
    pub romaji: String,
    pub label_ja: String,
    pub stage: u32,        // 撮影ステージ(1 = 先頭10語)
    pub target_takes: u32, // 目標テイク数
}

/// index.tsv の1行 = 撮影済みテイク1本
#[derive(Debug, Clone)]
pub struct IndexRow {
    pub file_path: String, // data_dir からの相対パス
    pub word_id: String,
    pub word_romaji: String,
    pub word_label_ja: String,
    pub rep_idx: u32,
    pub recorded_at: String,
    pub duration_ms: u64,
    pub quality_flag: String, // "" / "ok" / "ng_hands" / 手書きの任意値
    pub notes: String,        // 手書き専用
}

/// スキャンで見つかったテイクファイル
pub(crate) struct ScannedTake {
    rel_path: String,
    word_id: String,
    romaji: String,
    rep_idx: u32,
    abs: PathBuf,
}

pub(crate) const INDEX_FILE: &str = "index.tsv";
pub(crate) const WORDS_FILE: &str = "words.tsv";
const INDEX_HEADER: &str =
    "file_path\tword_id\tword_romaji\tword_label_ja\trep_idx\trecorded_at\tduration_ms\tquality_flag\tnotes";

/// 撮影プロトコルの目安(3-4秒/動画)から大きく外れたら警告する範囲
pub(crate) const DURATION_MIN_MS: u64 = 2000;
pub(crate) const DURATION_MAX_MS: u64 = 10000;

/// 「手が連続して検出できた最長区間」がこの秒数に満たなければ ng_hands フラグ
/// (撮り直し推奨)。一人撮影では録画の前後に手を下げた時間ができるため、動画
/// 全体の平均カバレッジではなく、連続して手が検出できた最長区間の長さで判定する。
pub(crate) const MIN_HAND_RUN_SECONDS: f32 = 1.0;
/// 連続区間の判定で許容する瞬断(誤検出・モーションブラーによる1サンプル分の谷)。
/// これを超えて検出が途切れたら別区間として数え直す。
const MAX_RUN_GAP_SAMPLES: usize = 1;

/// Phase 0a の50語リスト(ろう者協力者レビュー前の暫定)。
/// stage 1 = 先頭10語(挨拶8 + わたし/あなた)、target_takes は編集可
const WORDS_TEMPLATE: &str = "\
word_id\tromaji\tlabel_ja\tstage\ttarget_takes
001\tkonnichiwa\tこんにちは\t1\t3
002\tohayou\tおはよう\t1\t3
003\tkonbanwa\tこんばんは\t1\t3
004\tsayounara\tさようなら\t1\t3
005\tarigatou\tありがとう\t1\t3
006\tsumimasen\tすみません\t1\t3
007\totsukaresama\tお疲れさま\t1\t3
008\tonegaishimasu\tお願いします\t1\t3
009\twatashi\tわたし\t1\t3
010\tanata\tあなた\t1\t3
011\tkare-kanojo\tかれ・かのじょ\t2\t3
012\tkore\tこれ\t2\t3
013\tsore\tそれ\t2\t3
014\tare\tあれ\t2\t3
015\thai\tはい\t2\t3
016\tiie\tいいえ\t2\t3
017\twakaru\tわかる\t2\t3
018\twakaranai\tわからない\t2\t3
019\tok\tOK\t2\t3
020\tii\tいい\t2\t3
021\tdame\tダメ\t2\t3
022\tmaamaa\tまあまあ\t2\t3
023\ttaberu\t食べる\t2\t3
024\tnomu\t飲む\t2\t3
025\tiku\t行く\t2\t3
026\tkuru\t来る\t2\t3
027\tmiru\t見る\t2\t3
028\tkiku\t聞く\t2\t3
029\thanasu\t話す\t2\t3
030\tkaku\t書く\t2\t3
031\tyomu\t読む\t2\t3
032\tsuki\t好き\t2\t3
033\tkirai\t嫌い\t2\t3
034\tdekiru\tできる\t2\t3
035\tookii\t大きい\t2\t3
036\tchiisai\t小さい\t2\t3
037\tatsui\t暑い\t2\t3
038\tsamui\t寒い\t2\t3
039\tatarashii\t新しい\t2\t3
040\tfurui\t古い\t2\t3
041\tichi\t1\t2\t3
042\tni\t2\t2\t3
043\tsan\t3\t2\t3
044\tyon\t4\t2\t3
045\tgo\t5\t2\t3
046\troku\t6\t2\t3
047\tnana\t7\t2\t3
048\thachi\t8\t2\t3
049\tkyuu\t9\t2\t3
050\tjuu\t10\t2\t3
";

// ===== エントリポイント =====

/// progress サブコマンド: スキャン → index.tsv 更新 → 進捗表示
pub fn run_progress(data_dir: &Path, check_only: bool) -> Result<()> {
    let words = load_words(data_dir)?;
    let (scanned, mut warnings) = scan_takes(data_dir)?;
    let existing = load_index(&data_dir.join(INDEX_FILE))?;
    let rows = merge_index(&scanned, &existing, &words, &mut warnings);

    for w in &warnings {
        eprintln!("警告: {}", w);
    }

    print_progress(&words, &rows);

    if check_only {
        println!("(--check のため index.tsv は更新していません)");
    } else {
        write_index(&data_dir.join(INDEX_FILE), &rows)?;
        println!("index.tsv を更新: {} 行", rows.len());
    }
    Ok(())
}

/// session サブコマンド: watch_dir を監視して自動取り込み
pub fn run_session(data_dir: &Path, watch_dir: &Path, no_hand_check: bool) -> Result<()> {
    if !watch_dir.is_dir() {
        anyhow::bail!("監視フォルダがありません: {}", watch_dir.display());
    }
    if watch_dir.canonicalize().ok() == data_dir.canonicalize().ok() {
        anyhow::bail!("--watch と --data-dir に同じフォルダは指定できません");
    }

    let words = load_words(data_dir)?;

    // 開始時に index を実ファイルと同期しておく
    let (scanned, mut warnings) = scan_takes(data_dir)?;
    let existing = load_index(&data_dir.join(INDEX_FILE))?;
    let mut rows = merge_index(&scanned, &existing, &words, &mut warnings);
    for w in &warnings {
        eprintln!("警告: {}", w);
    }
    write_index(&data_dir.join(INDEX_FILE), &rows)?;

    // 手検出チェッカー(Palm + Hand ONNX)。--no-hand-check なら読み込まない
    let mut checker = if no_hand_check {
        None
    } else {
        println!("手検出モデルを読み込み中...");
        Some(HandChecker::new()?)
    };

    // stdin からのコマンドを別スレッドで受ける
    // (監視ループを止めずにキー入力を拾うため、チャネル越しに渡す)
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            match line {
                Ok(l) => {
                    if tx.send(l.trim().to_string()).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });

    println!("\n=== 撮影セッション開始 ===");
    println!("監視フォルダ : {}", watch_dir.display());
    println!("取り込み先   : {}", data_dir.display());
    println!("コマンド: s+Enter=現在の単語をスキップ / p+Enter=進捗表示 / q+Enter=終了");
    println!("(録画を止めてファイルが書き終わると自動で取り込みます)\n");
    print_progress(&words, &rows);

    let mut skipped: HashSet<String> = HashSet::new();
    // 開始時点で監視フォルダにあるファイルは取り込み対象にしない
    // (過去の録画を誤って飲み込まないため)
    // value = (サイズ, サイズが変わらなかった連続回数, 取り込み済みか)
    let mut tracked: HashMap<PathBuf, (u64, u32, bool)> = HashMap::new();
    for f in list_watch_files(watch_dir)? {
        tracked.insert(f, (0, 0, true));
    }

    announce_next(&words, &rows, &skipped);
    let mut done_announced = false;

    loop {
        // --- コマンド処理 ---
        while let Ok(cmd) = rx.try_recv() {
            match cmd.as_str() {
                "q" => {
                    write_index(&data_dir.join(INDEX_FILE), &rows)?;
                    println!("セッション終了。index.tsv を保存しました");
                    return Ok(());
                }
                "s" => {
                    if let Some(w) = next_word(&words, &rows, &skipped) {
                        println!("スキップ: {} {}", w.word_id, w.label_ja);
                        skipped.insert(w.word_id.clone());
                        announce_next(&words, &rows, &skipped);
                    } else {
                        println!("スキップ対象がありません");
                    }
                }
                "p" => print_progress(&words, &rows),
                "" => {}
                other => println!("不明なコマンド: {} (s/p/q)", other),
            }
        }

        // --- 監視フォルダの新ファイル検出 ---
        for f in list_watch_files(watch_dir)? {
            let size = std::fs::metadata(&f).map(|m| m.len()).unwrap_or(0);
            let entry = tracked.entry(f.clone()).or_insert((0, 0, false));
            if entry.2 {
                continue; // 取り込み済み or 開始前から存在
            }
            // 録画中はファイルが伸び続けるので、サイズが3回(約1.5秒)
            // 変わらなくなってから「書き終わった」とみなす
            if size > 0 && size == entry.0 {
                entry.1 += 1;
            } else {
                entry.0 = size;
                entry.1 = 0;
            }
            if entry.1 >= 3 {
                entry.2 = true;
                match next_word(&words, &rows, &skipped) {
                    Some(word) => {
                        let word = word.clone();
                        println!("\n[検出] {}", f.display());
                        match ingest(&f, &word, data_dir, &mut rows, checker.as_mut()) {
                            Ok(()) => {
                                write_index(&data_dir.join(INDEX_FILE), &rows)?;
                                announce_next(&words, &rows, &skipped);
                            }
                            Err(e) => eprintln!("取り込み失敗: {:#}", e),
                        }
                    }
                    None => {
                        println!(
                            "全単語が目標数に達しているため取り込みません: {}",
                            f.display()
                        );
                    }
                }
            }
        }

        if next_word(&words, &rows, &skipped).is_none() && !done_announced {
            println!("\n目標のテイク数にすべて到達しました(スキップ分を除く)。q+Enter で終了してください");
            done_announced = true;
        }

        std::thread::sleep(std::time::Duration::from_millis(500));
    }
}

// ===== words.tsv =====

/// words.tsv を読み込む。無ければ50語テンプレートを書き出してから読む
fn load_words(data_dir: &Path) -> Result<Vec<WordSpec>> {
    let path = data_dir.join(WORDS_FILE);
    if !path.exists() {
        std::fs::create_dir_all(data_dir)
            .with_context(|| format!("create dir {}", data_dir.display()))?;
        std::fs::write(&path, WORDS_TEMPLATE)
            .with_context(|| format!("write {}", path.display()))?;
        println!(
            "words.tsv が無かったため50語テンプレートを作成しました: {}",
            path.display()
        );
        println!("(romaji / stage / target_takes は自由に編集してください。語彙はろう者協力者レビュー前の暫定です)");
    }

    read_words(data_dir)
}

/// words.tsv を**読むだけ**(無くてもテンプレートを書き出さない)。撮影モード(live/capture.rs)は
/// 本物のデータに書き込むので、書き出す `load_words` ではなくこちらを使う
pub(crate) fn read_words(data_dir: &Path) -> Result<Vec<WordSpec>> {
    let path = data_dir.join(WORDS_FILE);
    let content = std::fs::read_to_string(&path)
        .with_context(|| format!("words.tsv を読めません: {}", path.display()))?;
    let mut words = Vec::new();
    for (lineno, line) in content.lines().enumerate() {
        let line = line.trim_end();
        if line.is_empty() || line.starts_with('#') || line.starts_with("word_id") {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 5 {
            eprintln!("警告: words.tsv {}行目の列数が不足、無視します", lineno + 1);
            continue;
        }
        words.push(WordSpec {
            word_id: cols[0].to_string(),
            romaji: cols[1].to_string(),
            label_ja: cols[2].to_string(),
            stage: cols[3].parse().unwrap_or(99),
            target_takes: cols[4].parse().unwrap_or(1),
        });
    }
    if words.is_empty() {
        anyhow::bail!("words.tsv に単語がありません: {}", path.display());
    }
    Ok(words)
}

// ===== スキャンと index.tsv =====

/// `<word_id>_<romaji>` 形式のディレクトリ名を分解する。
/// word_id は数字のみ。最初の '_' で分割する(romaji 側の '-' は許容)
// [TEST向き] 純粋な文字列処理。境界('_'なし・数字でない・空)
fn parse_take_dir(name: &str) -> Option<(String, String)> {
    let pos = name.find('_')?;
    let (id, rest) = name.split_at(pos);
    let romaji = &rest[1..];
    if id.is_empty() || romaji.is_empty() {
        return None;
    }
    if !id.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some((id.to_string(), romaji.to_string()))
}

/// テイクファイルの stem("01" など)をテイク番号にする。数字のみ許可
// [TEST向き] "01"→1、"1"→1、非数字→None
fn parse_rep_stem(stem: &str) -> Option<u32> {
    if stem.is_empty() || !stem.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    stem.parse().ok()
}

/// data_dir を走査して実在するテイクファイルを集める
pub(crate) fn scan_takes(data_dir: &Path) -> Result<(Vec<ScannedTake>, Vec<String>)> {
    let mut takes = Vec::new();
    let mut warnings = Vec::new();

    if !data_dir.is_dir() {
        return Ok((takes, warnings)); // まだ何も撮っていない状態は正常
    }

    for entry in std::fs::read_dir(data_dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_dir() {
            continue; // words.tsv / index.tsv など
        }
        let dir_name = entry.file_name().to_string_lossy().to_string();
        let Some((word_id, romaji)) = parse_take_dir(&dir_name) else {
            warnings.push(format!(
                "ディレクトリ名が <word_id>_<romaji> 形式ではありません: {}",
                dir_name
            ));
            continue;
        };

        for f in std::fs::read_dir(&path)? {
            let f = f?;
            let fp = f.path();
            if !fp.is_file() {
                continue;
            }
            let ext_ok = fp
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| crate::VIDEO_EXTS.contains(&s.to_lowercase().as_str()))
                .unwrap_or(false);
            if !ext_ok {
                continue;
            }
            let stem = fp
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_default();
            let Some(rep_idx) = parse_rep_stem(&stem) else {
                warnings.push(format!(
                    "テイク番号がファイル名から読めません(数字のみ想定): {}/{}",
                    dir_name,
                    fp.file_name().unwrap_or_default().to_string_lossy()
                ));
                continue;
            };
            let rel_path = format!(
                "{}/{}",
                dir_name,
                fp.file_name().unwrap_or_default().to_string_lossy()
            );
            takes.push(ScannedTake {
                rel_path,
                word_id: word_id.clone(),
                romaji: romaji.clone(),
                rep_idx,
                abs: fp,
            });
        }
    }
    takes.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    Ok((takes, warnings))
}

/// 既存 index.tsv を読む(無ければ空)。quality_flag / notes の保持が目的
pub(crate) fn load_index(path: &Path) -> Result<Vec<IndexRow>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let content = std::fs::read_to_string(path)?;
    let mut rows = Vec::new();
    for line in content.lines().skip(1) {
        if line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 9 {
            eprintln!("警告: index.tsv の行を読み飛ばしました(列数不足): {}", line);
            continue;
        }
        rows.push(IndexRow {
            file_path: cols[0].to_string(),
            word_id: cols[1].to_string(),
            word_romaji: cols[2].to_string(),
            word_label_ja: cols[3].to_string(),
            rep_idx: cols[4].parse().unwrap_or(0),
            recorded_at: cols[5].to_string(),
            duration_ms: cols[6].parse().unwrap_or(0),
            quality_flag: cols[7].to_string(),
            notes: cols[8].to_string(),
        });
    }
    Ok(rows)
}

/// スキャン結果と既存 index をマージする。
/// - 既存行: そのまま保持(quality_flag / notes を消さない)
/// - 新規ファイル: ffprobe して行を作る
/// - 実体が消えたファイルの行: 落とす(警告を出す)
pub(crate) fn merge_index(
    scanned: &[ScannedTake],
    existing: &[IndexRow],
    words: &[WordSpec],
    warnings: &mut Vec<String>,
) -> Vec<IndexRow> {
    let existing_map: BTreeMap<&str, &IndexRow> = existing
        .iter()
        .map(|r| (r.file_path.as_str(), r))
        .collect();
    let scanned_paths: HashSet<&str> = scanned.iter().map(|t| t.rel_path.as_str()).collect();
    let word_map: HashMap<&str, &WordSpec> =
        words.iter().map(|w| (w.word_id.as_str(), w)).collect();

    for r in existing {
        if !scanned_paths.contains(r.file_path.as_str()) {
            warnings.push(format!(
                "index にあるが実体が見つかりません(削除済み?): {}",
                r.file_path
            ));
        }
    }

    let mut rows = Vec::new();
    for t in scanned {
        if let Some(old) = existing_map.get(t.rel_path.as_str()) {
            rows.push((*old).clone());
            continue;
        }

        // words.tsv との照合(typo検出)
        let label = match word_map.get(t.word_id.as_str()) {
            Some(w) => {
                if w.romaji != t.romaji {
                    warnings.push(format!(
                        "romaji が words.tsv と一致しません: {} (words.tsv では {})",
                        t.rel_path, w.romaji
                    ));
                }
                w.label_ja.clone()
            }
            None => {
                warnings.push(format!(
                    "words.tsv に無い word_id です(typo?): {}",
                    t.rel_path
                ));
                String::new()
            }
        };

        // 新規ファイル: 長さと撮影日時を取得
        let (duration_ms, recorded_at) = match crate::probe_video(&t.abs) {
            Ok(info) => {
                let mtime = std::fs::metadata(&t.abs)
                    .and_then(|m| m.modified())
                    .unwrap_or(SystemTime::now());
                let dt: chrono::DateTime<chrono::Local> = mtime.into();
                (
                    (info.duration * 1000.0) as u64,
                    dt.format("%Y-%m-%d %H:%M:%S").to_string(),
                )
            }
            Err(e) => {
                warnings.push(format!("ffprobe 失敗(壊れたファイル?): {} ({})", t.rel_path, e));
                (0, String::new())
            }
        };

        if duration_ms > 0 && !(DURATION_MIN_MS..=DURATION_MAX_MS).contains(&duration_ms) {
            warnings.push(format!(
                "長さがプロトコル目安(3-4秒)から外れています: {} ({:.1}秒)",
                t.rel_path,
                duration_ms as f64 / 1000.0
            ));
        }

        rows.push(IndexRow {
            file_path: t.rel_path.clone(),
            word_id: t.word_id.clone(),
            word_romaji: t.romaji.clone(),
            word_label_ja: label,
            rep_idx: t.rep_idx,
            recorded_at,
            duration_ms,
            quality_flag: String::new(),
            notes: String::new(),
        });
    }
    rows.sort_by(|a, b| a.file_path.cmp(&b.file_path));
    rows
}

/// TSV に書けない文字(タブ・改行)を空白に潰す
// [TEST向き] 純粋関数
fn sanitize_tsv(s: &str) -> String {
    s.replace(['\t', '\n', '\r'], " ")
}

/// index.tsv の本文(ヘッダ + 全行)
fn render_index(rows: &[IndexRow]) -> String {
    let mut out = String::new();
    out.push_str(INDEX_HEADER);
    out.push('\n');
    for r in rows {
        out.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            sanitize_tsv(&r.file_path),
            sanitize_tsv(&r.word_id),
            sanitize_tsv(&r.word_romaji),
            sanitize_tsv(&r.word_label_ja),
            r.rep_idx,
            sanitize_tsv(&r.recorded_at),
            r.duration_ms,
            sanitize_tsv(&r.quality_flag),
            sanitize_tsv(&r.notes),
        ));
    }
    out
}

/// 書き込み途中の index.tsv(一時ファイル)。`commit` で本物に置き換える。
/// 一時ファイルに全部書いて fsync してから `rename` で置き換えるので、書き込みの途中で落ちても
/// 元の index.tsv は壊れない(rename は同じフォルダ内なら一瞬で終わる)
pub(crate) struct StagedIndex {
    tmp: PathBuf,
    dest: PathBuf,
}

impl StagedIndex {
    /// 本物の index.tsv を置き換える
    pub(crate) fn commit(self) -> Result<()> {
        let r = std::fs::rename(&self.tmp, &self.dest).with_context(|| {
            format!("rename {} -> {}", self.tmp.display(), self.dest.display())
        });
        if r.is_err() {
            // 置き換えられなかった一時ファイルを残さない(本物の index.tsv はそのまま)
            let _ = std::fs::remove_file(&self.tmp);
        }
        r
    }

    /// 置き換えずに一時ファイルを捨てる
    pub(crate) fn abort(self) {
        let _ = std::fs::remove_file(&self.tmp);
    }
}

/// index.tsv の新しい中身を一時ファイルに書く(本物はまだ触らない)
pub(crate) fn stage_index(path: &Path, rows: &[IndexRow]) -> Result<StagedIndex> {
    use std::io::Write;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| INDEX_FILE.to_string());
    let tmp = path.with_file_name(format!(".{}.tmp-{}", name, std::process::id()));
    let result = (|| -> Result<()> {
        let mut f = std::fs::File::create(&tmp)
            .with_context(|| format!("create {}", tmp.display()))?;
        f.write_all(render_index(rows).as_bytes())
            .with_context(|| format!("write {}", tmp.display()))?;
        f.sync_all().with_context(|| format!("sync {}", tmp.display()))?;
        Ok(())
    })();
    if let Err(e) = result {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(StagedIndex {
        tmp,
        dest: path.to_path_buf(),
    })
}

/// index.tsv を書く。一時ファイル経由のアトミックな置き換え(`stage_index` + `commit`)
pub(crate) fn write_index(path: &Path, rows: &[IndexRow]) -> Result<()> {
    stage_index(path, rows)?.commit()
}

// ===== 進捗集計 =====

/// word_id ごとの (有効テイク数, NGテイク数)。
/// quality_flag が "ng" で始まる行は有効数に数えない
pub(crate) fn take_counts(rows: &[IndexRow]) -> HashMap<String, (u32, u32)> {
    let mut counts: HashMap<String, (u32, u32)> = HashMap::new();
    for r in rows {
        let e = counts.entry(r.word_id.clone()).or_default();
        if r.quality_flag.starts_with("ng") {
            e.1 += 1;
        } else {
            e.0 += 1;
        }
    }
    counts
}

fn print_progress(words: &[WordSpec], rows: &[IndexRow]) {
    let counts = take_counts(rows);

    let mut stages: BTreeMap<u32, Vec<&WordSpec>> = BTreeMap::new();
    for w in words {
        stages.entry(w.stage).or_default().push(w);
    }

    println!("=== 撮影進捗 ===");
    let mut total_done_words = 0usize;
    let mut total_takes = 0u32;
    let mut total_target = 0u32;

    for (stage, ws) in &stages {
        let mut stage_takes = 0u32;
        let mut stage_target = 0u32;
        println!("--- stage {} ---", stage);
        for w in ws {
            let (ok, ng) = counts.get(&w.word_id).copied().unwrap_or((0, 0));
            let status = if ok >= w.target_takes {
                total_done_words += 1;
                "完了".to_string()
            } else if ok > 0 {
                format!("あと{}", w.target_takes - ok)
            } else {
                "未着手".to_string()
            };
            let ng_str = if ng > 0 {
                format!(" (NG {})", ng)
            } else {
                String::new()
            };
            println!(
                "  {} {:<14} {}\t{}/{} {}{}",
                w.word_id, w.romaji, w.label_ja, ok, w.target_takes, status, ng_str
            );
            stage_takes += ok.min(w.target_takes);
            stage_target += w.target_takes;
        }
        println!("  stage {} 小計: {}/{}", stage, stage_takes, stage_target);
        total_takes += stage_takes;
        total_target += stage_target;
    }

    let pct = if total_target > 0 {
        total_takes as f32 / total_target as f32 * 100.0
    } else {
        0.0
    };
    println!(
        "合計: {}/{} テイク ({:.0}%)  完了 {}語 / 全{}語",
        total_takes,
        total_target,
        pct,
        total_done_words,
        words.len()
    );
}

// ===== session: 次の単語と取り込み =====

/// 次に撮るべき単語: stage 順 → words.tsv の行順で、
/// 有効テイク数が目標未満かつスキップされていない最初の単語
pub(crate) fn next_word<'a>(
    words: &'a [WordSpec],
    rows: &[IndexRow],
    skipped: &HashSet<String>,
) -> Option<&'a WordSpec> {
    let counts = take_counts(rows);
    let mut sorted: Vec<&WordSpec> = words.iter().collect();
    sorted.sort_by_key(|w| w.stage); // 同 stage 内は words.tsv の行順(安定ソート)
    sorted.into_iter().find(|w| {
        if skipped.contains(&w.word_id) {
            return false;
        }
        let (ok, _) = counts.get(&w.word_id).copied().unwrap_or((0, 0));
        ok < w.target_takes
    })
}

fn announce_next(words: &[WordSpec], rows: &[IndexRow], skipped: &HashSet<String>) {
    match next_word(words, rows, skipped) {
        Some(w) => {
            let counts = take_counts(rows);
            let (ok, _) = counts.get(&w.word_id).copied().unwrap_or((0, 0));
            println!(
                "\n次: {} {} ({}) {}/{} → 録画してください",
                w.word_id, w.label_ja, w.romaji, ok, w.target_takes
            );
        }
        None => println!("\n(次に撮る単語はありません)"),
    }
}

/// 実ファイルのスキャン結果から見た、その語の次のテイク番号(最大番号 + 1)。
/// `merge_index` の結果の行は実ファイルと 1 対 1 なので、`next_rep_idx` と同じ値になる(ffprobe を呼ばない版)
// [TEST向き] 純粋関数
pub(crate) fn scanned_next_rep(scanned: &[ScannedTake], word_id: &str) -> u32 {
    scanned
        .iter()
        .filter(|t| t.word_id == word_id)
        .map(|t| t.rep_idx)
        .max()
        .unwrap_or(0)
        + 1
}

/// 既存テイクの最大番号 + 1(欠番があっても衝突しない)
// [TEST向き] 純粋関数
pub(crate) fn next_rep_idx(rows: &[IndexRow], word_id: &str) -> u32 {
    rows.iter()
        .filter(|r| r.word_id == word_id)
        .map(|r| r.rep_idx)
        .max()
        .unwrap_or(0)
        + 1
}

/// 監視フォルダ内の動画ファイル一覧(隠しファイル除外)
fn list_watch_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with('.') {
            continue;
        }
        let ext_ok = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| crate::VIDEO_EXTS.contains(&s.to_lowercase().as_str()))
            .unwrap_or(false);
        if ext_ok {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

/// rename を試し、別ボリューム間(クロスデバイス)なら copy + remove にフォールバック
pub(crate) fn move_file(src: &Path, dest: &Path) -> Result<()> {
    if std::fs::rename(src, dest).is_ok() {
        return Ok(());
    }
    std::fs::copy(src, dest)
        .with_context(|| format!("copy {} -> {}", src.display(), dest.display()))?;
    if let Err(e) = std::fs::remove_file(src) {
        // 元を消せない(Windows では、録画ソフトが開いたままのファイルは消せない)ときは、
        // コピーの方を消して「移していない」状態に戻す(二重に残さない)
        // ただし元がもう無いなら、コピーが唯一の録画なので消さない
        if src.exists() {
            let _ = std::fs::remove_file(dest);
        }
        return Err(e).with_context(|| format!("remove {}", src.display()));
    }
    Ok(())
}

/// 1ファイルを取り込む: 命名・移動(必要なら mp4 へコンテナ詰め替え)・
/// ffprobe・手検出チェック・index 行追加
fn ingest(
    src: &Path,
    word: &WordSpec,
    data_dir: &Path,
    rows: &mut Vec<IndexRow>,
    checker: Option<&mut HandChecker>,
) -> Result<()> {
    let rep = next_rep_idx(rows, &word.word_id);
    let dir_name = take_dir_name(word);
    let dest_dir = data_dir.join(&dir_name);
    std::fs::create_dir_all(&dest_dir)?;

    let src_ext = src
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_lowercase())
        .unwrap_or_default();

    let mut dest_name = take_file_name(rep, "mp4");
    let mut dest = dest_dir.join(&dest_name);

    if src_ext == "mp4" {
        move_file(src, &dest)?;
    } else {
        // mkv(OBS既定)等はコンテナだけ mp4 に詰め替える(-c copy なので再エンコードなし・高速)
        let status = Command::new("ffmpeg")
            .args([
                "-y",
                "-loglevel",
                "error",
                "-i",
                &src.to_string_lossy(),
                "-c",
                "copy",
                &dest.to_string_lossy(),
            ])
            .stdin(std::process::Stdio::null())
            .status();
        match status {
            Ok(s) if s.success() => {
                std::fs::remove_file(src).ok();
            }
            _ => {
                // 詰め替え失敗時は元の拡張子のまま移動(取り込み自体は続行)
                eprintln!("  mp4への詰め替えに失敗、元の形式のまま取り込みます");
                let _ = std::fs::remove_file(&dest); // 失敗時の中途半端なファイルを掃除
                dest_name = take_file_name(rep, &src_ext);
                dest = dest_dir.join(&dest_name);
                move_file(src, &dest)?;
            }
        }
    }

    let info = crate::probe_video(&dest)?;
    let duration_ms = (info.duration * 1000.0) as u64;
    println!(
        "  → {}/{} に取り込み ({:.1}秒)",
        dir_name,
        dest_name,
        info.duration
    );
    if !(DURATION_MIN_MS..=DURATION_MAX_MS).contains(&duration_ms) {
        println!(
            "  注意: 長さがプロトコル目安(3-4秒)から外れています ({:.1}秒)",
            info.duration
        );
    }

    let mut quality_flag = String::new();
    if let Some(c) = checker {
        match c.coverage(&dest) {
            Ok((left, right)) => {
                let best = left.max(right);
                quality_flag = quality_flag_for_run(best).to_string();
                println!(
                    "  手検出: L連続{:.1}秒 R連続{:.1}秒 → {}",
                    left, right, quality_flag
                );
                if quality_flag == "ng_hands" {
                    println!(
                        "  → 撮り直し推奨(手が連続して検出できた時間が{:.1}秒未満です。このテイクは NG フラグ付きで記録し、目標数には数えません)",
                        MIN_HAND_RUN_SECONDS
                    );
                }
            }
            Err(e) => eprintln!("  手検出チェック失敗(スキップ): {:#}", e),
        }
    }

    rows.push(new_take_row(
        word,
        rep,
        &dest_name,
        now_recorded_at(),
        duration_ms,
        quality_flag,
    ));
    Ok(())
}

/// 取り込み先のフォルダ名(`<word_id>_<romaji>`)
// [TEST向き] 純粋関数
pub(crate) fn take_dir_name(word: &WordSpec) -> String {
    format!("{}_{}", word.word_id, word.romaji)
}

/// テイクのファイル名(`<NN>.<ext>`。2 桁にゼロ埋め)
// [TEST向き] 純粋関数
pub(crate) fn take_file_name(rep: u32, ext: &str) -> String {
    format!("{:02}.{}", rep, ext)
}

/// 「手が連続して検出できた最長区間(秒)」から quality_flag を決める。
/// `MIN_HAND_RUN_SECONDS` 以上なら "ok"、満たなければ "ng_hands"(撮り直し推奨。目標数には数えない)
// [TEST向き] 純粋関数。境界(ちょうど 1.0 秒は ok)
pub(crate) fn quality_flag_for_run(best_run_secs: f32) -> &'static str {
    if best_run_secs >= MIN_HAND_RUN_SECONDS {
        "ok"
    } else {
        "ng_hands"
    }
}

/// いまの時刻を index.tsv の recorded_at の形式にする
pub(crate) fn now_recorded_at() -> String {
    let now: chrono::DateTime<chrono::Local> = SystemTime::now().into();
    now.format("%Y-%m-%d %H:%M:%S").to_string()
}

/// index.tsv の新しい 1 行(`dest_name` は `<NN>.<ext>`)
pub(crate) fn new_take_row(
    word: &WordSpec,
    rep: u32,
    dest_name: &str,
    recorded_at: String,
    duration_ms: u64,
    quality_flag: String,
) -> IndexRow {
    IndexRow {
        file_path: format!("{}/{}", take_dir_name(word), dest_name),
        word_id: word.word_id.clone(),
        word_romaji: word.romaji.clone(),
        word_label_ja: word.label_ja.clone(),
        rep_idx: rep,
        recorded_at,
        duration_ms,
        quality_flag,
        notes: String::new(),
    }
}

// ===== build-dict 用エクスポート =====

/// エクスポート対象かどうか。NG フラグ(ng で始まる)は take_counts と同じ規則で除外。
/// stage は words.tsv から引いた値(無い word_id は None)。stage_filter 指定時、
/// words.tsv に無い語は stage 不明なので除外する
// [TEST向き] 純粋関数。ng 判定と stage フィルタの組み合わせ
fn should_export(quality_flag: &str, stage: Option<u32>, stage_filter: Option<u32>) -> bool {
    if quality_flag.starts_with("ng") {
        return false;
    }
    match (stage_filter, stage) {
        (None, _) => true,
        (Some(f), Some(s)) => f == s,
        (Some(_), None) => false,
    }
}

/// エクスポート先のファイル名: `<romaji>-<rep 2桁>.<ext>`。stem が build-dict のタグ名になり、
/// transformer_burn 側の label_from_stem が末尾 `-NN` を剥がして romaji ラベルに戻す。
/// テイク番号は raw_jsl の番号をそのまま使う(NG 除外で欠番になっても付け替えない。
/// stage 1 の手動整理と同じ流儀: konnichiwa-05..07 など)
// [TEST向き] 純粋関数。2桁ゼロ埋め・拡張子引き継ぎ・romaji 中の '-' 許容
fn export_file_name(romaji: &str, rep_idx: u32, ext: &str) -> String {
    format!("{}-{:02}.{}", romaji, rep_idx, ext)
}

/// words.tsv に現れる stage の一覧(昇順・重複なし)。エクスポートウィザードの選択肢用
pub fn list_stages(data_dir: &Path) -> Result<Vec<u32>> {
    let words = load_words(data_dir)?;
    let set: BTreeSet<u32> = words.iter().map(|w| w.stage).collect();
    Ok(set.into_iter().collect())
}

/// 撮影テイクを build-dict が読めるフラット構成(<romaji>-<rep>.mp4)へエクスポートする。
/// index.tsv を実ファイルと同期した内容から NG フラグ以外のテイクを選び、out_dir へ
/// ハードリンク(別ボリューム等で失敗したらコピー)する。data_dir 側には書き込まない。
/// 戻り値はエクスポートした本数
pub fn run_export(data_dir: &Path, out_dir: &Path, stage_filter: Option<u32>) -> Result<usize> {
    let words = load_words(data_dir)?;
    let (scanned, mut warnings) = scan_takes(data_dir)?;
    let existing = load_index(&data_dir.join(INDEX_FILE))?;
    let rows = merge_index(&scanned, &existing, &words, &mut warnings);
    for w in &warnings {
        eprintln!("警告: {}", w);
    }

    let word_map: HashMap<&str, &WordSpec> =
        words.iter().map(|w| (w.word_id.as_str(), w)).collect();

    std::fs::create_dir_all(out_dir)
        .with_context(|| format!("create dir {}", out_dir.display()))?;

    let mut exported = 0usize;
    let mut skipped_ng = 0usize;
    let mut per_word: HashMap<String, u32> = HashMap::new();
    for r in &rows {
        let stage = word_map.get(r.word_id.as_str()).map(|w| w.stage);
        if !should_export(&r.quality_flag, stage, stage_filter) {
            // サマリ用: 対象 stage 内の NG だけ数える(フィルタ外の語はそもそも対象外)
            let in_scope = stage_filter.is_none() || stage == stage_filter;
            if r.quality_flag.starts_with("ng") && in_scope {
                skipped_ng += 1;
            }
            continue;
        }
        let src = data_dir.join(&r.file_path);
        let ext = src
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_lowercase())
            .unwrap_or_else(|| "mp4".into());
        let dest = out_dir.join(export_file_name(&r.word_romaji, r.rep_idx, &ext));
        if dest.exists() {
            std::fs::remove_file(&dest)
                .with_context(|| format!("remove {}", dest.display()))?;
        }
        if std::fs::hard_link(&src, &dest).is_err() {
            std::fs::copy(&src, &dest)
                .with_context(|| format!("copy {} -> {}", src.display(), dest.display()))?;
        }
        *per_word.entry(r.word_id.clone()).or_default() += 1;
        exported += 1;
    }

    println!("\n=== エクスポート結果: {} ===", out_dir.display());
    for w in &words {
        if stage_filter.is_some() && stage_filter != Some(w.stage) {
            continue;
        }
        let n = per_word.get(&w.word_id).copied().unwrap_or(0);
        let mark = if n >= w.target_takes {
            String::new()
        } else {
            format!(" ← 目標 {} に未達", w.target_takes)
        };
        println!("  {} {:<14} {} 本{}", w.word_id, w.romaji, n, mark);
    }
    println!("合計 {} 本(NG フラグで除外 {} 本)", exported, skipped_ng);
    Ok(exported)
}

// ===== 手検出チェック(段階4) =====

/// サンプル列(検出できた/できなかった)のうち、連続して検出できた最長区間を秒で返す。
/// モーションブラー等による瞬断は MAX_RUN_GAP_SAMPLES 個までなら同一区間とみなして橋渡しする。
// [TEST向き] 純粋関数。ギャップ許容の境界ケースを固定
fn longest_run_seconds(hits: &[bool], samples_per_sec: f32) -> f32 {
    let mut best = 0usize;
    let mut run = 0usize;
    let mut gap = 0usize;
    for &h in hits {
        if h {
            run += 1;
            gap = 0;
        } else {
            gap += 1;
            if gap > MAX_RUN_GAP_SAMPLES {
                best = best.max(run);
                run = 0;
            }
        }
    }
    best = best.max(run);
    best as f32 / samples_per_sec
}

/// 取り込んだテイクに Palm + Hand 検出をサンプルフレームだけ実行して
/// 左右それぞれ「連続して検出できた最長区間」を秒で返す(全フレームは回さないので数秒で終わる)
pub(crate) struct HandChecker {
    palm: Session,
    hand: Session,
    anchors: Vec<[f32; 2]>,
}

impl HandChecker {
    pub(crate) fn new() -> Result<Self> {
        let palm = Session::builder()?
            .commit_from_file(crate::PALM_MODEL)
            .with_context(|| format!("failed to load palm model: {}", crate::PALM_MODEL))?;
        let hand = Session::builder()?
            .commit_from_file(crate::HAND_MODEL)
            .with_context(|| format!("failed to load hand model: {}", crate::HAND_MODEL))?;
        Ok(Self {
            palm,
            hand,
            anchors: crate::load_palm_anchors(),
        })
    }

    /// 毎秒3フレーム程度をサンプリングして (左手の連続検出最長秒数, 右手の連続検出最長秒数) を返す
    pub(crate) fn coverage(&mut self, video: &PathBuf) -> Result<(f32, f32)> {
        let info = crate::probe_video(video)?;
        let step = ((info.fps / 3.0).round() as usize).max(1);
        let samples_per_sec = info.fps as f32 / step as f32;

        let Self {
            palm,
            hand,
            anchors,
        } = self;

        let mut left_hits = Vec::new();
        let mut right_hits = Vec::new();
        // 非サンプルフレームはフィルタで弾く(バッファのクローンごとスキップされる)
        crate::extract_frames_filtered(video, info.width, info.height, |idx| idx % step == 0, |_idx, frame| {
            let palms = crate::run_palm_detection(palm, &frame, anchors)?;
            let mut l = false;
            let mut r = false;
            for p in &palms {
                if let Some(h) = crate::run_hand_landmark(hand, &frame, p)? {
                    if h.handedness >= 0.5 {
                        r = true;
                    } else {
                        l = true;
                    }
                }
            }
            left_hits.push(l);
            right_hits.push(r);
            Ok(())
        })?;

        if left_hits.is_empty() {
            anyhow::bail!("フレームが1枚も取れませんでした");
        }
        Ok((
            longest_run_seconds(&left_hits, samples_per_sec),
            longest_run_seconds(&right_hits, samples_per_sec),
        ))
    }
}

// ===== テスト =====

#[cfg(test)]
mod tests {
    use super::*;

    // [TEST向き] ディレクトリ名分解の境界ケース
    #[test]
    fn parse_take_dir_cases() {
        // 期待値の根拠: 最初の '_' で分割、左は数字のみ
        assert_eq!(
            parse_take_dir("001_arigatou"),
            Some(("001".to_string(), "arigatou".to_string()))
        );
        // romaji 側の '-' や '_' は許容(最初の '_' で割るため)
        assert_eq!(
            parse_take_dir("011_kare-kanojo"),
            Some(("011".to_string(), "kare-kanojo".to_string()))
        );
        assert_eq!(parse_take_dir("abc_xyz"), None); // id が数字でない
        assert_eq!(parse_take_dir("001"), None); // '_' が無い
        assert_eq!(parse_take_dir("001_"), None); // romaji が空
        assert_eq!(parse_take_dir("_arigatou"), None); // id が空
    }

    // [TEST向き] テイク番号パース
    #[test]
    fn parse_rep_stem_cases() {
        assert_eq!(parse_rep_stem("01"), Some(1));
        assert_eq!(parse_rep_stem("1"), Some(1));
        assert_eq!(parse_rep_stem("12"), Some(12));
        assert_eq!(parse_rep_stem("take1"), None);
        assert_eq!(parse_rep_stem(""), None);
    }

    // [TEST向き] 欠番があっても max+1 で衝突しない
    #[test]
    fn next_rep_idx_uses_max() {
        let row = |word_id: &str, rep: u32| IndexRow {
            file_path: String::new(),
            word_id: word_id.to_string(),
            word_romaji: String::new(),
            word_label_ja: String::new(),
            rep_idx: rep,
            recorded_at: String::new(),
            duration_ms: 0,
            quality_flag: String::new(),
            notes: String::new(),
        };
        // 期待値の根拠: 02 を削除済みでも最大値 3 の次 = 4(01 の再利用はしない)
        let rows = vec![row("001", 1), row("001", 3), row("002", 1)];
        assert_eq!(next_rep_idx(&rows, "001"), 4);
        assert_eq!(next_rep_idx(&rows, "002"), 2);
        assert_eq!(next_rep_idx(&rows, "003"), 1); // 未撮影は 1 から
    }

    // [TEST向き] ng フラグは有効テイクに数えない
    #[test]
    fn take_counts_excludes_ng() {
        let row = |flag: &str| IndexRow {
            file_path: String::new(),
            word_id: "001".to_string(),
            word_romaji: String::new(),
            word_label_ja: String::new(),
            rep_idx: 1,
            recorded_at: String::new(),
            duration_ms: 0,
            quality_flag: flag.to_string(),
            notes: String::new(),
        };
        let rows = vec![row(""), row("ok"), row("ng_hands")];
        let counts = take_counts(&rows);
        // 期待値の根拠: ""(未チェック)と "ok" は有効、"ng_hands" は NG 側
        assert_eq!(counts.get("001"), Some(&(2, 1)));
    }

    #[test]
    fn sanitize_tsv_strips_separators() {
        assert_eq!(sanitize_tsv("a\tb\nc"), "a b c");
    }

    // [TEST向き] 連続区間検出の境界ケース。samples_per_sec=3.0 で固定
    #[test]
    fn longest_run_seconds_all_hits() {
        let hits = [true, true, true, true, true, true];
        // 期待値の根拠: 6サンプル全てヒット = 6/3.0秒
        assert_eq!(longest_run_seconds(&hits, 3.0), 2.0);
    }

    #[test]
    fn longest_run_seconds_no_hits() {
        let hits = [false, false, false];
        assert_eq!(longest_run_seconds(&hits, 3.0), 0.0);
    }

    #[test]
    fn longest_run_seconds_bridges_single_gap() {
        // 期待値の根拠: F は1個(MAX_RUN_GAP_SAMPLES=1)までなら橋渡しされ、
        // 前後の T がひと続きの区間として合算される(2+2=4サンプル分)
        let hits = [true, true, false, true, true];
        assert_eq!(longest_run_seconds(&hits, 3.0), 4.0 / 3.0);
    }

    #[test]
    fn longest_run_seconds_splits_on_large_gap() {
        // 期待値の根拠: F が2個連続(ギャップ超過)で区間が分断される。
        // 前半2サンプル・後半3サンプルのうち長い方(3)が採用される
        let hits = [true, true, false, false, true, true, true];
        assert_eq!(longest_run_seconds(&hits, 3.0), 3.0 / 3.0);
    }

    #[test]
    fn longest_run_seconds_trailing_run_counts() {
        // 期待値の根拠: 末尾が途切れずに終わっても最後の run が確定処理される
        let hits = [false, false, true, true, true];
        assert_eq!(longest_run_seconds(&hits, 3.0), 1.0);
    }

    // [TEST向き] エクスポート名の生成。2桁ゼロ埋め・拡張子引き継ぎ
    #[test]
    fn export_file_name_cases() {
        // 期待値の根拠: stage 1 の手動整理と同じ 2桁ゼロ埋め(konnichiwa-05 など)
        assert_eq!(export_file_name("anata", 1, "mp4"), "anata-01.mp4");
        assert_eq!(export_file_name("konnichiwa", 5, "mp4"), "konnichiwa-05.mp4");
        // romaji 中の '-' は許容(label_from_stem は末尾の数字サフィックスだけ剥がす)
        assert_eq!(export_file_name("are-sore", 12, "mov"), "are-sore-12.mov");
    }

    // [TEST向き] エクスポート対象判定。ng 除外と stage フィルタの組み合わせ
    #[test]
    fn should_export_cases() {
        // ng で始まるフラグは常に除外(take_counts と同じ規則)
        assert!(!should_export("ng_hands", Some(1), None));
        assert!(!should_export("ng_hands", Some(1), Some(1)));
        // ok / 空 / 手書きの任意フラグは有効
        assert!(should_export("ok", Some(1), None));
        assert!(should_export("", Some(1), None));
        // stage フィルタ
        assert!(should_export("ok", Some(2), Some(2)));
        assert!(!should_export("ok", Some(1), Some(2)));
        // words.tsv に無い語(stage 不明)はフィルタ指定時は除外、無指定なら通す
        assert!(!should_export("ok", None, Some(1)));
        assert!(should_export("ok", None, None));
    }

    // [TEST向き] 判定の境界: ちょうど MIN_HAND_RUN_SECONDS は ok(撮影セッションの取り込みと撮影モードが共有する規則)
    #[test]
    fn quality_flag_for_run_boundary() {
        assert_eq!(quality_flag_for_run(MIN_HAND_RUN_SECONDS), "ok");
        assert_eq!(quality_flag_for_run(MIN_HAND_RUN_SECONDS + 0.33), "ok");
        assert_eq!(quality_flag_for_run(MIN_HAND_RUN_SECONDS - 0.01), "ng_hands");
        assert_eq!(quality_flag_for_run(0.0), "ng_hands");
    }

    #[test]
    fn take_names_and_row() {
        let w = WordSpec {
            word_id: "011".into(),
            romaji: "kare".into(),
            label_ja: "かれ".into(),
            stage: 2,
            target_takes: 10,
        };
        assert_eq!(take_dir_name(&w), "011_kare");
        assert_eq!(take_file_name(4, "mp4"), "04.mp4");
        assert_eq!(take_file_name(12, "mov"), "12.mov");
        let r = new_take_row(&w, 4, "04.mp4", "2026-10-12 10:00:00".into(), 4200, "ok".into());
        assert_eq!(r.file_path, "011_kare/04.mp4");
        assert_eq!((r.rep_idx, r.duration_ms), (4, 4200));
        assert_eq!((r.word_id.as_str(), r.word_romaji.as_str(), r.word_label_ja.as_str()), ("011", "kare", "かれ"));
        assert_eq!((r.quality_flag.as_str(), r.notes.as_str()), ("ok", ""));
    }

    // index.tsv の書き込みは一時ファイル経由: commit するまで本物は変わらず、commit で置き換わり、一時ファイルは残らない
    #[test]
    fn write_index_is_atomic_via_a_temp_file() {
        let dir = std::env::temp_dir().join(format!("index_atomic_test_{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(INDEX_FILE);
        let row = |n: u32, flag: &str| IndexRow {
            file_path: format!("001_a/{:02}.mp4", n),
            word_id: "001".into(),
            word_romaji: "a".into(),
            word_label_ja: "あ".into(),
            rep_idx: n,
            recorded_at: "2026-10-12 10:00:00".into(),
            duration_ms: 4000,
            quality_flag: flag.into(),
            notes: "メモ\tタブ入り".into(),
        };
        write_index(&path, &[row(1, "ok")]).unwrap();
        let v1 = std::fs::read_to_string(&path).unwrap();
        assert!(v1.starts_with(INDEX_HEADER) && v1.lines().count() == 2, "{v1}");
        assert!(!v1.lines().nth(1).unwrap().contains("メモ\tタブ"), "TSV に書けない文字は潰される");

        // stage しただけでは本物は変わらない(書き込み途中で落ちても元が残る)
        let staged = stage_index(&path, &[row(1, "ok"), row(2, "ng_hands")]).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), v1);
        // abort すれば何も変わらず、一時ファイルも残らない
        staged.abort();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), v1);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "一時ファイルが残っている");

        // commit で置き換わる
        let staged = stage_index(&path, &[row(1, "ok"), row(2, "ng_hands")]).unwrap();
        staged.commit().unwrap();
        let v2 = std::fs::read_to_string(&path).unwrap();
        assert_eq!(v2.lines().count(), 3);
        assert!(v2.lines().nth(2).unwrap().contains("\tng_hands\t"));
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "commit のあとに一時ファイルが残っている");
        // 読み戻せる
        assert_eq!(load_index(&path).unwrap().len(), 2);
        std::fs::remove_dir_all(&dir).ok();
    }

    // 読むだけの read_words は、words.tsv が無くてもテンプレートを書き出さない(load_words との違い)
    #[test]
    fn read_words_never_creates_words_tsv() {
        let dir = std::env::temp_dir().join(format!("read_words_test_{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();
        let e = read_words(&dir).unwrap_err();
        assert!(format!("{e:#}").contains("words.tsv を読めません"), "{e:#}");
        assert!(!dir.join(WORDS_FILE).exists());
        std::fs::write(dir.join(WORDS_FILE), "word_id\tromaji\tlabel_ja\tstage\ttarget_takes\n").unwrap();
        assert!(read_words(&dir).is_err(), "語が 1 つも無い");
        std::fs::write(
            dir.join(WORDS_FILE),
            "word_id\tromaji\tlabel_ja\tstage\ttarget_takes\n# メモ\n001\ta\tあ\t1\t3\nbad line\n",
        )
        .unwrap();
        let w = read_words(&dir).unwrap();
        assert_eq!(w.len(), 1);
        assert_eq!((w[0].word_id.as_str(), w[0].target_takes), ("001", 3));
        std::fs::remove_dir_all(&dir).ok();
    }

    // 実ファイルの最大番号 + 1(ffprobe を呼ばない版)。merge_index の結果に対する next_rep_idx と同じになる
    #[test]
    fn scanned_next_rep_matches_next_rep_idx() {
        let dir = std::env::temp_dir().join(format!("scanned_rep_test_{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(dir.join("001_a")).unwrap();
        for f in ["01.mp4", "03.mp4", "x.mp4", "05.txt"] {
            std::fs::write(dir.join("001_a").join(f), b"x").unwrap();
        }
        let (scanned, _w) = scan_takes(&dir).unwrap();
        assert_eq!(scanned_next_rep(&scanned, "001"), 4, "欠番(02)があっても最大 + 1");
        assert_eq!(scanned_next_rep(&scanned, "002"), 1);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn run_export_flattens_ok_takes() {
        // 一時 data_dir に words.tsv + テイク + index.tsv(1本を ng_hands に)を作り、
        // NG 除外・stage フィルタ・命名を通しで確認する。動画の中身は使わない
        // (index に無いファイルへの ffprobe は失敗して警告になるが、行は作られる)
        let dir = std::env::temp_dir().join(format!("export_test_{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        let data_dir = dir.join("raw");
        std::fs::create_dir_all(data_dir.join("001_aaa")).unwrap();
        std::fs::create_dir_all(data_dir.join("011_bbb")).unwrap();
        std::fs::write(
            data_dir.join(WORDS_FILE),
            "word_id\tromaji\tlabel_ja\tstage\ttarget_takes\n001\taaa\tあ\t1\t2\n011\tbbb\tい\t2\t1\n",
        )
        .unwrap();
        std::fs::write(data_dir.join("001_aaa/01.mp4"), b"x").unwrap();
        std::fs::write(data_dir.join("001_aaa/02.mp4"), b"x").unwrap();
        std::fs::write(data_dir.join("011_bbb/01.mp4"), b"x").unwrap();
        // 02 を ng_hands にしておく(merge_index が既存行の quality_flag を保持する)
        std::fs::write(
            data_dir.join(INDEX_FILE),
            format!(
                "{}\n001_aaa/02.mp4\t001\taaa\tあ\t2\t\t0\tng_hands\t\n",
                INDEX_HEADER
            ),
        )
        .unwrap();

        // stage フィルタなし: aaa-01 と bbb-01 の2本(02 は NG 除外)
        let out_dir = dir.join("flat");
        let n = run_export(&data_dir, &out_dir, None).unwrap();
        assert_eq!(n, 2);
        assert!(out_dir.join("aaa-01.mp4").is_file());
        assert!(!out_dir.join("aaa-02.mp4").exists());
        assert!(out_dir.join("bbb-01.mp4").is_file());

        // stage 1 のみ: aaa-01 だけ
        let out_dir_s1 = dir.join("flat_s1");
        let n = run_export(&data_dir, &out_dir_s1, Some(1)).unwrap();
        assert_eq!(n, 1);
        assert!(out_dir_s1.join("aaa-01.mp4").is_file());
        assert!(!out_dir_s1.join("bbb-01.mp4").exists());

        std::fs::remove_dir_all(&dir).ok();
    }

    /// 実データスモーク: stage 1 の raw_jsl をエクスポートすると、手動整理で作った
    /// pose_dict_stage1.json の30タグ名と完全一致するはず(ng 除外+元テイク番号保持の検証)。
    /// 実データ(git 管理外)前提のため #[ignore]。
    /// 実行: cargo test export_stage1_smoke -- --ignored
    #[test]
    #[ignore]
    fn export_stage1_smoke() {
        let data_dir = Path::new("../transformer_burn/data/raw_jsl");
        let dict_path = Path::new("../transformer_burn/data/pose_dict_stage1.json");
        assert!(
            data_dir.is_dir() && dict_path.is_file(),
            "実データ(raw_jsl と pose_dict_stage1.json)が必要です"
        );

        let out_dir = std::env::temp_dir().join(format!("export_smoke_{}", std::process::id()));
        std::fs::remove_dir_all(&out_dir).ok();
        let n = run_export(data_dir, &out_dir, Some(1)).unwrap();
        assert_eq!(n, 30);

        let exported: BTreeSet<String> = std::fs::read_dir(&out_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter_map(|e| {
                e.path()
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_string())
            })
            .collect();

        let dict: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dict_path).unwrap()).unwrap();
        let expected: BTreeSet<String> = dict["tags"].as_object().unwrap().keys().cloned().collect();

        assert_eq!(exported, expected);
        std::fs::remove_dir_all(&out_dir).ok();
    }
}
