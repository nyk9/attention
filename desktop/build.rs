//! Windows(MSVC)向けにメインスレッドのスタックを広げる。
//! Windows の既定は 1MB で、macOS の 8MB より小さく、GPUI の深い要素ツリーで溢れうるため。
//!
//! Rust メモ: build.rs はビルドする側の PC で動くので、`cfg!(windows)` ではなく、Cargo が渡す
//! 環境変数 `CARGO_CFG_*`(作る実行ファイルの対象)で判定する。

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let var = |k: &str| std::env::var(k).unwrap_or_default();
    if var("CARGO_CFG_TARGET_OS") == "windows" && var("CARGO_CFG_TARGET_ENV") == "msvc" {
        // このパッケージの実行ファイルにだけ効く(8388608 = 8MB)
        println!("cargo:rustc-link-arg-bins=/STACK:8388608");
    }
}
