# rgogo

MP3 エンコーダ「午後のこ～だ」3.13 を Rust に移植したものです。次の 2 つがあります。

- `rgogo.dll`: 元の `gogo.dll` と同じ API を持つ、32 ビット版の Windows 用 DLL です。`gogo.dll` を使うプログラムから使えます。
- コマンドライン版: コマンドラインのエンコーダです。実行ファイルの名前は、Windows では `rgogo.exe`、Linux と macOS では `rgogo` です。

## rgogo.dll

- バージョンを示す文字列は `ver. 3.13r ( Dec. 20 2026 )` です。
- 元の MMX、SSE、SSE2 の版に加えて、AVX2 版と AVX-512 版を持ちます。CPU に合わせて自動で選びます。
- 192 kbps などで高域が折り返す問題を直してあります。
- 3DNow! 版と拡張 3DNow! 版はありません。
- コード署名はしていません。

`gogo.dll` を使うプログラムで、読み込む DLL に `rgogo.dll` を指定してください。WinGOGO では設定の「DLL 読み込み」タブで「最初に指定されたパスの GOGO DLL を検索する」を選び、`rgogo.dll` のパスを指定します。

DLL は GitHub のリリースのページ https://github.com/ishidakei/rgogo/releases で配布しています。

## コマンドライン版

- 元の午後のこ～だのコマンドライン版と同じオプションと引数を受け付け、同じメッセージを出します。
- そのほかに、rgogo だけのオプション `-foldfix`、`-avx2`、`-avx512` があります。それぞれ `on` か `off` を付けて、高域の折り返しを直すかどうか、AVX2 版を使うかどうか、AVX-512 版を使うかどうかを指定します。
- 3DNow! 版はないので、`-3dn` と `-e3dn` は受け付けますが、効き目はありません。
- 既定では高域の折り返しを直し、CPU が対応していれば AVX2 版や AVX-512 版を使います。そのため、同じオプションでも、出力の MP3 は元の午後のこ～だと同じバイト列になりません。元の午後のこ～だと同じ出力にするには、`-foldfix off -avx2 off` を付けます。
- Windows では 8.3 形式の短いファイル名と、ワイルドカードを使った入力ファイル名は扱えません。

## ソースコード

ソースコードは https://github.com/ishidakei/rgogo にあります。配布している `rgogo.dll` はタグ `v3.13r-20261220` のソースコードからビルドしたものです。

## ビルドの方法

Ubuntu 24.04 の上で、次のツールを使ってビルドしています。

- Rust 1.96.0 です。rustup を使っていれば、`rust-toolchain.toml` に従って、このバージョンと Windows 用のターゲットが自動で入ります。
- MinGW-w64 の GCC 13 です。Windows 用の `rgogo.dll` と `rgogo.exe` のリンクに使います。`rgogo.dll` には 32 ビット版 Windows 用、`rgogo.exe` には 64 ビット版 Windows 用が要ります。rustup では入らないので、別に入れてください。Ubuntu では次のコマンドで入ります。

```
sudo apt install gcc-mingw-w64-i686 gcc-mingw-w64-x86-64
```

`rgogo.dll` は次のコマンドでビルドします。`target/i686-pc-windows-gnu/release/rgogo.dll` にできます。

```
cargo build --release --target i686-pc-windows-gnu
```

Windows 用のコマンドライン版 `rgogo.exe` は次のコマンドでビルドします。`target/x86_64-pc-windows-gnu/release/rgogo.exe` にできます。

```
cargo build -p rgogo-cli --release --target x86_64-pc-windows-gnu
```

Linux と macOS のコマンドライン版は次のコマンドでビルドします。`target/release/rgogo` にできます。MinGW-w64 は要りません。

```
cargo build --release
```

テストは次のコマンドで走らせます。

```
cargo test --workspace
```

## ライセンス

GNU Library General Public License version 2 またはそれ以降の版です。全文は `LICENSE` にあります。

rgogo は次のソフトウェアをもとにしています。

- 午後のこ～だ 3.13 (Copyright (C) 1999-2004 gogo-developer)
- LAME 3.88 (Copyright (C) 1999 Mark Taylor, Takehiro TOMINAGA, Albert L. Faber ほか)
- libsndfile (Copyright (C) 1999-2001 Erik de Castro Lopo)
- GSM 06.10 (Copyright 1992, 1993, 1994 by Jutta Degener and Carsten Bormann, Technische Universitaet Berlin)