# rgogo.dll

MP3 エンコーダ「午後のこ～だ」3.13 を Rust に移植した rgogo の DLL です。元の `gogo.dll` と同じ API を持ち、`gogo.dll` を使うプログラムから使えます。

- 32 ビット版の Windows 用 DLL です。
- バージョンを示す文字列は `ver. 3.13r ( Dec. 14 2026 )` です。
- 元の MMX、SSE、SSE2 の版に加えて、AVX2 版と AVX-512 版を持ちます。CPU に合わせて自動で選びます。
- 192 kbps などで高域が折り返す問題を直してあります。
- 3DNow! 版と拡張 3DNow! 版はありません。
- コード署名はしていません。

## 使い方

`gogo.dll` を使うプログラムで、読み込む DLL に `rgogo.dll` を指定してください。WinGOGO では、設定の「DLL 読み込み」タブで「最初に指定されたパスの GOGO DLL を検索する」を選び、`rgogo.dll` のパスを指定します。

## ソースコード

連絡をいただければ、この DLL に対応するソースコード一式をお渡しします。連絡は https://github.com/ishidakei/rgogo/issues にお願いします。

ソースコードは 2026 年 12 月 20 日に https://github.com/ishidakei/rgogo で公開します。

## ライセンス

GNU Library General Public License version 2 またはそれ以降の版です。全文は `LICENSE` にあります。

rgogo は次のソフトウェアをもとにしています。

- 午後のこ～だ 3.13 (Copyright (C) 1999-2004 gogo-developer)
- LAME 3.88 (Copyright (C) 1999 Mark Taylor, Takehiro TOMINAGA, Albert L. Faber ほか)
- libsndfile (Copyright (C) 1999-2001 Erik de Castro Lopo)
- GSM 06.10 (Copyright 1992, 1993, 1994 by Jutta Degener and Carsten Bormann, Technische Universitaet Berlin)
