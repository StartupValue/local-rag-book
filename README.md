# ゼロから分かるローカル RAG ── 実験スクリプト

Zenn の書籍『ゼロから分かるローカルRAG ── 社内文書に出典付きで答えるデスクトップアプリ「iKnow」の仕組み』の各章で使った実験スクリプトと、筆者の環境での実行結果です。

- `chXX_*.py`: 第 XX 章の実験スクリプト。本文に抜粋だけを載せたスクリプトも、ここに全文があります。
- `outputs/`: 筆者の環境（Apple M5・メモリ 32 GB・macOS）で実行した出力。本文に載せた出力は、ここから取っています。
- `make_samples.py`: 実験で使う架空の社内文書 8 本を `samples/` に書き出します（第 4 章）。文書はすべて本書のために作った架空のもので、実在の会社・規程とは関係ありません。

スクリプトは iKnow のコードに依存しません。`pip install` できるライブラリだけで動きます。

## 準備

Python 3.12 を使います。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install transformers torch numpy lancedb mlx-lm
python make_samples.py
```

`mlx-lm` は Apple シリコンの Mac 専用です。Windows で LLM を動かす方法は第 13 章（`ch13_transformers.py`）で説明しています。埋め込み・再ランキング・索引の実験は mlx を使わないので、Windows でも動かせるはずです（筆者が確かめたのは macOS だけです）。

## 実行

このフォルダ（`samples/` があるところ）で実行します。

```bash
python ch07_vectors.py
```

モデルは Hugging Face のリポジトリ ID で指定してあり、初回の実行で自動的にダウンロードされます。

| 役割 | モデル | 大きさの目安 |
|---|---|---|
| LLM | `mlx-community/Qwen3-8B-4bit` | 約 4.3 GB |
| 埋め込み | `cl-nagoya/ruri-v3-310m` | 約 1.2 GB |
| 再ランキング | `hotchpotch/japanese-reranker-cross-encoder-large-v1` | 約 1.3 GB |

ダウンロード済みのフォルダを使うときは、スクリプトの先頭にある環境変数（`MODEL_DIR`・`EMBED_DIR`・`RERANKER_DIR` など。スクリプトごとに名前が違います）でパスを上書きしてください。

```bash
MODEL_DIR=~/models/qwen3-8b python ch02_llm.py
```

## 注意

- AI まわりのライブラリは更新が速く、版が違うと出力が変わることがあります。筆者が確かめた版は、本書の第 1 章「動作環境」にあります。
- LLM の出力は温度 0 でも、ライブラリやモデルの版がわずかに違うだけで変わりえます。本文や `outputs/` と違う結果になっても、仕組みの理解には差し支えありません。
- `outputs/ch12_answer.out.txt` の実験 3（思考モードの「回答の最初の文字まで」の時間）は計測に不具合がありました。本文では、直した `ch12_answer_extra.py` の値を使っています。
- 第 16 章の回答の評価は `ch15_answer_eval.py` を使っています（出力は `outputs/ch15_answer_eval.ch16_*.out.txt`）。
- 第 4 章の失敗例の出力は `outputs/ch04_minimal_rag.failures.out.txt` です（`ch04_minimal_rag.py` に質問を引数で渡して実行）。
