"""第 13 章: Qwen3 8B 4bit のメモリ使用量・TTFT・生成速度と、システムプロンプトの KV キャッシュの効果を測る。

使い方:
    python ch13_runtime.py            # 第 4 章で作った samples/ がカレントにある前提
    MODEL_DIR=~/.iKnow/models/qwen3-8b python ch13_runtime.py
"""
import copy
import os
import resource
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import make_sampler

MODEL = os.environ.get("MODEL_DIR", "mlx-community/Qwen3-8B-4bit")
SAMPLES = Path(os.environ.get("SAMPLES_DIR", "samples"))
GB = 1024**3

SYSTEM_PROMPT = (
    "あなたは社内資料に基づいて質問に答えるアシスタントです。次の規則を必ず守ってください。\n"
    "1. 与えられた資料だけを根拠に答えてください。資料に無い知識や推測で補ってはいけません。\n"
    "2. 資料に答えが無いときは、推測せずに「資料に記載が見つかりません」とだけ答えてください。\n"
    "3. 回答の各文の末尾に、根拠にした資料の番号を [1] や [2, 3] の形で付けてください。"
    "渡されていない番号を書いてはいけません。\n"
    "4. 数値・日付・金額は資料の表記のまま書き写してください。計算・換算・言い換えをしてはいけません。\n"
    "5. 見出しに「同名の別版あり」とある資料は、同じ文書の新旧の版です。版によって内容が違うときは、"
    "どちらの版かが分かるように更新日を示してください。\n"
    "回答は日本語で、簡潔に書いてください。"
)
QUESTION = "国内出張の日当はいくらですか？"


def rss_gb() -> float:
    # macOS の ru_maxrss はバイト単位（Linux は KB 単位）。プロセスの最大常駐メモリ
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / GB


def user_message(docs: list[Path], repeat: int = 1) -> str:
    blocks = []
    number = 1
    for _ in range(repeat):
        for path in docs:
            blocks.append(f"[{number}] {path.name}\n{path.read_text(encoding='utf-8').strip()}")
            number += 1
    return "## 資料\n\n" + "\n\n".join(blocks) + f"\n\n## 質問\n{QUESTION}"


def chat(tokenizer, user: str) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def run_once(model, tokenizer, prompt, prompt_cache=None, max_tokens=200):
    """1 回生成して、最初の文字までの時間（TTFT）と速度を返す。"""
    mx.reset_peak_memory()
    started = time.perf_counter()
    first = None
    text = []
    last = None
    kwargs = {"max_tokens": max_tokens, "sampler": make_sampler(temp=0.0)}
    if prompt_cache is not None:
        kwargs["prompt_cache"] = prompt_cache
    for response in stream_generate(model, tokenizer, prompt, **kwargs):
        if first is None and response.text:
            first = time.perf_counter() - started
        text.append(response.text)
        last = response
    total = time.perf_counter() - started
    return {
        "ttft": first,
        "total": total,
        "prompt_tokens": last.prompt_tokens,
        "prompt_tps": last.prompt_tps,
        "gen_tokens": last.generation_tokens,
        "gen_tps": last.generation_tps,
        "peak_gb": mx.get_peak_memory() / GB,
        "text": "".join(text),
    }


def main() -> None:
    print(f"読み込み前: MLX の使用中メモリ {mx.get_active_memory() / GB:.2f} GB / プロセス {rss_gb():.2f} GB")
    started = time.perf_counter()
    model, tokenizer = load(MODEL)
    print(f"読み込み時間: {time.perf_counter() - started:.1f} 秒")
    print(f"読み込み後: MLX の使用中メモリ {mx.get_active_memory() / GB:.2f} GB / プロセス {rss_gb():.2f} GB")

    docs = sorted(p for p in SAMPLES.rglob("*") if p.is_file())
    conditions = {
        "資料 1 件": user_message([d for d in docs if d.name == "出張旅費規程_2026.md"]),
        "資料 8 件（全文書）": user_message(docs),
        "資料 16 件（全文書を 2 回）": user_message(docs, repeat=2),
    }

    # 1 回目は Metal のカーネルの準備などで遅いので、計測から外す
    run_once(model, tokenizer, chat(tokenizer, conditions["資料 1 件"]), max_tokens=10)

    print("\n=== 入力の長さと速度（温度 0・最大 200 トークン、各 3 回）===")
    for name, user in conditions.items():
        prompt = chat(tokenizer, user)
        results = [run_once(model, tokenizer, prompt) for _ in range(3)]
        r = results[0]
        ttfts = ", ".join(f"{x['ttft']:.2f}" for x in results)
        gen = ", ".join(f"{x['gen_tps']:.1f}" for x in results)
        print(f"\n[{name}] 入力 {r['prompt_tokens']} トークン / 出力 {r['gen_tokens']} トークン")
        print(f"  TTFT（秒）: {ttfts}")
        print(f"  入力の処理速度: {r['prompt_tps']:.0f} トークン/秒")
        print(f"  生成速度（トークン/秒）: {gen}")
        print(f"  ピークメモリ: {max(x['peak_gb'] for x in results):.2f} GB")
        print(f"  回答の冒頭: {r['text'][:80]!r}")

    print("\n=== KV キャッシュの大きさ ===")
    prompt = chat(tokenizer, conditions["資料 16 件（全文書を 2 回）"])
    tokens = tokenizer.encode(prompt)
    cache = make_prompt_cache(model)
    model(mx.array(tokens)[None], cache=cache)
    mx.eval([c.state for c in cache])
    kv_bytes = sum(c.nbytes for c in cache)
    print(f"{len(tokens)} トークン分の KV: {kv_bytes / 1024**2:.1f} MB（1 トークンあたり {kv_bytes / len(tokens) / 1024:.0f} KB）")
    del cache

    print("\n=== システムプロンプトの KV キャッシュ（プロンプトキャッシュ）===")
    # iKnow と同じ方法で「ユーザー発話の手前まで」の共通部分を求める
    probe_a, probe_b = chat(tokenizer, "甲"), chat(tokenizer, "乙")
    prefix = os.path.commonprefix([probe_a, probe_b])
    prefix_tokens = tokenizer.encode(prefix)
    started = time.perf_counter()
    prefix_cache = make_prompt_cache(model)
    model(mx.array(prefix_tokens)[None], cache=prefix_cache)
    mx.eval([c.state for c in prefix_cache])
    print(f"前置き {len(prefix_tokens)} トークンの前計算: {(time.perf_counter() - started) * 1000:.0f} ms")

    for name in ("資料 1 件", "資料 16 件（全文書を 2 回）"):
        prompt = chat(tokenizer, conditions[name])
        all_tokens = tokenizer.encode(prompt)
        assert all_tokens[: len(prefix_tokens)] == prefix_tokens
        rest = all_tokens[len(prefix_tokens):]
        without = [run_once(model, tokenizer, prompt)["ttft"] for _ in range(3)]
        with_cache = []
        copy_ms = []
        for _ in range(3):
            t0 = time.perf_counter()
            cache = copy.deepcopy(prefix_cache)  # 質問ごとに複製する（元の KV を汚さない）
            copy_ms.append((time.perf_counter() - t0) * 1000)
            with_cache.append(run_once(model, tokenizer, rest, prompt_cache=cache)["ttft"])
        print(f"\n[{name}] 入力 {len(all_tokens)} トークン（うち前置き {len(prefix_tokens)}）")
        print("  キャッシュなし TTFT（秒）: " + ", ".join(f"{x:.2f}" for x in without))
        print("  キャッシュあり TTFT（秒）: " + ", ".join(f"{x:.2f}" for x in with_cache))
        print("  KV の複製（ms）: " + ", ".join(f"{x:.1f}" for x in copy_ms))

    print(f"\n終了時: プロセスの最大常駐メモリ {rss_gb():.2f} GB")


if __name__ == "__main__":
    main()
