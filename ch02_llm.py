"""第 2 章: 次のトークンの予測・チャットテンプレート・資料無しの質問を Qwen3 8B で確かめる。"""
import os

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

# 手元にダウンロード済みのフォルダを使うときは MODEL_DIR で上書きする
MODEL = os.environ.get("MODEL_DIR", "mlx-community/Qwen3-8B-4bit")

model, tokenizer = load(MODEL)


def top_next_tokens(text: str, count: int = 5) -> list[tuple[str, float]]:
    """text の続きに来るトークンの候補と確率を、確率の高い順に返す。"""
    ids = mx.array([tokenizer.encode(text)])
    logits = model(ids)[0, -1]  # 最後の位置の「次のトークン」の点数（語彙の数だけある）
    probs = mx.softmax(logits.astype(mx.float32))
    order = mx.argsort(-probs)[:count].tolist()
    return [(tokenizer.decode([i]), probs[i].item()) for i in order]


def chat_prompt(question: str) -> str:
    messages = [{"role": "user", "content": question}]
    # enable_thinking=False で Qwen3 の「思考モード」（<think>…</think> を先に書く）を切る
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def ask(question: str, temperature: float, seed: int = 0) -> str:
    mx.random.seed(seed)
    return generate(
        model,
        tokenizer,
        prompt=chat_prompt(question),
        max_tokens=300,
        sampler=make_sampler(temp=temperature),
    )


# --- 次のトークンの候補 ---
text = "出張から戻ったら、経費精算"
print(f"入力: {text}")
for piece, prob in top_next_tokens(text):
    print(f"  {piece!r:>12}  {prob:.3f}")

# --- 貪欲法で 8 回 ---
print()
for step in range(1, 9):
    piece, prob = top_next_tokens(text, count=1)[0]
    text += piece
    print(f"  {step}: + {piece!r} ({prob:.2f}) → {text}")

# --- チャットテンプレート ---
print()
print(chat_prompt("当社の国内出張の日当はいくらですか？"))

# --- 資料無しの質問 ---
print("=== 温度 0: 日当 ===")
print(ask("当社の国内出張の日当はいくらですか？", temperature=0.0))
print("=== 温度 0: KX-2210 ===")
print(ask("業務用プリンター KX-2210 の保証期間は何年ですか？", temperature=0.0))
for seed in (0, 1, 2):
    print(f"=== 温度 0.8・seed {seed}: 日当 ===")
    print(ask("当社の国内出張の日当はいくらですか？", temperature=0.8, seed=seed))
