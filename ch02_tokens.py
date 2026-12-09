"""第 2 章: Qwen3 のトークナイザで文をトークンに分割して見る。"""
import os

from transformers import AutoTokenizer

# 手元にダウンロード済みのフォルダを使うときは MODEL_DIR で上書きする
MODEL = os.environ.get("MODEL_DIR", "mlx-community/Qwen3-8B-4bit")

SENTENCES = [
    "国内出張の日当は 1 日あたり 2,600 円とする。",
    "The daily allowance for domestic business trips is 2,600 yen.",
    "業務用プリンター KX-2210 の保証期間は 3 年間である。",
    "在宅勤務手当として月額 3,000 円を支給する。",
]

tokenizer = AutoTokenizer.from_pretrained(MODEL)
print(f"語彙の数: {len(tokenizer):,}")

for sentence in SENTENCES:
    ids = tokenizer.encode(sentence)
    # 1 トークンずつ文字列に戻す。日本語は 1 文字が複数トークンに割れることがあり、
    # その場合は単独では文字にならないので「�」になる
    pieces = [tokenizer.decode([token_id]) for token_id in ids]
    print()
    print(f"文: {sentence}")
    print(f"文字数 {len(sentence)} → トークン数 {len(ids)}")
    print("分割: " + " | ".join(pieces))
    print("ID:   " + " ".join(str(token_id) for token_id in ids))
