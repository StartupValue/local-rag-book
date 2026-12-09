"""第 6 章: 同じ文章のトークン数を、近似式と 2 つのトークナイザで数え比べる。

近似式は iKnow の src/ingest/chunker.py の approx_tokens と同じ（日本語 1.5 文字 = 1 トークン、それ以外 4 文字 = 1 トークン）。
"""
import math
import os
import re
from pathlib import Path

from transformers import AutoTokenizer

EMBED_MODEL = os.environ.get("MODEL_DIR", "cl-nagoya/ruri-v3-310m")
LLM_MODEL = os.environ.get("LLM_DIR", "mlx-community/Qwen3-8B-4bit")

CJK = re.compile(r"[　-ヿ㐀-鿿豈-﫿＀-￯]")


def approx_tokens(text: str) -> int:
    cjk = len(CJK.findall(text))
    return math.ceil(cjk / 1.5 + (len(text) - cjk) / 4)


embed_tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
llm_tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)


def count(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


texts = {
    "日当の条文": "国内出張の日当は 1 日あたり 2,600 円（税込）とする。\n宿泊を伴わない日帰り出張の日当は 1,300 円とする。",
    "パスワードの条文": "業務システムのパスワードは 12 文字以上とし、英字・数字・記号をそれぞれ 1 文字以上含める。",
    "型番の FAQ": "業務用プリンター KX-2210 の保証期間は、購入日から 3 年間である。",
}
# samples/ の 8 文書をつないだ長い文章
texts["samples 全部"] = "\n".join(p.read_text(encoding="utf-8") for p in sorted(Path("samples").rglob("*.*")))

print(f"{'文章':<14}{'文字数':>8}{'近似式':>8}{'Ruri v3':>9}{'Qwen3':>8}")
for name, text in texts.items():
    print(f"{name:<14}{len(text):>8}{approx_tokens(text):>8}"
          f"{count(embed_tokenizer, text):>9}{count(llm_tokenizer, text):>8}")

# iKnow のチャンクの目安（近似式で 500）と上限（600）の長さで先頭を切ると、Ruri v3 では何トークンか
long_text = texts["samples 全部"]
for budget in (500, 600):
    end = 1
    while approx_tokens(long_text[:end]) < budget:
        end += 1
    piece = long_text[:end]
    print(f"\n近似式で {budget} トークンの先頭部分: {len(piece)} 文字 → "
          f"Ruri v3 {count(embed_tokenizer, piece)} トークン / Qwen3 {count(llm_tokenizer, piece)} トークン")
