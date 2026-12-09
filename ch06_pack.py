"""第 6 章: 長い節を「文の単位で目安の大きさに詰め、前のチャンクの末尾を重ねる」分割を試す。

iKnow の src/ingest/chunker.py の _pack と _overlap_tail を簡略化したもの。
動きを見やすくするため、目安を 40 トークン（iKnow の既定は 500）にしている。
"""
import math
import re
from pathlib import Path

CJK = re.compile(r"[　-ヿ㐀-鿿豈-﫿＀-￯]")
SENTENCE_END = re.compile(r"(?<=[。！？\n])")


def approx_tokens(text: str) -> int:
    """日本語は 1.5 文字 = 1 トークン、それ以外は 4 文字 = 1 トークンの近似（iKnow と同じ）。"""
    cjk = len(CJK.findall(text))
    return math.ceil(cjk / 1.5 + (len(text) - cjk) / 4)


def overlap_tail(previous: str, ratio: float) -> str:
    """前のチャンクの末尾 ratio ぶん（10〜15% の範囲）を返す。文の切れ目に寄せられるなら寄せる。"""
    n = len(previous)
    low, high = max(1, math.ceil(n * 0.10)), max(1, math.floor(n * 0.15))
    want = min(max(round(n * ratio), low), high)
    candidates = [n - m.start() for m in SENTENCE_END.finditer(previous)
                  if low <= n - m.start() <= high]
    length = min(candidates, key=lambda c: abs(c - want)) if candidates else want
    return previous[n - length:]


def pack(text: str, target: int, ratio: float = 0.12) -> list[str]:
    max_tokens = int(target * 1.2)  # 上限は目安の 120%
    if approx_tokens(text) <= max_tokens:
        return [text]  # 収まるなら切らない
    chunks, current = [], ""
    for sentence in [s for s in SENTENCE_END.split(text) if s]:
        candidate = current + sentence
        if current and (approx_tokens(candidate) > max_tokens or approx_tokens(current) >= target):
            chunks.append(current)
            current = overlap_tail(current, ratio) + sentence  # 前の末尾を重ねて始める
        else:
            current = candidate
    if current.strip():
        chunks.append(current)
    return chunks


# 2026 年版の規程から見出しの行を除き、1 つの長い節に見立てる
lines = Path("samples/規程/出張旅費規程_2026.md").read_text(encoding="utf-8").split("\n")
section = "\n".join(line for line in lines if line.strip() and not line.startswith("#")) + "\n"
print(f"節の長さ: {len(section)} 文字、近似 {approx_tokens(section)} トークン\n")

for number, chunk in enumerate(pack(section, target=40), start=1):
    print(f"--- チャンク {number}（{len(chunk)} 文字、近似 {approx_tokens(chunk)} トークン）")
    print(chunk.rstrip("\n"))
