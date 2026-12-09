"""第 6 章: チャンクの切り方（大きさ）を変えると、検索の順位と LLM に渡す量はどう変わるか。

4 通りの切り方で samples/ を分け、正解の文字列を含むチャンクが何位に来るかを比べる。
公平に比べるため、どの切り方でも接頭辞は付けない。
"""
import re

from common import QUERY_PREFIX, build_sections, embed, read_samples

files = read_samples()


def whole_file() -> list[str]:
    return [text.strip() for _, text in files]


def sections() -> list[str]:
    return [c["text"] for c in build_sections(files)]


def fixed_chars(size: int = 80, overlap: int = 10) -> list[str]:
    """構造を無視して、ファイルの先頭から size 文字ずつ（overlap 文字重ねて）切る。"""
    out = []
    for _, text in files:
        text = text.strip()
        for start in range(0, len(text), size - overlap):
            out.append(text[start:start + size])
            if start + size >= len(text):
                break
    return out


def sentences() -> list[str]:
    """1 文 = 1 チャンク（句点・改行で切る。見出しの行は捨てる）。"""
    out = []
    for _, text in files:
        for line in text.split("\n"):
            if line.startswith("#") or not line.strip():
                continue
            out += [s for s in re.split(r"(?<=。)", line.strip()) if s]
    return out


# (質問, 回答に必要な文字列)
QUESTIONS = [
    ("出張でグリーン車に乗れるのはどんなとき？", "片道 300 km 以上"),
    ("日帰り出張の日当はいくら？", "1,300 円"),
    ("在宅勤務は週に何日までできる？", "週 3 日まで"),
    ("KX-2210 のトナーの品番は？", "TN-55"),
    ("有給休暇は何日前までに申請する？", "3 営業日前"),
    ("スマートフォンをなくしたらどうする？", "24 時間以内"),
    ("取引先との会食はいくらまで精算できる？", "5,000 円まで"),
    ("父母が亡くなったら何日休める？", "父母が亡くなったときは 5 日"),
]

queries = embed([q for q, _ in QUESTIONS], QUERY_PREFIX)
strategies = {"ファイル全体": whole_file(), "見出しの節": sections(),
              "固定 80 文字": fixed_chars(), "1 文": sentences()}

for name, chunks in strategies.items():
    vectors = embed(chunks)
    lengths = [len(c) for c in chunks]
    print(f"\n=== {name}: {len(chunks)} チャンク、平均 {sum(lengths) / len(lengths):.0f} 文字 ===")
    ranks = []
    for (question, needle), q in zip(QUESTIONS, queries):
        sims = vectors @ q
        order = sims.argsort()[::-1].tolist()
        rank = next((r for r, i in enumerate(order, start=1) if needle in chunks[i]), None)
        ranks.append(rank)
        top3_chars = sum(len(chunks[i]) for i in order[:3])
        if rank is None:
            print(f"  {question}: 正解を含むチャンクが無い / 上位 3 件の合計 {top3_chars} 文字")
            continue
        best = order[rank - 1]
        # 正解の文字列を含まないチャンクのうち最も近いもの（差が大きいほど見分けやすい）
        rival = next(i for i in order if needle not in chunks[i])
        print(f"  {question}: 正解 {rank} 位（{sims[best]:.3f}、正解なしの最上位との差 "
              f"{sims[best] - sims[rival]:+.3f}） / 上位 3 件の合計 {top3_chars} 文字")
    hits = sum(1 for r in ranks if r is not None and r <= 3)
    print(f"  → 上位 3 件に正解が入った質問: {hits} / {len(QUESTIONS)}")
