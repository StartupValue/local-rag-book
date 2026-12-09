"""第 7 章: 接頭辞（検索クエリ: / 検索文書: ）と pooling（mean / cls）を変えると、検索の順位はどう変わるか。

samples/ を見出しの節（26 チャンク、接頭辞「ファイル名 › 見出し」付き）に分け、
第 6 章と同じ質問で正解の順位を数える。
"""
import time

import torch

from common import DEVICE, _load, build_sections, read_samples, with_prefix

QUESTIONS = [
    ("出張でグリーン車に乗れるのはどんなとき？", "2026", "第 4 条"),
    ("国内出張の日当はいくら？", "2026", "第 2 条"),
    ("在宅勤務は週に何日までできる？", "在宅", "第 4 条"),
    ("KX-2210 のトナーの品番は？", "製品", "トナー"),
    ("有給休暇は何日前までに申請する？", "休暇", "第 1 条"),
    ("スマートフォンをなくしたらどうする？", "セキュリティ", "第 3 条"),
    ("取引先との会食はいくらまで？", "経費", "交際費"),
    ("パスワードは何文字以上？", "セキュリティ", "第 1 条"),
    ("会議室は何時間まで使える？", "会議室", ""),
    ("父母が亡くなったときの休暇は？", "休暇", "第 2 条"),
]

tokenizer, model = _load()


def embed(texts: list[str], prefix: str, pooling: str) -> torch.Tensor:
    batch = tokenizer([prefix + t for t in texts], padding=True, truncation=True,
                      max_length=512, return_tensors="pt").to(DEVICE)
    with torch.inference_mode():
        hidden = model(**batch).last_hidden_state
    if pooling == "cls":
        pooled = hidden[:, 0]  # 先頭の特別なトークンの位置のベクトルだけを使う
    else:
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)  # 全トークンの平均
    return torch.nn.functional.normalize(pooled, dim=-1).cpu()


chunks = build_sections(read_samples())
texts = [with_prefix(c) for c in chunks]
answers = [next(i for i, c in enumerate(chunks)
                if key in c["file"] and (not head or any(head in h for h in c["path"])))
           for _, key, head in QUESTIONS]

conditions = [
    ("接頭辞あり・mean（iKnow の設定）", "検索クエリ: ", "検索文書: ", "mean"),
    ("接頭辞なし・mean", "", "", "mean"),
    ("両方に「検索文書: 」・mean", "検索文書: ", "検索文書: ", "mean"),
    ("接頭辞あり・cls（pooling の誤り）", "検索クエリ: ", "検索文書: ", "cls"),
]
for name, query_prefix, passage_prefix, pooling in conditions:
    passages = embed(texts, passage_prefix, pooling)
    queries = embed([q for q, _, _ in QUESTIONS], query_prefix, pooling)
    sims = queries @ passages.T
    ranks, margins = [], []
    for row, answer in zip(sims, answers):
        order = torch.argsort(row, descending=True).tolist()
        ranks.append(order.index(answer) + 1)
        rival = max(v for i, v in enumerate(row.tolist()) if i != answer)
        margins.append(row[answer].item() - rival)
    print(f"{name}")
    print(f"  正解の順位: {ranks}")
    print(f"  1 位の数: {sum(r == 1 for r in ranks)} / {len(ranks)}、"
          f"正解と正解以外の最上位の差の平均: {sum(margins) / len(margins):+.3f}、"
          f"類似度の平均: {sims.mean().item():.3f}")

# 速さ: 文書側 26 件をまとめて、質問 1 件を単独で埋め込む時間（最初の 1 回は準備に時間がかかるので除く）
embed(texts, "検索文書: ", "mean")
for label_text, batch, prefix in (("文書 26 件", texts, "検索文書: "),
                                  ("質問 1 件", [QUESTIONS[0][0]], "検索クエリ: ")):
    started = time.perf_counter()
    for _ in range(5):
        embed(batch, prefix, "mean")
        if DEVICE == "mps":
            torch.mps.synchronize()
    elapsed = (time.perf_counter() - started) / 5
    print(f"{label_text}: {elapsed * 1000:.0f} ms（{DEVICE}、float32、5 回の平均）")
