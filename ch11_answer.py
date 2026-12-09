"""第 11 章: 第 4 章で失敗した会話の続きを、ここまでの検索（書き換え → ハイブリッド検索 → 再ランキング →
根拠の選択・新旧の版）と iKnow の回答プロンプトで答え直す。

書き換えあり・なしの両方で答え、回答を比べる。ch09〜ch11 のスクリプトと同じフォルダに置いて実行する。
"""
from datetime import datetime
from pathlib import Path

from mlx_lm import generate
from mlx_lm.sample_utils import make_sampler

from ch09_hybrid import SAMPLES, HybridSearcher, load_chunks
from ch10_rerank import Reranker, rerank
from ch11_evidence import add_version_partners, limit_tokens, same_version_group, select_diverse
from ch11_rewrite import DAILY, model, rewrite, tokenizer

NO_EVIDENCE = "資料に記載が見つかりません"
THRESHOLD = 0.2
# iKnow の回答のシステムプロンプト（src/answer/prompt.py）。第 12 章で 1 行ずつ解説する
SYSTEM_PROMPT = (
    "あなたは社内資料に基づいて質問に答えるアシスタントです。次の規則を必ず守ってください。\n"
    "1. 与えられた資料だけを根拠に答えてください。資料に無い知識や推測で補ってはいけません。\n"
    f"2. 資料に答えが無いときは、推測せずに「{NO_EVIDENCE}」とだけ答えてください。\n"
    "3. 回答の各文の末尾に、根拠にした資料の番号を [1] や [2, 3] の形で付けてください。"
    "渡されていない番号を書いてはいけません。\n"
    "4. 数値・日付・金額は資料の表記のまま書き写してください。計算・換算・言い換えをしてはいけません。\n"
    "5. 見出しに「同名の別版あり」とある資料は、同じ文書の新旧の版です。版によって内容が違うときは、"
    "どちらの版かが分かるように更新日を示してください。\n"
    "回答は日本語で、簡潔に書いてください。"
)


def count_tokens(text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def answer(searcher: HybridSearcher, reranker: Reranker, query: str) -> tuple[list[dict], str]:
    chunks = searcher.chunks
    rows = rerank(reranker, searcher, query)
    if not rows or rows[0][1] < THRESHOLD:
        return [], NO_EVIDENCE  # LLM を呼ばない
    ranked = [{"rank": r, "path": chunks[cid].path, "text": chunks[cid].text, "headings": chunks[cid].headings,
               "label": chunks[cid].label()} for r, (cid, _, _) in enumerate(rows, start=1)]
    evidence = limit_tokens(add_version_partners(select_diverse(ranked), ranked), count_tokens)
    blocks = []
    for n, c in enumerate(evidence, start=1):
        mtime = datetime.fromtimestamp((SAMPLES / c["path"]).stat().st_mtime).strftime("%Y-%m-%d")
        header = f"[{n}] {Path(c['path']).name} / {' › '.join(c['headings'])} / 更新日 {mtime}"
        if any(same_version_group(c["path"], o["path"]) for o in evidence):
            header += "（同名の別版あり）"
        blocks.append(f"{header}\n{c['text']}")
    user = "## 資料\n\n" + "\n\n".join(blocks) + f"\n\n## 質問\n{query}"
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return evidence, generate(model, tokenizer, prompt=prompt, max_tokens=300, sampler=make_sampler(temp=0.0))


if __name__ == "__main__":
    chunks = load_chunks()
    searcher = HybridSearcher(chunks)
    reranker = Reranker()
    for question in ["日帰りの場合は？", "東京の場合は？"]:
        print(f"\n========== 1 問目「{DAILY[0]}」の続き: {question} ==========")
        rewritten, status = rewrite(question, [DAILY])
        for label, query in [("書き換えなし", question), ("書き換えあり", rewritten)]:
            evidence, text = answer(searcher, reranker, query)
            print(f"\n[{label}] 検索・回答に使う質問: {query}")
            print("  根拠: " + " / ".join(f"[{n}] {c['label']}" for n, c in enumerate(evidence, start=1)))
            print("  回答: " + text.strip().replace("\n", "\n        "))
