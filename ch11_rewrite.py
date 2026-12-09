"""第 11 章: 会話の続きの質問を、Qwen3 8B で単独の質問に書き換える（iKnow と同じプロンプト）。

書き換え前と書き換え後の質問で検索し、再ランキングの 1 位を比べる。
ch09_hybrid.py・ch10_rerank.py と同じフォルダに置いて実行する。
"""
import os
import re
import time

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

from ch09_hybrid import HybridSearcher, load_chunks
from ch10_rerank import Reranker, rerank

MODEL = os.environ.get("MODEL_DIR", "mlx-community/Qwen3-8B-4bit")
MAX_OUTPUT_TOKENS = 64

SYSTEM_PROMPT = (
    "あなたは社内文書の検索を手伝います。会話の履歴と最後の質問から、履歴を読まなくても意味が通る"
    "単独の質問文を 1 つだけ作ってください。指示語（それ・この・前者など）は具体的な語に置き換え、"
    "質問の意図は変えないでください。答えや説明は書かず、質問文だけを 1 行で出力してください。"
)

model, tokenizer = load(MODEL)


def build_messages(question: str, history: list[tuple[str, str]]) -> list[dict[str, str]]:
    lines = []
    for past_question, past_answer in history[-3:]:  # 直近 3 往復まで
        lines.append(f"利用者: {past_question}")
        lines.append(f"アシスタント: {past_answer}")
    user = "会話の履歴:\n" + "\n".join(lines) + f"\n\n最後の質問: {question}\n\n単独の質問文:"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def clean(output: str) -> str:
    """1 行目だけを使い、「質問:」などの前置きと引用符を外す。"""
    lines = [line.strip() for line in output.strip().splitlines() if line.strip()]
    if not lines:
        return ""
    text = re.sub(r"^\s*(?:書き換え後?の?質問|単独の質問|質問)\s*[:：]\s*", "", lines[0]).strip()
    return text.strip("「」『』\"'“”").strip()


def rewrite(question: str, history: list[tuple[str, str]]) -> tuple[str, str]:
    """(検索に使う質問, 状態) を返す。1 問目は LLM を呼ばない。"""
    if not history:
        return question, "skipped"
    prompt = tokenizer.apply_chat_template(build_messages(question, history), tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    output = generate(model, tokenizer, prompt=prompt, max_tokens=MAX_OUTPUT_TOKENS,
                      sampler=make_sampler(temp=0.0))
    text = clean(output)
    if not text:
        return question, "fallback_empty"  # 空なら原文で検索する
    if len(tokenizer.encode(output.strip())) >= MAX_OUTPUT_TOKENS:
        return question, "fallback_long"  # 上限まで書いた = 説明や回答を書き始めた、とみなす
    return text, "rewritten"


# 1 問目の回答は、第 4 章の最小 RAG（ch04_followup.py）が実際に返したもの
DAILY = ("国内出張の日当はいくらですか？", "2026年の規定によると、国内出張の日当は1日あたり2,600円です。")
# それ以外の前の回答は、この実験では手で書いたもの（書き換えに必要なのは「会話の流れ」なので）
CONVERSATIONS = [
    ([], "国内出張の日当はいくらですか？"),
    ([DAILY], "日帰りの場合は？"),
    ([DAILY], "東京の場合は？"),
    ([DAILY], "では宿泊費は？"),
    ([DAILY, ("では宿泊費は？", "宿泊費は 1 泊あたり 12,000 円を上限として実費を支給します [1]。")], "東京だと？"),
    ([("出張旅費の精算方法は？", "経費精算システムで申請し、領収書は画像で添付します [1]。")], "それの期限は？"),
    ([("KX-2210 の保証期間は？", "KX-2210 の保証期間は、購入日から 3 年間です [1]。")], "旧モデルのほうは？"),
    ([("在宅勤務手当はいくらですか？", "在宅勤務手当は月額 3,000 円です [1]。")], "週に何日までできる？"),
]

if __name__ == "__main__":
    print("書き換えのプロンプト（2 問目の例）:")
    print(tokenizer.apply_chat_template(build_messages(CONVERSATIONS[1][1], CONVERSATIONS[1][0]), tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False))
    rewrite("では宿泊費は？", [DAILY])  # 1 回目は準備に時間がかかるので、測る前に 1 回動かしておく

    chunks = load_chunks()
    searcher = HybridSearcher(chunks)
    reranker = Reranker()
    for history, question in CONVERSATIONS:
        start = time.perf_counter()
        query, status = rewrite(question, history)
        elapsed = (time.perf_counter() - start) * 1000
        print(f"\n履歴 {len(history)} 往復 / 質問: {question}")
        print(f"  → [{status}, {elapsed:.0f} ミリ秒] {query}")
        for label, text in [("原文で検索", question), ("書き換え後で検索", query)]:
            if label == "書き換え後で検索" and status != "rewritten":
                continue
            top = rerank(reranker, searcher, text)[:3]
            hits = " / ".join(f"{searcher.chunks[cid].label()} ({score:.3f})" for cid, score, _ in top)
            print(f"  {label}: {hits}")
