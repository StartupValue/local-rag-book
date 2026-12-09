"""第 17 章: Qwen3 8B に「文書検索」「計算」「ファイル一覧」の 3 つの道具を渡し、Agent のループを最小限で動かす。

LLM が <tool_call> で道具の呼び出しを書く → プログラムが実行して結果を返す → LLM が続きを書く、を
最終回答が出るまで（最大 MAX_STEPS 回）繰り返す。比較のため、同じ質問を 1 回検索の RAG でも答えさせる。
ch15_retrieval_eval.py と同じフォルダに置いて実行する。
"""
import ast
import json
import operator
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

from ch15_retrieval_eval import (EMBED_MODEL, RERANK_MODEL, Embedder, Reranker, build_fts, fulltext_search,
                                 load_chunks, rrf)

LLM_MODEL = os.environ.get("LLM_MODEL_DIR", "mlx-community/Qwen3-8B-4bit")
SAMPLES = Path(sys.argv[1] if len(sys.argv) > 1 else "samples")
MAX_STEPS = 6

QUESTIONS = [
    "2025 年版と 2026 年版で、国内出張の日当はいくら上がりましたか？",
    "KX-2210 と KX-2201 では、保証期間が何年違いますか？",
    "在宅勤務手当の月額と、取引先との会食で 1 人あたり精算できる上限額を足すと、いくらになりますか？",
    "規程はいくつありますか？",
]

# ---- 道具の実体 ----
chunks = load_chunks(SAMPLES)
embedder, reranker = Embedder(EMBED_MODEL), Reranker(RERANK_MODEL)
doc_vectors = embedder.embed([c["embed_input"] for c in chunks], "検索文書: ")
fts = build_fts(chunks)


def search_documents(query: str, top: int = 3) -> str:
    """ハイブリッド検索＋再ランキングで上位 top 件の本文を返す（第 9・10 章と同じ）。"""
    query_vector = embedder.embed([query], "検索クエリ: ")[0]
    vector_ranked = [int(i) for i in np.argsort(-(doc_vectors @ query_vector))[:40]]
    fused = rrf([vector_ranked, fulltext_search(fts, query, 40)])[:30]
    scores = reranker.score(query, [chunks[c]["text"] for c in fused])
    order = sorted(range(len(fused)), key=lambda i: -scores[i])[:top]
    return "\n\n".join(f"[{Path(chunks[fused[i]]['file']).name} / {' › '.join(chunks[fused[i]]['path'])}]\n"
                       f"{chunks[fused[i]]['text']}" for i in order)


OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def calculate(expression: str) -> str:
    """四則演算だけを安全に計算する（eval は使わない）。"""
    def walk(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](walk(node.left), walk(node.right))
        raise ValueError("unsupported expression")
    return str(walk(ast.parse(expression.replace(",", ""), mode="eval").body))


def list_files(folder: str = "") -> str:
    """samples/ の下のフォルダにあるファイルの一覧を返す（空なら全体）。"""
    base = (SAMPLES / folder).resolve()
    if not base.is_relative_to(SAMPLES.resolve()) or not base.is_dir():
        return "そのフォルダはありません。"
    files = sorted(p.relative_to(SAMPLES.resolve()).as_posix() for p in base.rglob("*") if p.is_file())
    return f"{len(files)} 件\n" + "\n".join(files)


TOOLS = [
    {"type": "function", "function": {
        "name": "search_documents",
        "description": "社内文書（規程・マニュアル・製品 FAQ）を検索し、関係の深い節を 3 件返す。",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "検索したい内容を表す日本語の文"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "calculate",
        "description": "四則演算の式（例: 2600 - 2400）を計算して結果を返す。",
        "parameters": {"type": "object", "properties": {
            "expression": {"type": "string", "description": "計算する式"}}, "required": ["expression"]}}},
    {"type": "function", "function": {
        "name": "list_files",
        "description": "文書フォルダ（規程・マニュアル・製品・総務）にあるファイルの一覧と件数を返す。",
        "parameters": {"type": "object", "properties": {
            "folder": {"type": "string", "description": "フォルダ名。空文字なら全体"}}, "required": []}}},
]
IMPLEMENTATIONS = {"search_documents": search_documents, "calculate": calculate, "list_files": list_files}
AGENT_SYSTEM = ("あなたは社内文書について答えるアシスタントです。必要に応じて道具を使い、"
                "文書で確かめた内容だけで答えてください。計算は calculate を使ってください。"
                "最終回答は日本語で簡潔に書き、根拠にした文書名を添えてください。")
TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)

model, tokenizer = load(LLM_MODEL)
sampler = make_sampler(temp=0.0)


def llm(messages: list[dict], tools: list[dict] | None = None) -> str:
    prompt = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    return generate(model, tokenizer, prompt=prompt, max_tokens=512, sampler=sampler).strip()


def run_agent(question: str) -> None:
    messages = [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": question}]
    started = time.perf_counter()
    for step in range(1, MAX_STEPS + 1):
        t0 = time.perf_counter()
        output = llm(messages, TOOLS)
        print(f"\n[ステップ {step}] LLM の出力（{time.perf_counter() - t0:.1f} 秒）")
        print(output)
        calls = [json.loads(m) for m in TOOL_CALL.findall(output)]
        if not calls:
            print(f"\n→ 最終回答（合計 {time.perf_counter() - started:.1f} 秒、LLM の呼び出し {step} 回）")
            return
        messages.append({"role": "assistant", "content": output})
        for call in calls:
            try:
                result = IMPLEMENTATIONS[call["name"]](**call["arguments"])
            except (KeyError, TypeError, ValueError, SyntaxError) as error:
                # 存在しない道具・引数の誤り・計算できない式は、エラーとして LLM に返す（ループは止めない）
                result = f"エラー: {type(error).__name__}"
            print(f"\n  道具の実行: {call['name']}({json.dumps(call['arguments'], ensure_ascii=False)})")
            print("  結果: " + result.replace("\n", "\n        "))
            messages.append({"role": "tool", "content": result})
    print(f"\n→ {MAX_STEPS} 回で打ち切り")


def run_rag(question: str) -> None:
    """比較: 1 回だけ検索して答える RAG（iKnow と同じ「計算・換算をしない」指示）。"""
    system = ("あなたは社内資料に基づいて質問に答えるアシスタントです。与えられた資料だけを根拠に答えてください。"
              "数値・日付・金額は資料の表記のまま書き写してください。計算・換算・言い換えをしてはいけません。")
    t0 = time.perf_counter()
    context = search_documents(question, top=6)
    answer = llm([{"role": "system", "content": system},
                  {"role": "user", "content": f"## 資料\n\n{context}\n\n## 質問\n{question}"}])
    print(f"\n[RAG（1 回検索）] {time.perf_counter() - t0:.1f} 秒")
    print(answer)


for q in QUESTIONS:
    print("=" * 70)
    print(f"質問: {q}")
    run_rag(q)
    run_agent(q)
