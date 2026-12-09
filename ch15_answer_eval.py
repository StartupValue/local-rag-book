"""第 15 章: 検索（ハイブリッド＋再ランキング）の結果を Qwen3 8B に渡して回答させ、
回答の正答率・出典の適合率・回答拒否の正しさを規則で判定する。

ch15_retrieval_eval.py と同じフォルダに置いて実行する（検索の部品をそこから import する）。
使い方: python ch15_answer_eval.py [samples のフォルダ] [評価データ]
環境変数 RERANK_INPUT=prefixed で、再ランキングの入力に「ファイル名 › 見出し」を付ける（第 16 章）。
"""
import json
import os
import re
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

import numpy as np
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

from ch15_retrieval_eval import (EMBED_MODEL, RERANK_K, RERANK_MODEL, Embedder, Reranker, build_fts,
                                 fulltext_search, load_chunks, rrf)

LLM_MODEL = os.environ.get("LLM_MODEL_DIR", "mlx-community/Qwen3-8B-4bit")
SAMPLES = Path(sys.argv[1] if len(sys.argv) > 1 else "samples")
GOLD = Path(sys.argv[2] if len(sys.argv) > 2 else "ch15_gold.jsonl")
RERANK_INPUT = os.environ.get("RERANK_INPUT", "text")
NO_EVIDENCE_THRESHOLD = 0.2
MAX_PER_FILE, MAX_EVIDENCE = 3, 6
REFUSAL = "資料に記載が見つかりません"

# iKnow の src/answer/prompt.py の SYSTEM_PROMPT と同じ文
SYSTEM_PROMPT = (
    "あなたは社内資料に基づいて質問に答えるアシスタントです。次の規則を必ず守ってください。\n"
    "1. 与えられた資料だけを根拠に答えてください。資料に無い知識や推測で補ってはいけません。\n"
    f"2. 資料に答えが無いときは、推測せずに「{REFUSAL}」とだけ答えてください。\n"
    "3. 回答の各文の末尾に、根拠にした資料の番号を [1] や [2, 3] の形で付けてください。"
    "渡されていない番号を書いてはいけません。\n"
    "4. 数値・日付・金額は資料の表記のまま書き写してください。計算・換算・言い換えをしてはいけません。\n"
    "5. 見出しに「同名の別版あり」とある資料は、同じ文書の新旧の版です。版によって内容が違うときは、"
    "どちらの版かが分かるように更新日を示してください。\n"
    "回答は日本語で、簡潔に書いてください。"
)


def version_key(file: str) -> str:
    """ファイル名から年を除いた語幹（出張旅費規程_2026.md → 出張旅費規程）。"""
    stem = Path(file).stem
    return re.sub(r"[_\-\s]*20\d\d(年度|年)?", "", stem)


def select_evidence(ranked: list[int], chunks: list[dict]) -> list[int]:
    """同じファイルから最大 3 件・全体で 6 件。採用した文書の別版が上位 30 件にあれば加える。"""
    picked, per_file = [], {}
    for cid in ranked:
        file = chunks[cid]["file"]
        if len(picked) < MAX_EVIDENCE and per_file.get(file, 0) < MAX_PER_FILE:
            picked.append(cid)
            per_file[file] = per_file.get(file, 0) + 1
    for cid in list(picked):
        key, files = version_key(chunks[cid]["file"]), {chunks[p]["file"] for p in picked}
        partner = next((c for c in ranked if version_key(chunks[c]["file"]) == key
                        and chunks[c]["file"] not in files), None)
        if partner is None:
            continue
        if len(picked) >= MAX_EVIDENCE:
            # 版グループに属さない最下位の根拠と入れ替える
            victim = next((p for p in reversed(picked) if version_key(chunks[p]["file"]) != key), None)
            if victim is None:
                continue
            picked.remove(victim)
        picked.append(partner)
    return sorted(picked, key=ranked.index)


def user_message(question: str, evidence: list[int], chunks: list[dict], root: Path) -> str:
    keys = [version_key(chunks[c]["file"]) for c in evidence]
    blocks = []
    for number, cid in enumerate(evidence, start=1):
        chunk = chunks[cid]
        mtime = (root / chunk["file"]).stat().st_mtime
        header = f"[{number}] {Path(chunk['file']).name}"
        if chunk["path"]:
            header += " / " + " › ".join(chunk["path"])
        header += f" / 更新日 {datetime.fromtimestamp(mtime):%Y-%m-%d}"
        files_in_group = {chunks[e]["file"] for e, k in zip(evidence, keys) if k == keys[number - 1]}
        if len(files_in_group) >= 2:
            header += "（同名の別版あり）"
        blocks.append(f"{header}\n{chunk['text'].strip()}")
    return "## 資料\n\n" + "\n\n".join(blocks) + f"\n\n## 質問\n{question}"


CITATION = re.compile(r"[\[［]\s*(\d+(?:\s*[,、，-]\s*\d+)*)\s*[\]］]")


def cited_numbers(text: str, valid: int) -> list[int]:
    numbers = []
    for m in CITATION.finditer(text):
        for n in re.findall(r"\d+", m.group(1)):
            if 1 <= int(n) <= valid and int(n) not in numbers:
                numbers.append(int(n))
    return numbers


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower().replace(",", "").replace(" ", "")


def judge(answer: str, rules: dict) -> str:
    """規則照合: 表記のまま満たせば一致、表記を揃えれば満たすなら判定不能、満たさなければ不一致。"""
    must, must_not = rules.get("must_include", []), rules.get("must_not_include", [])
    if not (must or must_not) or not answer.strip():
        return "undecided"
    if any(normalize(s) in normalize(answer) for s in must_not):
        return "mismatch"
    if all(s in answer for s in must):
        return "match"
    if all(normalize(s) in normalize(answer) for s in must):
        return "undecided"
    return "mismatch"


def main() -> None:
    chunks = load_chunks(SAMPLES)
    questions = [json.loads(line) for line in GOLD.read_text(encoding="utf-8").splitlines() if line.strip()]
    embedder, reranker = Embedder(EMBED_MODEL), Reranker(RERANK_MODEL)
    doc_vectors = embedder.embed([c["embed_input"] for c in chunks], "検索文書: ")
    fts = build_fts(chunks)
    model, tokenizer = load(LLM_MODEL)
    sampler = make_sampler(temp=0.0)
    print(f"再ランキングの入力: {RERANK_INPUT}")

    rows = []
    for q in questions:
        gold = {(ev["file"], ev["heading"]) for ev in q["evidence"]}
        query_vector = embedder.embed([q["question"]], "検索クエリ: ")[0]
        vector_ranked = [int(i) for i in np.argsort(-(doc_vectors @ query_vector))[:40]]
        fused = rrf([vector_ranked, fulltext_search(fts, q["question"], 40)])[:RERANK_K]
        field = "embed_input" if RERANK_INPUT == "prefixed" else "text"
        scores = reranker.score(q["question"], [chunks[c][field] for c in fused])
        order = sorted(range(len(fused)), key=lambda i: -scores[i])
        ranked = [fused[i] for i in order]
        top_score = scores[order[0]]

        t0 = time.perf_counter()
        if top_score < NO_EVIDENCE_THRESHOLD:
            answer, evidence, refused = REFUSAL, [], True  # 早期終了: LLM を呼ばない
        else:
            evidence = select_evidence(ranked, chunks)
            messages = [{"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_message(q["question"], evidence, chunks, SAMPLES)}]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=False)
            answer = generate(model, tokenizer, prompt=prompt, max_tokens=512, sampler=sampler).strip()
            cites = cited_numbers(answer, len(evidence))
            refused = not cites and ("見つかりません" in answer or "記載がありません" in answer)
        elapsed = time.perf_counter() - t0

        cites = cited_numbers(answer, len(evidence))
        cite_ok = [(chunks[evidence[n - 1]]["file"], chunks[evidence[n - 1]]["heading"]) in gold for n in cites]
        row = {"id": q["id"], "question": q["question"], "answerable": bool(gold), "top_score": round(top_score, 3),
               "evidence": [f"{Path(chunks[c]['file']).name}#{chunks[c]['heading']}" for c in evidence],
               "answer": answer, "refused": refused, "cited": cites, "cite_ok": cite_ok,
               "verdict": judge(answer, q["answer_rules"]) if gold else None, "seconds": round(elapsed, 2)}
        rows.append(row)
        print(f"\n--- {q['id']} {q['question']}（最高点 {row['top_score']}、{row['seconds']} 秒）")
        print(f"根拠: {row['evidence']}")
        print(answer)
        print(f"→ 拒否={refused} 出典={cites} 出典の正否={cite_ok} 判定={row['verdict']}")

    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    match = sum(r["verdict"] == "match" for r in answerable)
    mismatch = sum(r["verdict"] == "mismatch" for r in answerable)
    undecided = len(answerable) - match - mismatch
    cites = [ok for r in answerable for ok in r["cite_ok"]]
    print("\n=== 集計 ===")
    print(f"回答の正答率     {match}/{match + mismatch} = {match / max(1, match + mismatch):.3f}（判定不能 {undecided} 件）")
    print(f"出典の適合率     {sum(cites)}/{len(cites)} = {sum(cites) / max(1, len(cites)):.3f}")
    print(f"回答拒否の正しさ {sum(r['refused'] for r in unanswerable)}/{len(unanswerable)}"
          f"（答えがあるのに拒否: {sum(r['refused'] for r in answerable)} 件）")
    seconds = sorted(r["seconds"] for r in rows if r["evidence"])
    print(f"生成の時間の中央値 {seconds[len(seconds) // 2]:.2f} 秒（LLM を呼んだ {len(seconds)} 問）")
    Path(os.environ.get("OUT_JSON", "ch15_answers.json")).write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
