"""第 12 章: 第 4 章の最小の RAG で失敗した 2 問を、同じ根拠（第 4 章の上位 3 件）のまま iKnow 風プロンプトで聞き直す。

ch12_answer.py の関数を使う。第 4 章のプロンプト（system 1 文 + [n] パス付きの資料）も再現して並べる。
"""
import torch
from mlx_lm import load
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ch12_answer import (MODEL, RERANKER, SYSTEM_PROMPT, generate, iknow_user_message, load_chunks, pick,
                         rerank_scores, review, strip_invalid)

CH04_SYSTEM = "あなたは社内資料に基づいて答えるアシスタントです。与えられた資料だけを根拠に、簡潔に答えてください。"
FOLDER = {"製品FAQ.md": "製品", "出張旅費規程_2025.md": "規程", "休暇規程.md": "規程"}


def ch04_user_message(question, evidence):
    # 第 4 章と同じ形: [n] フォルダ/ファイル名 の次に「## 見出し」と本文
    context = "\n\n".join(
        f"[{n}] {FOLDER[c.file_name]}/{c.file_name}\n## {c.heading.split(' › ')[-1]}\n{c.text}"
        for n, c in enumerate(evidence, start=1))
    return f"## 資料\n\n{context}\n\n## 質問\n{question}"


def main() -> None:
    chunks = load_chunks()
    c = lambda f, s: pick(chunks, f, s)  # noqa: E731
    cases = {
        "TN-55": ("TN-55 はどのプリンター用のトナーですか？", [
            c("製品FAQ.md", "トナー"), c("製品FAQ.md", "KX-2210"), c("出張旅費規程_2025.md", "精算")]),
        "有給": ("年次有給休暇は入社 1 年後に何日もらえますか？", [
            c("休暇規程.md", "年次有給休暇"), c("休暇規程.md", "慶弔休暇"), c("休暇規程.md", "夏季休暇")]),
    }
    model, tokenizer = load(MODEL)
    rr_tok = AutoTokenizer.from_pretrained(RERANKER)
    rr = AutoModelForSequenceClassification.from_pretrained(RERANKER).to(
        "mps" if torch.backends.mps.is_available() else "cpu").eval()
    for name, (question, evidence) in cases.items():
        print(f"\n## {question}")
        print("根拠: " + " / ".join(f"[{i}] {e.file_name} {e.heading.split(' › ')[-1]}"
                                    for i, e in enumerate(evidence, 1)))
        old, *_ = generate(model, tokenizer, CH04_SYSTEM, ch04_user_message(question, evidence))
        print(f"--- 第 4 章のプロンプト ---\n{old.strip()}")
        new, *_ = generate(model, tokenizer, SYSTEM_PROMPT, iknow_user_message(question, evidence))
        print(f"--- iKnow 風プロンプト ---\n{new.strip()}")
        cleaned, cited, removed = strip_invalid(new, set(range(1, len(evidence) + 1)))
        refused = not cited and ("見つかりません" in cleaned or "記載がありません" in cleaned)
        print(f"検証: 引用 {cited} / 除いた番号 {removed} 個 / 回答拒否 {refused}")
        scores = rerank_scores(rr_tok, rr, question, evidence)
        print("再ランキングの点数: " + ", ".join(f"[{i}] {s:.3f}" for i, s in enumerate(scores, 1)))
        if not refused:
            for sentence, nums, needs in review(cleaned, dict(enumerate(scores, 1))):
                print(f"  {'要確認' if needs else 'OK    '} {nums} {sentence}")


if __name__ == "__main__":
    main()
