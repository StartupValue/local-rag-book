"""第 4 章: 会話の続きを、履歴を LLM に渡すだけの素朴なやり方で扱ってみる。

検索は 2 問目の文だけで行い、LLM には 1 問目の質問と回答も渡す。
ch04_minimal_rag.py と同じフォルダに置いて実行する。
"""
import sys

sys.argv = sys.argv[:1]  # ch04_minimal_rag.py の末尾の質問ループを空にする
import ch04_minimal_rag as rag  # noqa: E402  モデルと索引の準備はここで済む

from mlx_lm import generate  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402


def answer_with_history(history: list[tuple[str, str]], question: str, hits) -> str:
    context = "\n\n".join(f"[{n}] {c['source']}\n{c['text']}" for n, (_, c) in enumerate(hits, start=1))
    messages = [{"role": "system", "content": rag.SYSTEM}]
    for past_question, past_answer in history:  # 過去の会話を user / assistant の発言として足す
        messages += [{"role": "user", "content": past_question}, {"role": "assistant", "content": past_answer}]
    messages.append({"role": "user", "content": f"## 資料\n\n{context}\n\n## 質問\n{question}"})
    prompt = rag.llm_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return generate(rag.llm, rag.llm_tokenizer, prompt=prompt, max_tokens=300, sampler=make_sampler(temp=0.0))


CONVERSATIONS = [
    ["国内出張の日当はいくらですか？", "東京の場合は？"],
    ["国内出張の日当はいくらですか？", "日帰りの場合は？"],
]

for turns in CONVERSATIONS:
    history: list[tuple[str, str]] = []
    print("\n=== 会話 ===")
    for question in turns:
        hits = rag.search(question)  # 検索は今の質問の文だけで行う
        print(f"\n質問: {question}")
        for score, chunk in hits:
            print(f"  {score:.3f}  {chunk['source']}  {chunk['text'].splitlines()[0]}")
        reply = answer_with_history(history, question, hits).strip()
        print("回答: " + reply)
        history.append((question, reply))
