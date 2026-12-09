"""第 12 章: 同じ根拠で iKnow 風プロンプトと素朴なプロンプトを比べ、出典番号の検証・要確認・思考モードを確かめる。

使い方（第 4 章で作った samples/ がカレントにある前提）:
    python ch12_answer.py
    MODEL_DIR=~/.iKnow/models/qwen3-8b RERANKER_DIR=~/.iKnow/models/japanese-reranker-large python ch12_answer.py
"""
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = os.environ.get("MODEL_DIR", "mlx-community/Qwen3-8B-4bit")
RERANKER = os.environ.get("RERANKER_DIR", "hotchpotch/japanese-reranker-cross-encoder-large-v1")
SAMPLES = Path(os.environ.get("SAMPLES_DIR", "samples"))

REFUSAL = "資料に記載が見つかりません"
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

# 実験のために更新日を固定する（実際の iKnow はファイルの更新時刻を使う）
UPDATED = {"出張旅費規程_2025.md": "2025-04-01", "出張旅費規程_2026.md": "2026-04-01"}
VERSIONED = {"出張旅費規程_2025.md", "出張旅費規程_2026.md"}


@dataclass
class Chunk:
    file_name: str
    heading: str  # 「文書の見出し › 節の見出し」
    text: str


def load_chunks() -> list[Chunk]:
    """samples の Markdown を「## 」の見出しで分ける（第 4 章と同じ素朴な分け方）。"""
    chunks = []
    for path in sorted(SAMPLES.rglob("*.md")):
        title, current, lines = "", "", []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
            elif line.startswith("## "):
                if current:
                    chunks.append(Chunk(path.name, f"{title} › {current}", "\n".join(lines).strip()))
                current, lines = line[3:].strip(), []
            elif current:
                lines.append(line)
        if current:
            chunks.append(Chunk(path.name, f"{title} › {current}", "\n".join(lines).strip()))
    return chunks


def pick(chunks: list[Chunk], file_name: str, section: str) -> Chunk:
    return next(c for c in chunks if c.file_name == file_name and section in c.heading)


def iknow_user_message(question: str, evidence: list[Chunk]) -> str:
    blocks = []
    for number, chunk in enumerate(evidence, start=1):
        header = f"[{number}] {chunk.file_name} / {chunk.heading} / 更新日 {UPDATED.get(chunk.file_name, '2026-01-15')}"
        if chunk.file_name in VERSIONED:
            header += "（同名の別版あり）"
        blocks.append(f"{header}\n{chunk.text}")
    return "## 資料\n\n" + "\n\n".join(blocks) + f"\n\n## 質問\n{question}"


def naive_user_message(question: str, evidence: list[Chunk]) -> str:
    """第 4 章の最小の RAG と同じ程度の素朴な渡し方（番号・ファイル名・更新日なし）。"""
    docs = "\n\n".join(c.text for c in evidence)
    return f"以下の資料を参考にして、質問に答えてください。\n\n資料:\n{docs}\n\n質問: {question}"


# --- 出典番号の検証（iKnow の src/answer/citations.py を簡略化したもの） ---
_ITEM = r"\d{1,4}(?:\s*[-–~〜]\s*\d{1,4})?"
CITATION_RE = re.compile(rf"\s?[\[［]\s*({_ITEM}(?:\s*[,、，]\s*{_ITEM})*)\s*[\]］]")


def numbers_in(inner: str) -> list[int]:
    out = []
    for m in re.finditer(r"(\d{1,4})(?:\s*[-–~〜]\s*(\d{1,4}))?", inner):
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        out += [n for n in range(min(a, b), max(a, b) + 1) if n not in out]
    return out


def strip_invalid(text: str, valid: set[int]) -> tuple[str, list[int], int]:
    """渡していない番号を除く。(除いた後の本文, 残った番号, 除いた数) を返す。"""
    cited, removed = [], 0

    def repl(m: re.Match) -> str:
        nonlocal removed
        written = numbers_in(m.group(1))
        kept = [n for n in written if n in valid]
        removed += len(written) - len(kept)
        cited.extend(n for n in kept if n not in cited)
        if len(kept) == len(written):
            return m.group(0)
        return (" [" + ", ".join(map(str, kept)) + "]") if kept else ""

    return CITATION_RE.sub(repl, text), cited, removed


def split_sentences(text: str) -> list[str]:
    pattern = re.compile(rf"[^。！？\n]+(?:[。！？]+)?(?:{CITATION_RE.pattern})*")
    return [m.group(0).strip() for line in text.split("\n") for m in pattern.finditer(line) if m.group(0).strip()]


def review(text: str, scores: dict[int, float], threshold: float = 0.5) -> list[tuple[str, list[int], bool]]:
    """文ごとに (文, 出典番号, 要確認か)。出典が無い文・出典の点数がすべて閾値未満の文が要確認。"""
    out = []
    for sentence in split_sentences(text):
        cited = [n for m in CITATION_RE.finditer(sentence) for n in numbers_in(m.group(1)) if n in scores]
        needs = (not cited) or all(scores[n] < threshold for n in cited)
        out.append((sentence, cited, needs))
    return out


# --- モデル ---
def generate(model, tokenizer, system: str | None, user: str, *, thinking: bool = False,
             max_tokens: int = 400) -> tuple[str, float, int, float]:
    """(回答, 最初の文字までの秒, 出力トークン数, 全体の秒)。"""
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=thinking)
    started = time.perf_counter()
    first, parts, last = None, [], None
    for response in stream_generate(model, tokenizer, prompt, max_tokens=max_tokens,
                                    sampler=make_sampler(temp=0.0)):
        parts.append(response.text)
        # 思考モードでは </think> の後の最初の文字を「回答の最初の文字」とみなす
        joined = "".join(parts)
        if thinking:
            visible = joined.split("</think>", 1)[1] if "</think>" in joined else ""
        else:
            visible = joined
        if first is None and visible.strip():
            first = time.perf_counter() - started
        last = response
    return "".join(parts), first or 0.0, last.generation_tokens, time.perf_counter() - started


def rerank_scores(tokenizer, model, question: str, evidence: list[Chunk]) -> list[float]:
    inputs = tokenizer([question] * len(evidence), [c.text for c in evidence], padding=True,
                       truncation=True, max_length=512, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        logits = model(**inputs).logits
    return torch.sigmoid(logits[:, 0]).float().tolist()


def main() -> None:
    chunks = load_chunks()
    c = lambda f, s: pick(chunks, f, s)  # noqa: E731
    cases = {
        "A 日当（新旧の版）": ("国内出張の日当はいくらですか？", [
            c("出張旅費規程_2026.md", "日当"), c("出張旅費規程_2025.md", "日当"),
            c("出張旅費規程_2026.md", "宿泊費"), c("経費精算マニュアル.md", "交際費")]),
        "B 計算させる質問": ("東京 23 区に 2 泊したときの宿泊費の上限は合計いくらですか？", [
            c("出張旅費規程_2026.md", "宿泊費"), c("出張旅費規程_2025.md", "宿泊費"),
            c("出張旅費規程_2026.md", "日当")]),
        "C 資料に答えが無い": ("海外出張のときの保険はどうなっていますか？", [
            c("出張旅費規程_2026.md", "目的"), c("出張旅費規程_2026.md", "交通費"),
            c("出張旅費規程_2026.md", "宿泊費")]),
        "D 型番の取り違え": ("KX-2201 の保証期間は何年ですか？", [
            c("製品FAQ.md", "KX-2210"), c("製品FAQ.md", "KX-2201"), c("製品FAQ.md", "トナー")]),
    }

    model, tokenizer = load(MODEL)
    rr_tok = AutoTokenizer.from_pretrained(RERANKER)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    rr_model = AutoModelForSequenceClassification.from_pretrained(RERANKER).to(device).eval()

    print("=" * 20, "実験 1: iKnow 風プロンプトと素朴なプロンプト", "=" * 20)
    for name, (question, evidence) in cases.items():
        print(f"\n## {name}: {question}")
        print("根拠: " + " / ".join(f"[{i}] {e.file_name} {e.heading.split(' › ')[-1]}"
                                    for i, e in enumerate(evidence, 1)))
        naive, *_ = generate(model, tokenizer, None, naive_user_message(question, evidence))
        print(f"--- 素朴なプロンプト ---\n{naive.strip()}")
        answer, *_ = generate(model, tokenizer, SYSTEM_PROMPT, iknow_user_message(question, evidence))
        print(f"--- iKnow 風プロンプト ---\n{answer.strip()}")
        cleaned, cited, removed = strip_invalid(answer, set(range(1, len(evidence) + 1)))
        refused = not cited and ("見つかりません" in cleaned or "記載がありません" in cleaned)
        print(f"検証: 引用 {cited} / 除いた番号 {removed} 個 / 回答拒否 {refused}")
        scores = rerank_scores(rr_tok, rr_model, question, evidence)
        print("再ランキングの点数: " + ", ".join(f"[{i}] {s:.3f}" for i, s in enumerate(scores, 1)))
        if not refused:
            for sentence, nums, needs in review(cleaned, dict(enumerate(scores, 1))):
                print(f"  {'要確認' if needs else 'OK    '} {nums} {sentence}")

    print("\n" + "=" * 20, "実験 2: 渡していない番号を書かせる", "=" * 20)
    # 本文に「第 5 条」「第 4 条」などの番号が出てくる根拠を 2 件だけ渡し、番号の混同が起きるか見る
    traps = {
        "条番号との混同": ("出張の精算の期限と、新幹線のグリーン車の条件を教えてください。", [
            c("出張旅費規程_2026.md", "精算"), c("出張旅費規程_2026.md", "交通費")]),
        "質問で番号を指示": ("資料 [5] に書かれている在宅勤務手当の金額を教えてください。", [
            c("在宅勤務規程.md", "手当"), c("在宅勤務規程.md", "回数")]),
        "多数の項目": ("休暇の種類と日数をすべて教えてください。", [
            c("休暇規程.md", "年次有給休暇"), c("休暇規程.md", "慶弔休暇"), c("休暇規程.md", "夏季休暇")]),
    }
    for name, (question, evidence) in traps.items():
        answer, *_ = generate(model, tokenizer, SYSTEM_PROMPT, iknow_user_message(question, evidence))
        cleaned, cited, removed = strip_invalid(answer, set(range(1, len(evidence) + 1)))
        print(f"\n## {name}: {question}（根拠 {len(evidence)} 件）")
        print(f"--- 生成そのまま ---\n{answer.strip()}")
        print(f"--- 検証後（引用 {cited} / 除いた番号 {removed} 個）---\n{cleaned.strip()}")

    print("\n" + "=" * 20, "実験 3: 思考モードのあり・なし", "=" * 20)
    question, evidence = cases["A 日当（新旧の版）"]
    user = iknow_user_message(question, evidence)
    for thinking in (False, True):
        text, ttft, tokens, total = generate(model, tokenizer, SYSTEM_PROMPT, user, thinking=thinking,
                                             max_tokens=2000)
        print(f"\n## enable_thinking={thinking}: 出力 {tokens} トークン / 回答の最初の文字 {ttft:.2f} 秒 / 全体 {total:.1f} 秒")
        if "</think>" in text:
            think, answer = text.split("</think>", 1)
            print(f"<think> の中身: {len(think)} 文字。冒頭 300 文字:\n{think.strip()[:300]}")
            print(f"--- </think> の後（回答）---\n{answer.strip()}")
        else:
            print(text.strip())


if __name__ == "__main__":
    main()
