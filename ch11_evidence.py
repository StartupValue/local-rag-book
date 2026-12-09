"""第 11 章: 再ランキングの結果から、LLM に渡す根拠を選ぶ（同じファイル最大 3 件・6 件・3,000 トークン・新旧の版）。

ch09_hybrid.py・ch10_rerank.py と同じフォルダに置いて実行する。
"""
import os
import re
import unicodedata
from pathlib import Path

from transformers import AutoTokenizer

from ch09_hybrid import HybridSearcher, load_chunks
from ch10_rerank import Reranker, rerank

LLM_MODEL = os.environ.get("MODEL_DIR", "mlx-community/Qwen3-8B-4bit")  # トークナイザだけを使う
MAX_PER_FILE, MAX_EVIDENCE, MAX_TOKENS = 3, 6, 3000

# ---- 新旧の版の判定: ファイル名から年・版表記を取り除いた残りが同じなら、同じ文書の版違いとみなす ----
VERSION_PATTERNS = [
    re.compile(r"20\d\d(?:年度|年)?"),
    re.compile(r"第\s*\d+\s*版"),
    re.compile(r"[_\-\s]?rev\.?\s*\d+", re.IGNORECASE),
    re.compile(r"(?<![a-z])v(?:er)?\.?\s*\d+(?:\.\d+)*", re.IGNORECASE),
    re.compile(r"\(\s*\d+\s*\)"),
]


def version_key(path: str) -> str | None:
    key = unicodedata.normalize("NFKC", Path(path).stem).lower()
    for pattern in VERSION_PATTERNS:
        key = pattern.sub(" ", key)
    key = re.sub(r"[\s_\-.・]+", "", key)
    return key or None


def same_version_group(a: str, b: str) -> bool:
    return version_key(a) is not None and version_key(a) == version_key(b) and Path(a).stem != Path(b).stem


# ---- 根拠の選択 ----
def select_diverse(ranked: list[dict], max_evidence: int = MAX_EVIDENCE) -> list[dict]:
    """再ランキングの順に、同じファイルは最大 3 件まで。外した枠は次点で埋めて 6 件まで。"""
    per_file: dict[str, int] = {}
    picked: list[dict] = []
    for cand in ranked:
        if len(picked) >= max_evidence:
            break
        if per_file.get(cand["path"], 0) >= MAX_PER_FILE:
            cand["note"] = "同じファイルが 3 件に達したので外す"
            continue
        per_file[cand["path"]] = per_file.get(cand["path"], 0) + 1
        picked.append(cand)
    return picked


def add_version_partners(selected: list[dict], ranked: list[dict], max_evidence: int = MAX_EVIDENCE) -> list[dict]:
    """採用した根拠の「版の相方」が上位 30 件にあれば加える（簡略化: 6 件を超えたら版と無関係な最下位と入れ替え）。"""
    picked = list(selected)
    for anchor in list(picked):
        present = {c["path"] for c in picked}
        for cand in ranked:
            if cand in picked or cand["path"] in present or not same_version_group(anchor["path"], cand["path"]):
                continue
            if len(picked) >= max_evidence:
                victims = [c for c in picked if not any(same_version_group(c["path"], o["path"]) for o in picked)
                           and not same_version_group(c["path"], cand["path"])]
                if not victims:
                    break
                victim = max(victims, key=lambda c: c["rank"])
                victim["note"] = "版の相方と入れ替えて外す"
                picked.remove(victim)
            cand["note"] = f"版の相方として追加（{Path(anchor['path']).stem} の相方）"
            picked.append(cand)
            present.add(cand["path"])
            break  # 1 つの文書の相方は、最上位のチャンク 1 件だけ
    return sorted(picked, key=lambda c: c["rank"])


def limit_tokens(selected: list[dict], count_tokens) -> list[dict]:
    """合計が 3,000 トークンを超えたら下位から外す（最低 1 件は残す）。"""
    picked = list(selected)
    for cand in picked:
        cand["tokens"] = count_tokens(cand["text"])
    while len(picked) > 1 and sum(c["tokens"] for c in picked) > MAX_TOKENS:
        picked.pop()
    return picked


if __name__ == "__main__":
    print("===== 版グループの判定 =====")
    for a, b in [("出張旅費規程_2026.md", "出張旅費規程_2025.md"), ("就業規則_v2.docx", "就業規則_第3版.docx"),
                 ("在宅勤務規程.md", "休暇規程.md"), ("議事録_2026-04-01.md", "議事録_2025-04-01.md")]:
        print(f"  {a:24s} {b:24s} key={version_key(a)!r:14s} / {version_key(b)!r:14s} 同じ版グループ: "
              f"{same_version_group(a, b)}")

    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)

    def count_tokens(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    chunks = load_chunks()
    searcher = HybridSearcher(chunks)
    reranker = Reranker()
    def run(question: str, max_evidence: int = MAX_EVIDENCE) -> None:
        rows = rerank(reranker, searcher, question)
        ranked = [{"rank": r, "id": cid, "score": s, "path": chunks[cid].path, "text": chunks[cid].text,
                   "label": chunks[cid].label()} for r, (cid, s, _) in enumerate(rows, start=1)]
        print(f"\n===== 質問: {question}（根拠の上限 {max_evidence} 件） =====")
        print("再ランキングの上位 8 件:")
        for c in ranked[:8]:
            print(f"  {c['rank']:2d}. {c['score']:.4f}  {c['label']}")
        selected = select_diverse(ranked, max_evidence)
        with_versions = add_version_partners(selected, ranked, max_evidence)
        evidence = limit_tokens(with_versions, count_tokens)
        print("LLM に渡す根拠:")
        for c in evidence:
            print(f"  [{c['rank']:2d} 位] {c['tokens']:3d} トークン  {c['label']}  {c.get('note', '')}")
        print(f"  合計 {sum(c['tokens'] for c in evidence)} トークン / {len(evidence)} 件")
        for c in ranked:
            if "note" in c and c not in evidence:
                print(f"  （{c['rank']} 位 {c['label']}: {c['note']}）")

    run("出張の規程を全部教えて")
    run("出張から戻ったら何日以内に精算する？")
    # 版の相方を足す処理を見るため、根拠の上限をわざと 3 件に下げる
    run("グリーン車は何 km 以上で使える？", max_evidence=3)
