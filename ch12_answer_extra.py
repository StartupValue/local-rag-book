"""第 12 章の追加実験: 本文に脚注番号がある根拠・版の違いを明示した質問・思考モードの比較（3 つの質問）。

ch12_answer.py の関数を使う。
"""
from mlx_lm import load

from ch12_answer import (MODEL, SYSTEM_PROMPT, Chunk, generate, iknow_user_message, load_chunks, pick,
                         strip_invalid)


def main() -> None:
    chunks = load_chunks()
    c = lambda f, s: pick(chunks, f, s)  # noqa: E731
    model, tokenizer = load(MODEL)

    print("=" * 20, "実験 2b: 本文に脚注の番号がある根拠", "=" * 20)
    # Web からの転記などで本文に [3] のような脚注番号が残っている文書を想定して作った根拠
    footnote = Chunk("テレワークFAQ.md", "テレワーク FAQ › 通信費",
                     "在宅勤務手当には通信費が含まれる[3]。自宅の回線を新たに契約する場合も、追加の支給はない[4]。")
    evidence = [c("在宅勤務規程.md", "手当"), footnote]
    question = "在宅勤務で自宅の回線を新しく契約したら、費用は支給されますか？"
    answer, *_ = generate(model, tokenizer, SYSTEM_PROMPT, iknow_user_message(question, evidence))
    cleaned, cited, removed = strip_invalid(answer, {1, 2})
    print(f"\n## {question}（根拠 2 件。[2] の本文に [3] [4] がある）")
    print(f"--- 生成そのまま ---\n{answer.strip()}")
    print(f"--- 検証後（引用 {cited} / 除いた番号 {removed} 個）---\n{cleaned.strip()}")

    print("\n" + "=" * 20, "実験 1b: 版の違いを明示して聞く", "=" * 20)
    evidence = [c("出張旅費規程_2026.md", "日当"), c("出張旅費規程_2025.md", "日当"),
                c("出張旅費規程_2026.md", "宿泊費"), c("経費精算マニュアル.md", "交際費")]
    for question in ("国内出張の日当はいくらですか？", "国内出張の日当は、2025 年版と 2026 年版でどう違いますか？"):
        answer, *_ = generate(model, tokenizer, SYSTEM_PROMPT, iknow_user_message(question, evidence))
        print(f"\n## {question}\n{answer.strip()}")

    print("\n" + "=" * 20, "実験 3: 思考モードのあり・なし", "=" * 20)
    cases = {
        "日当": ("国内出張の日当はいくらですか？", evidence),
        "計算": ("東京 23 区に 2 泊したときの宿泊費の上限は合計いくらですか？", [
            c("出張旅費規程_2026.md", "宿泊費"), c("出張旅費規程_2025.md", "宿泊費"),
            c("出張旅費規程_2026.md", "日当")]),
        "答えが無い": ("海外出張のときの保険はどうなっていますか？", [
            c("出張旅費規程_2026.md", "目的"), c("出張旅費規程_2026.md", "交通費"),
            c("出張旅費規程_2026.md", "宿泊費")]),
    }
    for name, (question, ev) in cases.items():
        user = iknow_user_message(question, ev)
        for thinking in (False, True):
            text, ttft, tokens, total = generate(model, tokenizer, SYSTEM_PROMPT, user, thinking=thinking,
                                                 max_tokens=2000)
            print(f"\n## [{name}] enable_thinking={thinking}: 出力 {tokens} トークン / "
                  f"回答の最初の文字 {ttft:.2f} 秒 / 全体 {total:.1f} 秒")
            if "</think>" in text:
                think, answer = text.split("</think>", 1)
                print(f"<think> の中身: {len(think)} 文字。冒頭 400 文字:\n{think.strip()[:400]}")
                print(f"--- </think> の後（回答）---\n{answer.strip()}")
            else:
                print(text.strip())


if __name__ == "__main__":
    main()
