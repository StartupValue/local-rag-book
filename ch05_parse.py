"""第 5 章: Markdown / テキストの文書を「本文＋出典の位置（locator）」の単位に分ける。

iKnow の src/ingest/parsers/text.py の考え方を簡略化したもの。
第 4 章で作った samples/ を読む。
"""
import json
import re
from pathlib import Path

MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def parse_markdown(text: str) -> list[dict]:
    """見出しの階層を積み上げながら、空行で区切った段落を 1 単位にする。"""
    units: list[dict] = []
    stack: list[tuple[int, str]] = []  # (見出しの深さ, 見出しの文字列)
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            path = [title for _, title in stack]
            units.append({"text": "\n".join(paragraph),
                          "locator": {"kind": "heading", "path": path}})
            paragraph.clear()

    for line in text.split("\n"):
        match = MD_HEADING.match(line)
        if match:
            flush()
            level = len(match.group(1))
            # 同じ深さ以上の見出しを外してから積む（## の次の ## は入れ替え）
            stack = [(lv, t) for lv, t in stack if lv < level] + [(level, match.group(2))]
        elif line.strip():
            paragraph.append(line.strip())
        else:
            flush()
    flush()
    return units


def format_locator(locator: dict) -> str:
    return " › ".join(locator["path"])


if __name__ == "__main__":
    path = Path("samples/規程/出張旅費規程_2026.md")
    units = parse_markdown(path.read_text(encoding="utf-8"))
    print(f"{path.name}: {len(units)} 単位")
    for unit in units:
        print(f"- 出典: {path.name} / {format_locator(unit['locator'])}")
        print(f"  locator: {json.dumps(unit['locator'], ensure_ascii=False)}")
        preview = unit["text"].replace("\n", " ")
        print(f"  本文: {preview[:36]}{'…' if len(preview) > 36 else ''}")
