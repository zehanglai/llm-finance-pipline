#!/usr/bin/env python3
"""临时脚本: 修复 finance_qa.json 中字符串值内的裸 ASCII 双引号。

使用状态机逐字符扫描:
- 维护 "是否在字符串内" / "是否转义" 状态
- 字符串内的裸引号, 若其后(允许空白)不是 , } ] : 或文件结束, 则视为内容引号, 补上反斜杠转义
用法: python3 _fix_json.py [--apply]   # 不带 --apply 时只输出预览
"""
import json
import sys
from pathlib import Path

PATH = Path("data/raw/finance_qa.json")
APPLY = "--apply" in sys.argv


def fix_text(text: str) -> tuple[str, list[str]]:
    out: list[str] = []
    i, n = 0, len(text)
    in_str, esc = False, False
    changes: list[str] = []

    while i < n:
        c = text[i]
        if in_str:
            if esc:
                out.append(c)
                esc = False
                i += 1
                continue
            if c == "\\":
                out.append(c)
                esc = True
                i += 1
                continue
            if c == '"':
                j = i + 1
                while j < n and text[j] in " \t\r\n":
                    j += 1
                if j >= n or text[j] in ",}]:":
                    # 真正的字符串结束符(值结束后的逗号/括号, 或键名后的冒号)
                    in_str = False
                    out.append(c)
                    i += 1
                    continue
                # 字符串内容中的裸引号 -> 转义
                changes.append(f"  col {i}: ...{text[max(0, i-10):i+10]}...")
                out.append('\\"')
                i += 1
                continue
            out.append(c)
            i += 1
            continue
        # 字符串外
        if c == '"':
            in_str = True
        out.append(c)
        i += 1

    return "".join(out), changes


def main() -> None:
    text = PATH.read_text(encoding="utf-8")
    fixed, changes = fix_text(text)
    data = json.loads(fixed)  # 校验修复后是否合法
    print(f"记录数: {len(data)}")
    print(f"待转义裸引号: {len(changes)} 处")
    for ch in changes:
        print(ch)
    if APPLY and changes:
        PATH.write_text(fixed, encoding="utf-8")
        print("已写回文件")


if __name__ == "__main__":
    main()
