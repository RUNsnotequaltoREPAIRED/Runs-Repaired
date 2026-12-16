# -*- coding: utf-8 -*-
r"""e_script_len.py — Keras 轴 331 件脚本体长度（字符/行；论文解释 1,500 预算是否够写下一个完整脚本用）。
只读；不调 LLM。用法：& .\.venv\Scripts\python.exe -u .\threearm\e_script_len.py"""
import os
import statistics
import sys

sys.path.insert(0, r".\threearm")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import harness as HK

TO = {k for k, v in __import__("json").load(open(os.path.join(r".\threearm", "srcenv333_replay.json"), encoding="utf-8"))["records"].items() if v["rc"] != 0}
items = [i for i in HK.load_items() if i["kind"] == "cedar" and i["id"] not in TO]
chars, lines, n = [], [], 0
for it in items:
    try:
        txt = open(it["src"], encoding="utf-8", errors="replace").read()
    except OSError:
        continue
    n += 1
    chars.append(len(txt))
    lines.append(txt.count("\n") + 1)
chars.sort()
print(f"Keras axis scripts: n={n} (expect 331)")
print(f"chars: median={statistics.median(chars):.0f} p90={chars[int(len(chars) * 0.9)]} max={chars[-1]}")
print(f"lines: median={statistics.median(lines):.0f} max={max(lines)}")
print(f"rough tokens (chars/3.5..4): median {statistics.median(chars) / 4:.0f}-{statistics.median(chars) / 3.5:.0f}, "
      f"max {chars[-1] / 4:.0f}-{chars[-1] / 3.5:.0f}")
# 十月各臂候选（已接受）的实际输出规模：自由修复臂 out_a 候选字节数分布，作为"一个完整修复脚本的 token 量级"的实测参照
out_a = os.path.join(r".\threearm", "out_a")
if os.path.isdir(out_a):
    sz = sorted(os.path.getsize(os.path.join(out_a, f)) for f in os.listdir(out_a) if f.endswith(".py") and os.path.getsize(os.path.join(out_a, f)) > 0)
    if sz:
        print(f"October arm A candidates (non-empty, n={len(sz)}): bytes median={sz[len(sz) // 2]} p90={sz[int(len(sz) * 0.9)]} max={sz[-1]}")
