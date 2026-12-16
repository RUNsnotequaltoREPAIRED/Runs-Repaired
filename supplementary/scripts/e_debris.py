# -*- coding: utf-8 -*-
r"""e_debris.py — 1214：12 月各条件"打满预算的调用"到底返回了什么（候选字节数分布 + 样本）。
背景：10 月打满预算的响应正文 0 字节（空脚本 exit 0 = 假成功）；12 月重复运行同样的预算耗尽仍在（约半数调用打满），
但正文带了几字符残片（非零字节 → 语法错 → 不被接受）。只读。
用法：& .\.venv\Scripts\python.exe -u .\threearm\e_debris.py"""
import collections
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
TA = r".\threearm"
TO = {k for k, v in json.load(open(os.path.join(TA, "srcenv333_replay.json"), encoding="utf-8"))["records"].items() if v["rc"] != 0}


def dump(exp, cond, axis):
    p = os.path.join(TA, f"e_results_{exp}.json")
    if not os.path.exists(p):
        return
    recs = json.load(open(p, encoding="utf-8"))["records"]
    tab = {k.split("|", 2)[2]: v for k, v in recs.items() if v.get("cond") == cond and v.get("axis") == axis and k.split("|", 2)[2] not in TO}
    if not tab:
        return
    atts = [(k, a) for k, v in tab.items() for a in v.get("attempts", [])]
    cap = [(k, a) for k, a in atts if a.get("stop_reason") == "max_tokens"]
    sizes = collections.Counter()
    contents = collections.Counter()
    for k, a in cap:
        n = a.get("out_bytes")
        sizes["0" if n == 0 else "1-9" if n <= 9 else "10-99" if n <= 99 else "100+"] += 1
        try:
            contents[repr(open(a["cand"], encoding="utf-8", errors="replace").read()[:40])] += 1
        except OSError:
            pass
    st = collections.Counter(a.get("status") for k, a in cap)
    print(f"\n[{exp}:{cond}:{axis}] items={len(tab)} attempts={len(atts)} capped={len(cap)}  capped out_bytes: {dict(sizes)}  capped replay status: {dict(st)}")
    for c, n in contents.most_common(6):
        print(f"    {n:4d} x {c}")


for args in (("E7", "a_r1", "keras"), ("E7", "a_r2", "keras"), ("E3", "x_b1500", "keras"), ("E3", "x_b1500", "tf"),
             ("E8", "a_nothink", "keras"), ("E1", "c_nothink", "keras"), ("E1", "c_b8000", "keras")):
    dump(*args)

# 10 月参照：契约臂 out_c 候选里 0 字节 vs 1-9 字节 的尝试数（Keras 轴 LLM 路由件）
res = json.load(open(os.path.join(TA, "threearm_results.json"), encoding="utf-8"))["records"]
oct_sizes = collections.Counter()
oct_small = collections.Counter()
for k, v in res.items():
    if not (k.startswith("C|cedar") and v.get("attempts") and k[2:] not in TO):
        continue
    for a in v["attempts"]:
        f = os.path.join(TA, "out_c", k[2:].replace("|", "_") + f"_a{a.get('att')}.py")
        if not os.path.exists(f):
            oct_sizes["missing"] += 1
            continue
        n = os.path.getsize(f)
        oct_sizes["0" if n == 0 else "1-9" if n <= 9 else "10-99" if n <= 99 else "100+"] += 1
        if 0 < n <= 9:
            oct_small[repr(open(f, encoding="utf-8", errors="replace").read()[:40])] += 1
print(f"\n[October C-arm, Keras LLM-routed] candidate sizes over all attempts: {dict(oct_sizes)}")
for c, n in oct_small.most_common(5):
    print(f"    {n:4d} x {c}")
# 10 月自由修复臂 out_a：已落盘候选的规模分布（零字节 vs 小残片）
oa = os.path.join(TA, "out_a")
if os.path.isdir(oa):
    c = collections.Counter()
    for f in os.listdir(oa):
        if f.endswith(".py"):
            n = os.path.getsize(os.path.join(oa, f))
            c["0" if n == 0 else "1-9" if n <= 9 else "10-99" if n <= 99 else "100+"] += 1
    print(f"[October A-arm out_a files] {dict(c)}")
