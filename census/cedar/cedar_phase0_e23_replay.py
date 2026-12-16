# -*- coding: utf-8 -*-
"""phase0_e23 语料的目标端重放（EAGLE 调优约束生成的 ok 种子）。"""
import os, sys, subprocess, json, glob

SRC = r".\tools\CEDAR\src"
ROOT = r".\tools\cedar_corpus\phase0_e23"
REPORT = os.path.join(ROOT, "replay_report.json")

report = {}
for api in sorted(os.listdir(ROOT)):
    d = os.path.join(ROOT, api)
    if not os.path.isdir(d):
        continue
    files = os.listdir(d)
    ok_args = set(f[:-2] for f in files if f.endswith(".p")) - set(f[:-2] for f in files if f.endswith(".e"))
    scripts = sorted(glob.glob(os.path.join(d, "*.py")))
    report[api] = []
    for s in scripts:
        b = os.path.basename(s)[:-3]
        arg_hash = b.split("_")[0]
        if arg_hash + ".e" in files or arg_hash + ".emt" in files:
            continue
        try:
            r = subprocess.run([sys.executable, s], capture_output=True, text=True, timeout=60)
            status = "ok" if r.returncode == 0 else "exception"
            tail = (r.stderr or r.stdout or "")[-500:]
        except subprocess.TimeoutExpired:
            status, tail = "timeout", ""
        report[api].append({"script": b, "status": status, "tail": tail})
        print(f"   {b[:60]} -> {status}", flush=True)
    ok = sum(1 for x in report[api] if x["status"] == "ok")
    print(f"== {api}: {ok}/{len(report[api])} ok (源端 ok 种子 {len(ok_args)})", flush=True)

json.dump(report, open(REPORT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("written", REPORT)
