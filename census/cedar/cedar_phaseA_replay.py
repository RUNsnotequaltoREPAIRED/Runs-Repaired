# -*- coding: utf-8 -*-
"""CEDAR Phase A 目标端重放 + 签名聚类：EAGLE-17 语料（ok 种子过滤）→ K3 执行分类。
增量落盘；输出 per-api：ok/invalid/timeout + 失败签名聚类（修复规则命中统计）。"""
import os, sys, subprocess, json, glob, collections, re

CORPUS = r".\tools\cedar_corpus\generated_input\args\tensorflow\2.1.0"
REPORT = r".\tools\cedar_corpus\phaseA_replay_report.json"

def last_line(t):
    lines = [l for l in t.strip().splitlines() if l.strip()]
    return lines[-1][:150] if lines else "EMPTY"

def main():
    report = {}
    if os.path.exists(REPORT):
        report = json.load(open(REPORT, encoding="utf-8"))
    for api in sorted(os.listdir(CORPUS)):
        d = os.path.join(CORPUS, api)
        if not os.path.isdir(d) or api in report:
            continue
        files = set(os.listdir(d))
        rec = {"scripts": []}
        for s in sorted(glob.glob(os.path.join(d, "*.py"))):
            b = os.path.basename(s)[:-3]
            arg_hash = b.split("_")[0]
            if arg_hash + ".e" in files or arg_hash + ".emt" in files:
                continue
            try:
                r = subprocess.run([sys.executable, s], capture_output=True, text=True, timeout=60)
                status = "ok" if r.returncode == 0 else "invalid"
                tail = (r.stderr or r.stdout or "")[-500:]
            except subprocess.TimeoutExpired:
                status, tail = "timeout", ""
            rec["scripts"].append({"script": b, "status": status, "sig": last_line(tail), "tail": tail})
            print(f"   {b[:50]} -> {status}", flush=True)
        n_ok = sum(1 for x in rec["scripts"] if x["status"] == "ok")
        n_inv = sum(1 for x in rec["scripts"] if x["status"] == "invalid")
        sig_cl = collections.Counter(x["sig"] for x in rec["scripts"] if x["status"] == "invalid")
        rec["summary"] = {"ok": n_ok, "invalid": n_inv,
                          "timeout": sum(1 for x in rec["scripts"] if x["status"] == "timeout"),
                          "invalid_signatures": dict(sig_cl)}
        report[api] = rec
        json.dump(report, open(REPORT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"== {api}: ok={n_ok} invalid={n_inv} sigs={dict(sig_cl)}", flush=True)
    t_ok = sum(v["summary"]["ok"] for v in report.values())
    t_inv = sum(v["summary"]["invalid"] for v in report.values())
    print(f"\nTOTAL: ok={t_ok} invalid={t_inv} / {t_ok + t_inv}")

if __name__ == "__main__":
    main()
