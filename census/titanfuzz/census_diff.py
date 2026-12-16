# -*- coding: utf-8 -*-
"""TitanFuzz 双端 census 差分聚合：源 ok ∧ 目标 invalid = 跨版本 invalid 语料（torch 轴产品）。
分类口径：invalid_env/timeout/worker_died 不入漂移面；源 invalid∧目标 invalid=语料本体病（双端同病）。
可重跑（断点文件齐了再跑一次即终账）。"""
import json
import re
from collections import Counter

BASE = r".\torch_axis"


def load(side):
    d = json.load(open(rf"{BASE}\census_{side}_torch_fix_papi5.json", encoding="utf-8"))
    return {e["file"]: e for e in d["entries"]}


def err_cluster(err):
    e = err or ""
    if "unexpected keyword argument" in e:
        m = re.search(r"unexpected keyword argument '([^']+)'", e)
        return f"R-arg:{m.group(1)}" if m else "R-arg"
    if "No module named" in e:
        return "env"
    if "got an unexpected keyword" in e or "__init__() got an unexpected" in e:
        return "R-arg(init)"
    if "got multiple values" in e:
        return "sig-positional"
    if "required argument" in e or "missing required" in e:
        return "R-default/positional"
    if "deprecated" in e.lower():
        return "deprecated-warn"
    if "removed" in e.lower() or "no longer" in e.lower() or "was removed" in e.lower():
        return "R-API-removed"
    m = re.search(r"(\w+Error|\w+Exception)", e)
    return m.group(1) if m else "other"


def main():
    s1 = load("torch1")
    s2 = load("torch2")
    both = [f for f in s1 if f in s2]
    print(f"overlap: {len(both)} scripts (torch1 {len(s1)} / torch2 {len(s2)})")
    drift, src_bug, tgt_only_env = [], [], 0
    for f in both:
        a, b = s1[f], s2[f]
        if a["state"] == "ok" and b["state"] == "invalid":
            drift.append({**b, "cluster": err_cluster(b.get("err") or b.get("tail") or "")})
        elif a["state"] == "invalid" and b["state"] == "invalid":
            src_bug.append(f)
        elif a["state"] == "ok" and b["state"] == "invalid_env":
            tgt_only_env += 1
    print(f"DRIFT (src ok -> tgt invalid): {len(drift)}")
    print(f"both invalid (corpus bug): {len(src_bug)}")
    print(f"tgt env-only: {tgt_only_env}")
    print("\n-- drift clusters --")
    for c, n in Counter(d["cluster"] for d in drift).most_common(25):
        print(f"  {n:5d}  {c}")
    print("\n-- drift by API top --")
    for api, n in Counter(d["api"] for d in drift).most_common(20):
        print(f"  {n:4d}  {api}")
    out = {"overlap": len(both), "drift": drift, "both_invalid": src_bug}
    json.dump(out, open(rf"{BASE}\census_diff_torch.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"-> {BASE}\\census_diff_torch.json")


if __name__ == "__main__":
    main()
