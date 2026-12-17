# -*- coding: utf-8 -*-
r"""judge_pos_summary.py -- 裁判阳性对照（judge_xvendor.py --arm D 的产物 judge_pos_{tag}_{axis}.json）的汇总。

对照设计（internal notes C1）：三路裁判对 56 件接受件无一 REPLACED——是接受件确实保持了测试，还是裁判
从不说 REPLACED（地板效应）？对照 = D 臂（Cluster，按构造用标准模型替换测试、0% 保持）的逐件候选，
每轴固定种子抽 20 件，同一提示词、每件 3 票。预期 REPLACED ≈ 100%。
口径：与 judge_summary._majority 同款多数票；REPLACED 票数 / 总票数、多数 REPLACED 件数 / 判定件数。

用法：python -I -B judge_pos_summary.py [glm54|m2|ds|all]   （缺省 all；产物按脚本自身位置定位，任意 cwd 可跑）"""
import collections
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
TAGS = {"glm54": "GLM-5.4 (cc-switch channel)", "m2": "GLM-4.6 (Zhipu direct; the paper's judge)",
        "ds": "deepseek-flash (cross-vendor)"}
AXES = ("keras", "tf", "torch")


def majority(votes):
    """与 judge_summary._majority 同款：有效票里的多数；无有效票 → '?'；并列 → 'SPLIT'。"""
    v = [x for x in votes if x in ("PRESERVED", "PARTIAL", "REPLACED")]
    if not v:
        return "?"
    c = collections.Counter(v)
    top = c.most_common()
    return top[0][0] if len(top) == 1 or top[0][1] > top[1][1] else "SPLIT"


def summarize(tag):
    out = {}
    for ax in AXES:
        p = os.path.join(HERE, f"judge_pos_{tag}_{ax}.json")
        if not os.path.exists(p):
            out[ax] = None
            continue
        recs = json.load(open(p, encoding="utf-8"))
        votes = [v for r in recs.values() for v in r.get("votes", [])]
        valid = [v.get("q3") for v in votes if v.get("q3") in ("PRESERVED", "PARTIAL", "REPLACED")]
        maj = [majority([v.get("q3") for v in r.get("votes", [])]) for r in recs.values()]
        served = collections.Counter(v.get("served") for v in votes if v.get("served"))
        out[ax] = {"items": len(recs), "votes": len(votes), "valid": len(valid), "errors": len(votes) - len(valid),
                   "repl_votes": valid.count("REPLACED"), "partial_votes": valid.count("PARTIAL"),
                   "preserved_votes": valid.count("PRESERVED"),
                   "maj_replaced": maj.count("REPLACED"), "unan_replaced": sum(
                       1 for r in recs.values() if r.get("votes") and all(v.get("q3") == "REPLACED" for v in r["votes"])),
                   "maj_other": {k: n for k, n in collections.Counter(maj).items() if k != "REPLACED"},
                   "served": dict(served)}
    return out


def main():
    tags = list(TAGS) if len(sys.argv) < 2 or sys.argv[1] == "all" else [sys.argv[1]]
    for tag in tags:
        s = summarize(tag)
        print(f"=== positive control, judge = {TAGS.get(tag, tag)} ===")
        tot = collections.Counter()
        for ax in AXES:
            x = s[ax]
            if not x:
                print(f"  {ax:5s}: (not run)")
                continue
            for k in ("items", "votes", "valid", "errors", "repl_votes", "maj_replaced", "unan_replaced", "partial_votes", "preserved_votes"):
                tot[k] += x[k]
            print(f"  {ax:5s}: items={x['items']} votes={x['votes']} (valid {x['valid']}, errors {x['errors']}) "
                  f"REPLACED votes={x['repl_votes']}/{x['valid']} majority-REPLACED items={x['maj_replaced']}/{x['items']} "
                  f"(unanimous {x['unan_replaced']}) other majorities={x['maj_other']} served={x['served']}")
        if tot["items"]:
            pct_v = tot["repl_votes"] / tot["valid"] * 100 if tot["valid"] else 0
            pct_i = tot["maj_replaced"] / tot["items"] * 100
            print(f"  total: items={tot['items']} valid votes={tot['valid']} REPLACED votes={tot['repl_votes']} "
                  f"({pct_v:.0f}%) majority-REPLACED items={tot['maj_replaced']}/{tot['items']} ({pct_i:.0f}%) "
                  f"served={sorted({k for ax in AXES if s[ax] for k in s[ax]['served']})}")


if __name__ == "__main__":
    main()
