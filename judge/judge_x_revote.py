# -*- coding: utf-8 -*-
r"""judge_x_revote.py -- 对 judge_x_<tag>_<axis>.json 里指定的报错票补投一次（保留原报错记录在 prev_error）。
只用于传输/预算类错误（如 finish=length 空内容）；裁判拒判（"Script F is missing"）是裁判的真实回答，不补。
用法：python -I -B judge_x_revote.py <tag> <axis> <max_key> <max_tokens>   例：judge_x_revote.py ds tf 8000"""
import json
import os
import sys

sys.path.insert(0, r".\threearm")
import judge_xvendor as J  # noqa: E402

tag, axis, mt = sys.argv[1], sys.argv[2], int(sys.argv[3])
path = os.path.join(J.TA, f"judge_x_{tag}_{axis}.json")
d = json.load(open(path, encoding="utf-8"))
ch = "deepseek" if tag == "ds" else "ccswitch"
key = J.load_key() if ch == "deepseek" else None
items, final = J.build_axis(axis)
n = 0
for k, v in d.items():
    for i, x in enumerate(v["votes"]):
        if "error" not in x or "empty content" not in x.get("error", ""):
            continue
        _arm, iid = k.split("|", 1)
        _runs, _pos, cf, _empty = final(k)
        orig = open(items[iid]["src"], encoding="utf-8").read()
        cand = open(cf, encoding="utf-8", errors="replace").read() if cf and os.path.exists(cf) else J.NO_CAND
        try:
            r = J.call_ds(key, J.JUDGE_SYS, J.judge_prompt(axis, orig, cand), max_tokens=mt) if ch == "deepseek" \
                else J.call_ccswitch(J.JUDGE_SYS, J.judge_prompt(axis, orig, cand))
            q1, q3 = J.parse_verdict(r["text"])
            u = r["usage"]
            v["votes"][i] = {"q1": q1, "q3": q3, "raw_head": r["text"][:150], "served": r["served"], "finish": r["finish"],
                             "has_reasoning": r["has_reasoning"],
                             "prompt_tokens": u.get("prompt_tokens", u.get("input_tokens")),
                             "completion_tokens": u.get("completion_tokens", u.get("output_tokens")),
                             "prev_error": x.get("error"), "revoted_max_tokens": mt}
            print(k, "vote", i, "->", q1, q3, "| finish:", r["finish"], "| ct:", v["votes"][i]["completion_tokens"])
            n += 1
        except Exception as e:  # noqa: BLE001
            print(k, "vote", i, "STILL FAILED:", str(e)[:120])
J.save_atomic(path, d)
print("revoted:", n)
