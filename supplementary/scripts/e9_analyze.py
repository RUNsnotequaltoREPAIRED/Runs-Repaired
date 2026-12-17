# -*- coding: utf-8 -*-
r"""e9_analyze.py -- E9（契约臂换提议器 GLM-4.6）的事后审计与汇总，口径逐字复用 e_analyze：
keras_contract_rows（逐次尝试审计：posthoc_v22.judge_item v4 + guarded_call + 判空）→ keras_contract_stats
（接受面 / 事后审计干净池 / 拒修三分），与论文 §8.4 的 10 月主条件（接受 61、干净池 103）、关思考（113）、
消融（93）同口径。逐件审计记入 e_analyze.CAUDITS（tag=c_m2），本脚本另存 e_audit_e9.json。
用法：python -I -B e9_analyze.py"""
import json
import os
import sys

sys.path.insert(0, r".\threearm")
import e_analyze as A  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    recs = A.load("E9")
    tab = A.by_cond(recs, "keras").get("c_m2", {})
    done = {k: v for k, v in tab.items() if v.get("status") in A.__dict__.get("TERMINAL", ()) or v.get("status") in
            ("ok", "still_invalid", "refused_after_attempts", "excluded_resource")}
    rows = A.keras_contract_rows(done)
    s, cls = A.keras_contract_stats(rows, tag="c_m2")
    print("records:", len(tab), "terminal:", len(done), "audited:", len(rows))
    print("stats:", json.dumps(s, ensure_ascii=False, sort_keys=True))
    print("clean pools:", json.dumps(cls, ensure_ascii=False, sort_keys=True))
    models = {}
    for v in done.values():
        for a in v.get("attempts", []):
            models[a.get("model")] = models.get(a.get("model"), 0) + 1
    print("attempt models:", models)
    acc = sorted(k for k, v in done.items() if v.get("runs"))
    print("accepted (live gate):", len(acc), acc[:12], "..." if len(acc) > 12 else "")
    out = {k[5:]: v for k, v in A.CAUDITS.items() if k.startswith("c_m2|")}
    p = os.path.join(A.TA, "e_audit_e9.json")
    json.dump({"stats": s, "clean_pools": cls, "per_item_audit": out},
              open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", p, "per-item audits:", len(out))


if __name__ == "__main__":
    main()
