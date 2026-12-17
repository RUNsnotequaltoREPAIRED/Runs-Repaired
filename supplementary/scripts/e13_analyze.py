# -*- coding: utf-8 -*-
r"""e13_analyze.py -- E13（契约臂跨厂商提议器 DeepSeek-Flash）的事后审计与汇总，口径逐字复用 e_analyze：
keras_contract_rows（逐次尝试审计：posthoc_v22.judge_item v4 + guarded_call + 判空）→ keras_contract_stats
（接受面 / 事后审计干净池 / 拒修三分），与论文 §8.4 的 10 月主条件（接受 61、干净池 103）、E9（GLM-4.6 提议器：
接受 23、干净池 106）同口径。逐件审计记入 e_analyze.CAUDITS（tag=c_ds），另存 e_audit_e13.json。
用法：python -I -B e13_analyze.py"""
import json
import os
import sys

sys.path.insert(0, r".\threearm")
import e_analyze as A  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
EXP, COND, TAG = "E13", "c_ds", "c_ds"
TERM = ("ok", "still_invalid", "refused_after_attempts", "excluded_resource")


def main():
    recs = A.load(EXP)
    tab = A.by_cond(recs, "keras").get(COND, {})
    done = {k: v for k, v in tab.items() if v.get("status") in TERM}
    rows = A.keras_contract_rows(done)
    s, cls = A.keras_contract_stats(rows, tag=TAG)
    print("records:", len(tab), "terminal:", len(done), "audited:", len(rows))
    print("stats:", json.dumps(s, ensure_ascii=False, sort_keys=True))
    print("clean pool (accepted clean + gate_strict):", s["acc_contract"] + s["ref_gate_strict"])
    models = {}
    for v in done.values():
        for a in v.get("attempts", []):
            models[a.get("model")] = models.get(a.get("model"), 0) + 1
    print("attempt models:", models)
    acc = sorted(k for k, v in done.items() if v.get("runs"))
    print("accepted (live gate):", len(acc), acc[:12], "..." if len(acc) > 12 else "")
    out = {k[len(TAG) + 1:]: v for k, v in A.CAUDITS.items() if k.startswith(TAG + "|")}
    p = os.path.join(A.TA, f"e_audit_{EXP.lower()}.json")
    json.dump({"stats": s, "clean_pool": s["acc_contract"] + s["ref_gate_strict"], "per_item_audit": out,
               "classification": cls},
              open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", p, "per-item audits:", len(out))


if __name__ == "__main__":
    main()
