# -*- coding: utf-8 -*-
r"""refusal_split.py -- tf 轴契约臂（C）63 件拒修的事后拆解（只读分析，零 LLM）。
对每件拒修记录：是否有跑通尝试；若有，取最后一次跑通尝试的候选文件，按 torch_preserved（度量 v2，与
posthoc / agg 同式）重判——契约干净（=实时闸门过严）/ 违约（callee 被换 / 加参 / 删参 / 改值）。
产物：threearm_tf\tf_refusal_split.json（counts + 逐件行）。论文 §8.4 "Refusals" 与表 6 表注引用。
用法：& .\.venv\Scripts\python.exe -u .\threearm_tf\refusal_split.py"""
import os, sys, json, collections

TA = r".\threearm_tf"
sys.path.insert(0, r".\threearm")
sys.path.insert(0, r".\threearm_torch")
sys.path.insert(0, TA)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import harness_tf as HTF
import harness_t as HT

OUT = os.path.join(TA, "tf_refusal_split.json")


def main():
    res = json.load(open(HTF.RESULTS, encoding="utf-8"))["records"]
    items = {i["id"]: i for i in HTF.load_items()}
    c = collections.Counter()
    rows = []
    for key, rec in sorted(res.items()):
        if not key.startswith("C|") or rec.get("status") != "refused_after_attempts":
            continue
        it = items[key.split("|", 1)[1]]
        ran = [a for a in rec.get("attempts", []) if a.get("status") == "ok"]
        row = {"key": key, "api": it["api"], "attempts": [a.get("status") for a in rec.get("attempts", [])]}
        if not ran:
            kind = "no_runnable_candidate"
            c[kind] += 1
            row.update({"class": kind})
            rows.append(row)
            continue
        f = os.path.join(TA, "out_c", it["id"].replace("|", "_") + f"_a{ran[-1]['att'] + 1}.py")
        if not os.path.exists(f):
            c["candidate_file_missing"] += 1
            row.update({"class": "candidate_file_missing"})
            rows.append(row)
            continue
        m = HTF.preserved_tf(open(it["src"], encoding="utf-8").read(),
                             open(f, encoding="utf-8", errors="replace").read(), it)
        clean = bool(m.get("contract_pres")) and not m.get("guarded")
        if clean:
            kind = "contract_clean_gate_too_strict"
        elif not m.get("api_ok_contract"):
            kind = "violates_callee_replaced_or_dropped"
        elif m.get("kwargs_added") and not m.get("added_ok"):
            kind = "violates_argument_added"
        elif m.get("kwargs_removed"):
            kind = "violates_argument_removed"
        else:
            kind = "violates_other"
        c[kind] += 1
        row.update({"class": kind, "candidate": os.path.relpath(f, r"."),
                    "kwargs_removed": m.get("kwargs_removed"), "kwargs_added": m.get("kwargs_added"),
                    "value_changed": m.get("value_changed"), "positional_count_ok": m.get("positional_count_ok")})
        rows.append(row)
    total = sum(c.values())
    assert total == 63, total
    out = {"_doc": "tf axis, contract arm (C): the 63 refused items, split by what the arm's last runnable "
                   "candidate did. Contract-clean candidates are those the decision-time gate refused although "
                   "they satisfy the contract under the final post-hoc calibers (metric v2).",
           "counts": dict(c), "total": total, "rows": rows}
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(dict(c), ensure_ascii=False), "total", total)
    print("saved:", OUT)


if __name__ == "__main__":
    main()
