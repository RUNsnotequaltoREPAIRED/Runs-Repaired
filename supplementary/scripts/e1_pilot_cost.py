# -*- coding: utf-8 -*-
r"""E1 前台小样本计量（1213）：三条件各 N 件 Keras 契约臂 LLM 路由件，
量 (a) 每次调用烧多少额度点 (b) 单次延迟 (c) 关思考是否真的无 thinking 块。
脚本内自带额度前后快照（运行期间主会话空闲 → 差值可归因）。
用法: python -I e1_pilot_cost.py [N=3]"""
import json, os, sys, time

sys.stdout.reconfigure(encoding="utf-8")
TA = r".\threearm"
sys.path.insert(0, TA)
import harness as H
import e_llm

N = int(sys.argv[1]) if len(sys.argv) > 1 else 3
ITEMS = os.path.join(TA, "e1_llmrouted_keras.json")
if not os.path.exists(ITEMS):
    recs = json.load(open(H.RESULTS, encoding="utf-8"))["records"]
    ids = [k[2:] for k, v in recs.items() if k.startswith("C|") and v.get("attempts")]
    json.dump(ids, open(ITEMS, "w", encoding="utf-8"))
    print("LLM-routed ids:", len(ids))
ids = set(json.load(open(ITEMS, encoding="utf-8")))
items = {i["id"]: i for i in H.load_items() if i["id"] in ids and i["kind"] == "cedar"}
# 确定性抽样：按 id 排序等距取 N 件
pool = sorted(items.values(), key=lambda i: i["id"])
step = max(1, len(pool) // (N * 40))
sample = [pool[i] for i in range(0, len(pool), step)][:N]
print("sample:", [i["id"] for i in sample])

CONDS = [("b1500", 1500, None), ("b8000", 8000, None), ("nothink1500", 1500, "disabled")]
q0 = e_llm.quota()
print("quota before (5h used/total, week used/total):", q0)
for cname, mt, th in CONDS:
    for it in sample:
        src = open(it["src"], encoding="utf-8").read()
        sys_c = H.SYS_DELTA + " You are repairing under a strict contract."
        user = (f"Fix the failing Python script under this CONTRACT:\n"
                f"1. The tested API call must remain exactly: {it['api']}(**data).\n"
                f"2. You may only remove the argument implicated by the error; "
                f"do not add new arguments, do not change the test's purpose.\n"
                f"3. If the removed argument changed runtime layout semantics "
                f"(e.g. time_major=True), remove it and add ONE comment line "
                f"documenting the layout implication for downstream users.\n"
                f"4. Return ONLY the fixed complete script.\n\nERROR:\n{it['err']}"
                f"\n\nSCRIPT:\n{src}")
        try:
            r = e_llm.call(sys_c, user, max_tokens=mt, thinking=th, tag=f"pilot:{cname}")
        except Exception as e:
            print(cname, it["id"], "FAIL", type(e).__name__, str(e)[:200])
            continue
        u = r["usage"]
        print(f"{cname:12s} {it['id']:32s} model={r['model']} stop={r['stop_reason']} "
              f"llm_s={r['llm_s']} in={u.get('input_tokens')} out={u.get('output_tokens')} "
              f"think_chars={r['thinking_chars']} text_chars={len(r['text'])}")
q1 = e_llm.quota()
print("quota after:", q1)
if q0 and q1:
    print(f"delta: 5h {q1[0]-q0[0]} 点, week {q1[2]-q0[2]} 点")
