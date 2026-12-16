# -*- coding: utf-8 -*-
"""零 LLM 盘点：三轴 C 臂（契约臂）里哪些件走了 LLM、尝试数/空响应/延迟分布（只读 10 月结果档）。
用于估算 E1/E3 的调用量与设计新实验的件集。"""
import json, sys, collections, statistics

sys.stdout.reconfigure(encoding="utf-8")
SRC = {
    "keras": r".\threearm\threearm_results.json",
    "torch": r".\threearm_torch\threearm_torch_results.json",
    "tf": r".\threearm_tf\threearm_tf_results.json",
}
for axis, path in SRC.items():
    d = json.load(open(path, encoding="utf-8"))
    recs = d["records"]
    for arm in "ABC":
        rs = [(k, v) for k, v in recs.items() if k.startswith(arm + "|")]
        st = collections.Counter(v.get("status") for _, v in rs)
        n_att = sum(len(v.get("attempts") or []) for _, v in rs)
        n_llm_items = sum(1 for _, v in rs if v.get("attempts"))
        llm_s = [a.get("llm_s") for _, v in rs for a in (v.get("attempts") or []) if a.get("llm_s") is not None]
        ob = [a.get("out_bytes") for _, v in rs for a in (v.get("attempts") or []) if a.get("out_bytes") is not None]
        print(f"[{axis}] arm {arm}: n={len(rs)} status={dict(st)}")
        print(f"    LLM-routed items={n_llm_items} attempts={n_att} "
              f"llm_s median={statistics.median(llm_s) if llm_s else None} "
              f"p90={sorted(llm_s)[int(len(llm_s)*0.9)] if llm_s else None} max={max(llm_s) if llm_s else None} "
              f"sum={round(sum(llm_s)) if llm_s else None}s")
        if ob:
            print(f"    out_bytes: zero={sum(1 for x in ob if x == 0)} min_nonzero={min([x for x in ob if x] or [None])} "
                  f"median={statistics.median([x for x in ob if x] or [0])} max={max(ob)}")
        models = collections.Counter(v.get("llm_model") for _, v in rs if v.get("llm_model"))
        if models:
            print(f"    llm_model echo: {dict(models)}")
    if axis == "keras":
        # C 臂 LLM 路由件的 kind/api 分布
        rs = [(k, v) for k, v in recs.items() if k.startswith("C|") and v.get("attempts")]
        print("    C LLM-routed kind:", dict(collections.Counter(v.get("kind") for _, v in rs)))
        print("    C LLM-routed api top:", collections.Counter(v.get("api_or_name") for _, v in rs).most_common(25))
        # 示例一条
        k, v = rs[0]
        print("    sample key:", k)
        print("    sample rec keys:", list(v.keys()))
        print("    sample attempts:", json.dumps(v.get("attempts"), ensure_ascii=False)[:400])
