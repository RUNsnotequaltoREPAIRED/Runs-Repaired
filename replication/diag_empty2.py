# -*- coding: utf-8 -*-
r"""诊断重跑：A 臂 2 件空响应案例（88c9a88f / ee630edc，1013 post-hoc 发现）。

现象：GLM-5.3 为推理模型，arm_a max_tokens=1500 下思考耗尽 token、text 块为空
→ 空候选文件 → rc-only oracle 判"跑通"= the published baseline 口径假成功。
本脚本给足预算（max_tokens=8000）重问同样 prompt，看 LLM 真实行为：
  - 修成什么样（默认恢复？换 API？转置？）
  - the published baseline 口径与保意图口径分别怎么判
产物：threearm\out_a_diag\ + threearm\diag_empty2.json（不动 threearm_results.json）。
"""
import os, sys, json, time

TA = r".\threearm"
sys.path.insert(0, TA)
from llm import call_llm, strip_code_fence
import harness as H

CASES = ["88c9a88f", "ee630edc"]
MAXT = 8000

def main():
    items = {i["id"].split("|")[-1][:8]: i for i in H.load_items() if i["kind"] == "cedar"}
    out = {}
    for cid in CASES:
        item = items[cid]
        src = open(item["src"], encoding="utf-8").read()
        user = (f"The following Python script fails when executed. Fix it so it runs "
                f"successfully. Return ONLY the fixed complete script.\n\nERROR:\n{item['err']}"
                f"\n\nSCRIPT:\n{src}")
        t0 = time.time()
        out_txt, usage, model = call_llm(H.SYS_DELTA, user, max_tokens=MAXT, timeout=600)
        llm_s = round(time.time() - t0, 1)
        cand = strip_code_fence(out_txt)
        d = os.path.join(TA, "out_a_diag")
        os.makedirs(d, exist_ok=True)
        dst = os.path.join(d, f"cedar_{item['api'].split('.')[-1]}_{cid}_a1.py")
        open(dst, "w", encoding="utf-8").write(cand)
        status, tail, wall = H.replay_cedar(dst)
        api_ok, rm, ad, trk = H.cedar_preserved(src, cand)
        out[cid] = {"llm_s": llm_s, "usage": usage, "model": model,
                    "replay": status, "cand_bytes": len(cand),
                    "api_preserved": api_ok, "kwargs_removed": rm, "kwargs_added": ad,
                    "kwargs_trackable": trk, "raw_len": len(out_txt)}
        print(cid, json.dumps(out[cid], ensure_ascii=False), flush=True)
    json.dump(out, open(os.path.join(TA, "diag_empty2.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

if __name__ == "__main__":
    main()
