# -*- coding: utf-8 -*-
r"""诊断：muffin A/C 臂 json_parse_fail 的预算敏感性（1013）。

假设：GLM-5.3 为推理模型，max_tokens=12000 覆盖思考+正文；思考耗掉大半 →
JSON 截断 → parse fail（与 cedar 空响应同根因：预算按非推理模型校准）。
本脚本对 2 件 muffin 残渣（cifar10_45 通道错配 / sinewave_42 未试过）用
max_tokens=32000 重问（已发表基线式自由 prompt，与 arm_a 相同），记录：
  raw 输出长度 / 是否可解析 / 若可解析 → build+forward 结果 / 保图判定。
产物：threearm\out_a_diag\ + threearm\diag_muffin_budget.json。
"""
import os, sys, json, time

TA = r"threearm"
sys.path.insert(0, TA)
from llm import call_llm, strip_code_fence
import harness as H

CASES = ["cifar10_45", "sinewave_42"]
MAXT = 32000

def main():
    items = {i["name"]: i for i in H.load_items() if i["kind"] == "muffin"}
    out = {}
    for name in CASES:
        item = items[name]
        orig = open(item["json_path"], encoding="utf-8").read()
        user = (f"The following JSON model spec fails when built and executed in Keras 3. "
                f"Fix the JSON so the model builds and runs. Return ONLY the fixed JSON.\n\n"
                f"ERROR:\n{item['err']}\n\nJSON:\n{orig}")
        t0 = time.time()
        try:
            txt, usage, model = call_llm(H.SYS_DELTA, user, max_tokens=MAXT, timeout=900)
        except Exception as e:
            out[name] = {"error": str(e)[:300]}
            print(name, "ERROR", e, flush=True)
            continue
        llm_s = round(time.time() - t0, 1)
        cand = strip_code_fence(txt)
        rec = {"llm_s": llm_s, "usage": usage, "model": model,
               "raw_len": len(txt), "cand_len": len(cand)}
        d = os.path.join(TA, "out_a_diag")
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, f"muffin_{name}_raw.txt"), "w", encoding="utf-8").write(txt)
        try:
            json.loads(cand)
            rec["json_parse"] = "ok"
            open(os.path.join(d, f"muffin_{name}_cand.json"), "w", encoding="utf-8").write(cand)
            status, tail, wall, shp, wi = H.muffin_stage(name, cand, "DIAG", 1, )
            lm, changed = H.muffin_preserved(orig, cand)
            rec.update({"stage_status": status, "wall_s": wall, "out_shape": shp,
                        "layer_multiset_preserved": lm, "changed_params": changed[:6], **wi})
        except Exception as e:
            rec["json_parse"] = f"fail: {type(e).__name__}: {str(e)[:120]}"
        out[name] = rec
        print(name, json.dumps(rec, ensure_ascii=False)[:400], flush=True)
    json.dump(out, open(os.path.join(TA, "diag_muffin_budget.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

if __name__ == "__main__":
    main()
