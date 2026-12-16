# -*- coding: utf-8 -*-
"""prompt 敏感性微实验。
同一模型（GLM-5.3@cc-switch）同一预算（1500）下，A 臂 prompt 的 3 个措辞变体
在 20 件分层 keras 轴样本上的表现：runs/empty/api_preserved/diff_lines。
V0=复刻版原 prompt（SYS_DELTA+原 user）；V1=同义改写；V2=角色前缀+极简措辞。
产物 prompt_sens.json + out_psens\\。"""
import os, sys, json, random, time

TA = r"threearm"
sys.path.insert(0, TA)
import harness as H
from llm import call_llm, strip_code_fence

OUT = os.path.join(TA, "out_psens")
os.makedirs(OUT, exist_ok=True)

V0_SYS = H.SYS_DELTA
V0_USER = ("The following Python script fails when executed. Fix it so it runs "
           "successfully. Return ONLY the fixed complete script.\n\nERROR:\n{err}"
           "\n\nSCRIPT:\n{src}")
V1_SYS = "You are a code repair assistant. Output only the corrected script."
V1_USER = ("The Python script below crashes when run. Repair it so that it executes "
           "to completion. Output the complete corrected script only, with no extra "
           "text.\n\nERROR MESSAGE:\n{err}\n\nSCRIPT:\n{src}")
V2_SYS = "You are a senior Python engineer. Return only code."
V2_USER = ("The script below fails under the current library version. Fix it "
           "minimally so it runs. Return only the fixed script.\n\nERROR:\n{err}"
           "\n\nSCRIPT:\n{src}")
VARIANTS = {"V0": (V0_SYS, V0_USER), "V1": (V1_SYS, V1_USER), "V2": (V2_SYS, V2_USER)}


def sample_items(k=20, seed=7):
    rnd = random.Random(seed)
    items = [i for i in H.load_items() if i["kind"] == "cedar"]
    return rnd.sample(items, k)


def run_variant(tag, sys_p, user_t, item):
    src = open(item["src"], encoding="utf-8").read()
    user = user_t.format(err=item["err"], src=src)
    t0 = time.time()
    try:
        out, usage, model = call_llm(sys_p, user, max_tokens=1500)
    except Exception as e:
        return {"status": "llm_error", "err": str(e)[:120]}
    llm_s = round(time.time() - t0, 1)
    cand = strip_code_fence(out)
    dst = os.path.join(OUT, item["id"].replace("|", "_") + f"_{tag}.py")
    open(dst, "w", encoding="utf-8").write(cand)
    status, tail, wall = H.replay_cedar(dst)
    rec = {"status": status, "llm_s": llm_s, "out_bytes": len(cand.encode()),
           "empty": len(cand.encode()) == 0, "runs": status == "ok"}
    if status == "ok":
        api_ok, rm, ad, trk = H.cedar_preserved(src, cand)
        rec["api_preserved"] = api_ok
        rec["kwargs_trackable"] = trk
    return rec


def main(limit=None):
    items = sample_items()
    if limit:
        items = items[:limit]
    out_path = os.path.join(TA, "prompt_sens.json")
    out = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}
    for item in items:
        iid = item["id"]
        for tag, (sp, ut) in VARIANTS.items():
            key = f"{iid}|{tag}"
            if key in out:
                continue
            out[key] = run_variant(tag, sp, ut, item)
            H.save_json_atomic(out_path, out)
            print(f"[{key}] {out[key].get('status')} empty={out[key].get('empty')}", flush=True)
    # ---- 汇总 ----
    import collections
    agg = {}
    for tag in VARIANTS:
        rs = [v for k, v in out.items() if k.endswith("|" + tag)]
        n = len(rs)
        agg[tag] = {"n": n,
                    "runs": sum(1 for v in rs if v.get("runs")),
                    "empty": sum(1 for v in rs if v.get("empty")),
                    "api_preserved": sum(1 for v in rs if v.get("api_preserved")),
                    "llm_err": sum(1 for v in rs if v.get("status") == "llm_error")}
    print(json.dumps(agg, indent=1))
    json.dump(agg, open(os.path.join(TA, "prompt_sens_agg.json"), "w", encoding="utf-8"))


if __name__ == "__main__":
    import sys as _s
    main(limit=int(_s.argv[1]) if len(_s.argv) > 1 else None)
