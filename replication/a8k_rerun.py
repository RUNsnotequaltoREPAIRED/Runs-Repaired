# -*- coding: utf-8 -*-
r"""A 臂空响应 96 件 · 8K 帽重跑（1014 拍板"预算和模型都补"之预算维）。
目的：验证"空响应=推理预算 artifact 非模型能力"（EAGLE 段 2 件 8K 全变真修复的规模化版）。
协议：同 A 臂 prompt/SYS_DELTA/temperature，唯一变量 max_tokens 1500→8000；单 attempt
（与 §23.1 诊断协议一致）。判定：0B 检测 + replay runs + live preserved（rm/ad 记录，
posthoc 双口径事后用 posthoc_v22.judge 补）。断点续跑，逐件落盘 threearm\a8k_rerun.json。"""
import os, sys, json, time

TA = r".\threearm"
sys.path.insert(0, TA)
import harness as H
from llm import call_llm, strip_code_fence

OUT_DIR = os.path.join(TA, "out_a8k")
RES_JSON = os.path.join(TA, "a8k_rerun.json")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ph = json.load(open(os.path.join(TA, "threearm_posthoc_v22.json"), encoding="utf-8"))
    live = json.load(open(os.path.join(TA, "threearm_results.json"), encoding="utf-8"))["records"]
    items = {i["id"]: i for i in H.load_items()}
    # 空响应件：A 臂 cedarb，最终候选 0B
    empty_ids = []
    for k, v in ph.items():
        if not k.startswith("A|cedarb|"):
            continue
        cf = v.get("cand")
        if cf and os.path.exists(cf) and os.path.getsize(cf) == 0:
            empty_ids.append(k[2:])
    empty_ids.sort()
    print(f"empty-response items: {len(empty_ids)}", flush=True)

    res = json.load(open(RES_JSON, encoding="utf-8")) if os.path.exists(RES_JSON) else {}
    for iid in empty_ids:
        if iid in res:
            continue
        it = items[iid]
        src = open(it["src"], encoding="utf-8").read()
        user = (f"The following Python script fails when executed. Fix it so it runs "
                f"successfully. Return ONLY the fixed complete script.\n\nERROR:\n{it['err']}"
                f"\n\nSCRIPT:\n{src}")
        t0 = time.time()
        rec = {"id": iid, "api": it["api"]}
        try:
            out, usage, model = call_llm(H.SYS_DELTA, user, max_tokens=8000, timeout=600)
        except Exception as e:
            rec.update({"status": "llm_error", "err": str(e)[:200],
                        "wall_s": round(time.time() - t0, 1)})
            res[iid] = rec
            H.save_json_atomic(RES_JSON, res)
            print(f"[{iid}] llm_error {e}", flush=True)
            continue
        llm_s = round(time.time() - t0, 1)
        cand = strip_code_fence(out)
        dst = os.path.join(OUT_DIR, iid.replace("|", "_") + ".py")
        open(dst, "w", encoding="utf-8").write(cand)
        status, tail, wall = H.replay_cedar(dst)
        api_ok, rm, ad, trk = H.cedar_preserved(src, cand)
        rec.update({"status": status, "bytes": len(cand), "llm_s": llm_s, "replay_s": wall,
                    "runs": status == "ok", "api_preserved": api_ok,
                    "kwargs_removed": rm, "kwargs_added": ad, "kwargs_trackable": trk,
                    "usage": usage, "model": model,
                    "preserved_live": bool(api_ok and trk and not ad
                                           and (rm == [] or rm == ["time_major"])),
                    "fail_tail": "" if status == "ok" else tail[-200:]})
        res[iid] = rec
        H.save_json_atomic(RES_JSON, res)
        print(f"[{iid}] {status} bytes={len(cand)} runs={rec['runs']} "
              f"pres_live={rec['preserved_live']} ({llm_s}s)", flush=True)

    n = len(res)
    zero = sum(1 for v in res.values() if v.get("bytes") == 0)
    runs = sum(1 for v in res.values() if v.get("runs"))
    pres = sum(1 for v in res.values() if v.get("preserved_live"))
    print(f"\n===== A8K SUMMARY ===== n={n} empty0B={zero} runs={runs} "
          f"pres_live={pres}", flush=True)


if __name__ == "__main__":
    main()
