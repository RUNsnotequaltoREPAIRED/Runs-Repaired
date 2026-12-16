# -*- coding: utf-8 -*-
r"""posthoc v2.2 对 AM2/ADS/A8K 补跑（1015）：模型×预算矩阵的口径债清偿。
复用 posthoc_v22.judge（同 strict/contract 双口径、同 alpha→negative_slope 白名单）。
候选：out_am2/out_ads 的 {stem}_a{au}.py；out_a8k 的 {stem}.py（单 attempt 无后缀）。
分母：am2/ads=331（A 臂全量）、a8k=98（空响应件子集）。
输出 threearm\posthoc_am2ads.json：每条件 runs/empty/guard/net + strictA/contractB（全量与净真两档）。"""
import os, sys, json

TA = r".\threearm"
sys.path.insert(0, TA)
import posthoc_v22 as P
# 1214 v3：守卫判定改用 posthoc_v22.guarded_call（AST 包裹判定），不再用 matrix_final.guarded 的全文正则

CONDS = [
    # 主条件补判（1015 写作期）：与另三条件同一代码路径/同一文件名规则，消除 final_agg 与
    # matrix_final 的 runs 口径差（319 vs 321）——T4 表单源生成。
    ("GLM-5.3x1500(main)", None, "out_a", "{stem}_a{au}.py"),
    ("GLM-4.6x1500", "am2_rerun.json", "out_am2", "{stem}_a{au}.py"),
    ("flashx1500", "ads_rerun.json", "out_ads", "{stem}_a{au}.py"),
    ("GLM-5.3x8000(98)", "a8k_rerun.json", "out_a8k", "{stem}.py"),
]


def load_cond(fn):
    if fn is None:
        live = json.load(open(os.path.join(TA, "threearm_results.json"), encoding="utf-8"))["records"]
        return {k[2:]: v for k, v in live.items() if k.startswith("A|cedar")}
    return json.load(open(os.path.join(TA, fn), encoding="utf-8"))


def run():
    out = {}
    for nm, fn, outdir, fmt in CONDS:
        data = load_cond(fn)
        recs = {}
        runs = empty = guard = 0
        strictA = contractB = net_runs = net_strict = net_contract = 0
        n = 0
        for iid, v in data.items():
            it = P.ITEMS.get(iid)
            if not it:
                continue
            n += 1
            au = v.get("attempts_used") or 1
            f = os.path.join(TA, outdir, fmt.format(stem=iid.replace("|", "_"), au=au))
            if not (v.get("runs") and os.path.exists(f)):
                continue
            runs += 1
            src = open(f, encoding="utf-8").read()
            g = bool(P.guarded_call(src, it["api"]))
            # Empty = 0 字节或纯空白/注释候选（1215：与 tf/torch 的 torch_preserved、12 月分析同口径；10 月各条件实测 0 件纯注释）
            is_empty = os.path.getsize(f) == 0 or not any(
                ln.strip() and not ln.strip().startswith("#") for ln in src.splitlines())
            if is_empty:
                empty += 1
            elif g:
                guard += 1
            else:
                net_runs += 1
            try:
                vA, vB, det = P.judge_item(it, src)
            except Exception as e:
                vA, vB, det = "error", "error", {"err": str(e)[:120]}
            gone = det.get("rm_gone") or {}
            recs[iid] = {"verdictA": vA, "verdictB": vB, "guard": g, "empty": is_empty,
                         "rm_still_valid": sorted(k for k, ok in gone.items() if not ok),
                         "callee_rebound": det.get("callee_rebound") or [],
                         **{k: det.get(k) for k in ("removed", "added", "writes", "api_ok", "dyn")}}
            if vA == "preserved":
                strictA += 1
            if vB == "preserved":
                contractB += 1
            if (not is_empty) and (not g):
                if vA == "preserved":
                    net_strict += 1
                if vB == "preserved":
                    net_contract += 1
        out[nm] = {"n": n, "runs": runs, "empty": empty, "guard": guard, "net_runs": net_runs,
                   "strictA": strictA, "strictA_pct": round(strictA / n * 100, 1),
                   "contractB": contractB, "contractB_pct": round(contractB / n * 100, 1),
                   "net_strictA": net_strict, "net_strictA_pct": round(net_strict / n * 100, 1),
                   "net_contractB": net_contract, "net_contractB_pct": round(net_contract / n * 100, 1),
                   "records": recs}
        summ = {k: v for k, v in out[nm].items() if k != "records"}
        print(f"[{nm}] {json.dumps(summ, ensure_ascii=False)}", flush=True)
    json.dump(out, open(os.path.join(TA, "posthoc_am2ads.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nsaved: .\\threearm\\posthoc_am2ads.json")
    print("参照（final_agg_331 主条件旧口径）：strictA 85(25.7%) / contractB 168(50.8%) — "
          "主条件行以本文件为准（单源）")


if __name__ == "__main__":
    run()
