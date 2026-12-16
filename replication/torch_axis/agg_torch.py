# -*- coding: utf-8 -*-
r"""torch 轴四臂聚合：五列矩阵（runsΔ/空响应/守卫/净真跑通/净真保意图）+ posthoc 双口径。
输入：threearm_torch_results.json（live）+ posthoc_torch.json（度量重算）。
输出：agg_torch.json + 控制台 markdown 表。口径与主实验 matrix_final 对齐（§5-24/25）。"""
import os, sys, json, collections

TA = r".\threearm_torch"
sys.path.insert(0, TA)
import harness_t as H


def main():
    results = json.load(open(os.path.join(TA, "threearm_torch_results.json"),
                             encoding="utf-8"))["records"]
    ph_path = os.path.join(TA, "posthoc_torch.json")
    ph = json.load(open(ph_path, encoding="utf-8")) if os.path.exists(ph_path) else {}

    fam = {}  # id -> 机制族段（聚合第二维）
    apis = {}
    for it in H.load_items():
        fam[it["id"]] = it["cluster"]
        apis[it["id"]] = it["api"]

    agg = {}
    for arm in ["A", "B", "C", "D"]:
        # 1213：带 invalid 标记或 api 与条目当前 api 不符的记录（id 迁移前占了新 id 的旧记录）不进聚合
        recs = {k: r for k, r in results.items() if k.startswith(arm + "|")
                and not r.get("invalid") and apis.get(k.split("|", 1)[1]) == r.get("api")}
        rows = {}
        for key, r in recs.items():
            item_id = key.split("|", 1)[1]
            m = ph.get(key, {})
            runs = bool(r.get("runs"))
            empty = bool(m.get("empty", r.get("empty")))
            guarded = bool(m.get("guarded", r.get("guarded")))
            net_runs = runs and not empty and not guarded
            strict = bool(m.get("strict_pres", r.get("preserved_strict"))) and net_runs
            # v2.1 改判（对齐主实验 pool_size 语义）：R-default 加回==源端 1.12 默认行为
            # （stft return_complex=False）——按"值级恢复源端默认"放行 strict。
            # 1214 v2：必须核值——自由修复臂的 return_complex=True（源端默认 False）不得据此放行
            # （1214 之前 torch_preserved 的 v2 度量已把这类加参判 strict，此处只为兼容旧度量文件）。
            if not strict and net_runs and m.get("kwargs_added") == ["return_complex"] \
                    and m.get("added_values", {}).get("return_complex") is False \
                    and not m.get("kwargs_removed") and not m.get("value_changed"):
                strict = True
                r["_strict_v21_granted"] = True
            contract = bool(m.get("contract_pres", r.get("preserved_contract"))) and net_runs
            rows[key] = {"cluster": fam.get(item_id, "?"), "runs": runs, "empty": empty,
                         "guarded": guarded, "net_runs": net_runs, "strict": strict,
                         "contract": contract,
                         "status": r.get("status")}
        n = len(rows)
        agg[arm] = {
            "n": n,
            "runs": sum(v["runs"] for v in rows.values()),
            "empty": sum(v["empty"] for v in rows.values()),
            "guarded": sum(v["guarded"] for v in rows.values()),
            "net_runs": sum(v["net_runs"] for v in rows.values()),
            "net_strict": sum(v["strict"] for v in rows.values()),
            "net_contract": sum(v["contract"] for v in rows.values()),
            "by_cluster": dict(collections.Counter(
                v["cluster"] for v in rows.values() if v["net_runs"])),
            "rows": rows,
        }
    H.save_json_atomic(os.path.join(TA, "agg_torch.json"), agg)

    hdr = (f"{'arm':4s} {'n':>3s} {'runsΔ':>7s} {'empty':>5s} {'guard':>5s} "
           f"{'net_runs':>8s} {'net_strict':>10s} {'net_contract':>12s}")
    print(hdr)
    print("-" * len(hdr))
    for arm in ["A", "B", "C", "D"]:
        a = agg[arm]
        if not a["n"]:
            print(f"{arm:4s} {a['n']:>3d}  (未跑)")
            continue
        pct = lambda x: f"{x}({x/a['n']*100:.0f}%)"
        print(f"{arm:4s} {a['n']:>3d} {pct(a['runs']):>7s} {a['empty']:>5d} {a['guarded']:>5d} "
              f"{pct(a['net_runs']):>8s} {pct(a['net_strict']):>10s} {pct(a['net_contract']):>12s}")
    # 状态分布
    print("\nstatus 分布:")
    for arm in ["A", "B", "C", "D"]:
        c = collections.Counter(agg[arm]["rows"][k]["status"] for k in agg[arm]["rows"]) \
            if agg[arm]["rows"] else {}
        print(f"  {arm}: {dict(c)}")


if __name__ == "__main__":
    main()
