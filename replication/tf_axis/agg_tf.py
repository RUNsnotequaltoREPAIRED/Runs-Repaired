# -*- coding: utf-8 -*-
r"""tf 侧 posthoc + 聚合（对齐 agg_torch.py 五列口径）。"""
import os, sys, json, glob, re, collections

TA = r".\threearm_tf"
sys.path.insert(0, TA)
import harness_tf as H


def final_number(arm, rec):
    """该条目最终候选的文件编号（记录驱动；对应 harness_tf 里 _write_cand 的各调用点）：
    A 臂 _a{attempts_used}（三次未过=3；中途出错=已写出的尝试数）；
    规则路径（B 臂、C 臂规则先吃）恒为 _a1（fix_pipeline_tf 只写一个文件）；
    C 臂 LLM 路径 _a{attempts_used+1}（接受件）/ _a{尝试数+1}（三轮皆拒，审最后一个）。"""
    atts = rec.get("attempts") or []
    if arm == "A":
        return rec.get("attempts_used") or len(atts) or 1
    if rec.get("via") == "llm_contract":
        return (rec.get("attempts_used") or len(atts)) + 1
    if rec.get("rules"):
        return 1
    if rec.get("status") == "refused_after_attempts":
        return len(atts) + 1
    return None


def find_cand(arm, item_id, rec):
    """记录驱动的最终候选路径。
    1213 修复两步：旧逻辑按 _a{attempts_used} 取文件，而 harness_tf 把契约臂 LLM 尝试写成
    _a{att+1}——只要该文件存在就读到更早的候选（本轴 75 行读错，其中 12 件被接受项因此被
    误判为契约违例；修复前产物备份在 a backup directory）。中间版"取编号最大"会被
    崩溃运行留下的孤儿文件带偏（torch 轴实锤），故改为记录驱动；记录指向的文件不在时退回
    "编号最大"并打标记。"""
    base = item_id.replace("|", "_")
    n = final_number(arm, rec)
    d = os.path.join(TA, f"out_{arm.lower()}")
    p = os.path.join(d, f"{base}_a{n}.py") if n is not None else None
    if p and os.path.exists(p):
        return p, "record"
    files = sorted(glob.glob(os.path.join(d, base + "_a*.py")),
                   key=lambda f: int(re.search(r"_a(\d+)\.py$", f).group(1)))
    return (files[-1], "fallback_max") if files else (None, None)


def posthoc():
    results = json.load(open(os.path.join(TA, "threearm_tf_results.json"),
                             encoding="utf-8"))["records"]
    items = {i["id"]: i for i in H.load_items()}
    out, skipped, fallbacks = {}, [], []
    for key, rec in sorted(results.items()):
        arm, item_id = key.split("|", 1)
        if arm == "D" or rec.get("status") in ("not_auto", "llm_error", "harness_error"):
            continue
        item = items.get(item_id)
        if not item:
            continue
        # 1213：带 invalid 标记或 api 与条目当前 api 不符的记录（id 迁移前的旧记录）不进审计
        if rec.get("invalid") or (rec.get("api") and rec.get("api") != item["api"]):
            skipped.append(key)
            continue
        cand_path, how = find_cand(arm, item_id, rec)
        if not cand_path or not os.path.exists(cand_path):
            continue
        if how != "record":
            fallbacks.append(key)
        orig = open(item["src"], encoding="utf-8").read()
        cand = open(cand_path, encoding="utf-8").read()
        m = H.preserved_tf(orig, cand, item)
        m["cand_file"] = cand_path
        m["cand_bytes"] = os.path.getsize(cand_path)
        m["_lookup"] = how
        out[key] = m
    H.save_json_atomic(os.path.join(TA, "posthoc_tf.json"), out)
    print(f"invalid records skipped ({len(skipped)}):", ", ".join(skipped))
    print(f"fallback lookups ({len(fallbacks)}):", ", ".join(fallbacks))
    return out, results


def main():
    ph, results = posthoc()
    fam = {i["id"]: i["api"] for i in H.load_items()}
    agg = {}
    for arm in ["A", "B", "C", "D"]:
        # 1213：带 invalid 标记或 api 与条目当前 api 不符的记录不进聚合
        recs = {k: r for k, r in results.items() if k.startswith(arm + "|")
                and not r.get("invalid")
                and (not r.get("api") or r.get("api") == fam.get(k.split("|", 1)[1]))}
        rows = {}
        for key, r in recs.items():
            item_id = key.split("|", 1)[1]
            m = ph.get(key, {})
            runs = bool(r.get("runs"))
            empty = bool(m.get("empty", r.get("empty")))
            guarded = bool(m.get("guarded", r.get("guarded")))
            net_runs = runs and not empty and not guarded
            strict = bool(m.get("strict_pres", r.get("preserved_strict"))) and net_runs
            contract = bool(m.get("contract_pres", r.get("preserved_contract"))) and net_runs
            rows[key] = {"api": fam.get(item_id, "?"), "runs": runs, "empty": empty,
                         "guarded": guarded, "net_runs": net_runs, "strict": strict,
                         "contract": contract, "status": r.get("status")}
        n = len(rows)
        agg[arm] = {
            "n": n,
            "runs": sum(v["runs"] for v in rows.values()),
            "empty": sum(v["empty"] for v in rows.values()),
            "guarded": sum(v["guarded"] for v in rows.values()),
            "net_runs": sum(v["net_runs"] for v in rows.values()),
            "net_strict": sum(v["strict"] for v in rows.values()),
            "net_contract": sum(v["contract"] for v in rows.values()),
            "rows": rows,
        }
    H.save_json_atomic(os.path.join(TA, "agg_tf.json"), agg)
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
    print("\nstatus 分布:")
    for arm in ["A", "B", "C", "D"]:
        c = collections.Counter(agg[arm]["rows"][k]["status"] for k in agg[arm]["rows"]) \
            if agg[arm]["rows"] else {}
        print(f"  {arm}: {dict(c)}")


if __name__ == "__main__":
    main()
