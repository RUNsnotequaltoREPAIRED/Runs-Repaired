# -*- coding: utf-8 -*-
r"""fix_symeig_rerun.py — symeig 规则修正后的确定性重跑（零 LLM）。
问题：R-API-MIG 的 symeig 规则（harness_t._fix_symeig）原先删 upper 不补 UPLO='U'——torch.linalg.eigh
默认读下三角，而源端 torch.symeig 默认读上三角；行为对账里 Rules 6/6、Rules+LLM 6/7 的 content_diff_real
全部是 symeig 件（自由修复臂的 LLM 候选反而写了 UPLO='U'）。
做法：对 B/C 两臂经规则修复的 symeig 件，用修正后的规则重生成候选 → 目标端 2.14 重放 → 按与
harness_t.arm_b / arm_c（规则路径）相同的写法更新记录的度量字段。旧候选与旧记录备份在 a backup directory\。
之后依次跑 posthoc_t.py → recon_behavior_t.py → recon_v2.py → recon_final_tab.py → agg_torch.py。
用法：& .\.venv\Scripts\python.exe -u .\threearm_torch\fix_symeig_rerun.py"""
import os, sys, json, time, shutil

TA = r".\threearm_torch"
sys.path.insert(0, TA)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import harness_t as H

BAK = os.path.join(TA, "a backup directory")


def backup(path):
    if not os.path.exists(path):
        return
    dst = os.path.join(BAK, "cand_" + os.path.basename(os.path.dirname(path)) + "_" + os.path.basename(path))
    if not os.path.exists(dst):
        shutil.copy2(path, dst)


def main():
    results = json.load(open(H.RESULTS, encoding="utf-8"))
    items = {i["id"]: i for i in H.load_items()}
    touched = []
    for key in sorted(results["records"]):
        arm, iid = key.split("|", 1)
        if arm not in ("B", "C") or "symeig" not in iid.lower():
            continue
        rec = results["records"][key]
        item = items.get(iid)
        if not item or rec.get("invalid") or rec.get("api") != item["api"]:
            continue
        if not (rec.get("rules") or rec.get("via") == "rule"):
            continue
        orig = open(item["src"], encoding="utf-8").read()
        # 旧候选备份
        for arm_dir in ("out_b", "out_c"):
            d = os.path.join(TA, arm_dir)
            if os.path.isdir(d):
                for f in os.listdir(d):
                    if f.startswith(iid.replace("|", "_") + "_a") and f.endswith(".py"):
                        backup(os.path.join(d, f))
        rules_all, fixed, status, tail, dst = H.fix_pipeline(item, arm)
        if not rules_all or not dst:
            print("NO RULE / NO CAND:", key)
            continue
        m = H.torch_preserved(orig, fixed, item["api"], err=item["err"])
        common = {"api_ok_strict": m["api_ok_strict"], "api_ok_contract": m["api_ok_contract"],
                  "kwargs_removed": m["kwargs_removed"], "kwargs_added": m["kwargs_added"],
                  "value_changed": m["value_changed"], "args_len": m.get("args_len"),
                  "guarded": m["guarded"], "empty": m["empty"],
                  "preserved_strict": m["strict_pres"], "preserved_contract": m["contract_pres"]}
        old = {k: rec.get(k) for k in ("status", "runs", "preserved_strict", "preserved_contract", "kwargs_added")}
        rec.setdefault("t_start_orig", rec.get("t_start"))
        rec["t_start"] = time.strftime("%H:%M:%S")
        rec["rules"] = rules_all
        rec["_rerun_1214"] = "symeig rule fixed (upper -> UPLO); candidate regenerated and replayed"
        if arm == "B":
            rec.update(common)
            rec.update({"status": "ok" if status == "ok" else "still_invalid", "runs": status == "ok",
                        "fail_tail": tail if status != "ok" else "",
                        "preserved": m["strict_pres"] and status == "ok"})
        else:
            pres = m["contract_pres"] and status == "ok"
            rec.update(common)
            rec.update({"status": "ok" if pres else ("contract_violation" if status == "ok" else "still_invalid"),
                        "runs": status == "ok", "via": "rule", "preserved": pres,
                        "fail_tail": tail if status != "ok" else ""})
        rec["wall_s"] = round(float(rec.get("wall_s") or 0) + 1.0, 1)
        touched.append((key, old, {k: rec.get(k) for k in old}, status))
        print(f"[{key}] replay={status} strict={m['strict_pres']} contract={m['contract_pres']} "
              f"added={m['kwargs_added']} removed={m['kwargs_removed']} (was {old})")
    H.save_json_atomic(H.RESULTS, results)
    print(f"\nupdated records: {len(touched)}  (B: {sum(1 for t in touched if t[0][0] == 'B')}, "
          f"C: {sum(1 for t in touched if t[0][0] == 'C')})")
    # 行为对账里这些键作废，交给 recon_behavior_t.py / recon_v2.py 重算
    for fn in ("recon_behavior_t.json", "recon_behavior_v2.json"):
        p = os.path.join(TA, fn)
        if not os.path.exists(p):
            continue
        d = json.load(open(p, encoding="utf-8"))
        n0 = len(d)
        for key, *_ in touched:
            d.pop(key, None)
        H.save_json_atomic(p, d)
        print(f"{fn}: removed {n0 - len(d)} stale keys")


if __name__ == "__main__":
    main()
