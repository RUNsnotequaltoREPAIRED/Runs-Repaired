# -*- coding: utf-8 -*-
r"""Phase B 分层 census 聚合器：phaseA_replay_report.json（Phase A+B 合并 report）
→ 分层 ok/invalid 表 + 签名聚类 + 环境假 invalid（ABORTED:Shutdown）甄别。
跑法：& .\.venv\Scripts\python.exe -u cedar_phaseB_census.py"""
import json, collections

REP = r".\tools\cedar_corpus\phaseA_replay_report.json"
MANB = r".\tools\cedar_corpus\phaseB_manifest.json"
OUT = r".\tools\cedar_corpus\phaseB_census.json"


def cat_of(api):
    for k in ("keras.layers", "math", "nn", "image"):
        if k in api:
            return {"math": "tf.math", "nn": "tf.nn", "image": "tf.image"}.get(k, "keras.layers")
    return "other"


def env_false(sig):
    return "ABORTED" in sig or "Shutdown" in sig


def main():
    rep = json.load(open(REP, encoding="utf-8"))
    manb = json.load(open(MANB, encoding="utf-8"))["gen_done"]
    apis_b = set(manb)
    cat_stat = collections.defaultdict(lambda: {"apis": 0, "gen_fail_apis": 0, "ok": 0,
                                                "invalid": 0, "env_false": 0, "timeout": 0})
    inv_sigs = collections.Counter()
    inv_by_api = {}
    for api, rec in sorted(rep.items()):
        c = cat_of(api)
        if api in apis_b:
            cat_stat[c]["apis"] += 1
        s = rec["summary"]
        for x in rec["scripts"]:
            if x["status"] == "ok":
                cat_stat[c]["ok"] += 1
            elif x["status"] == "timeout":
                cat_stat[c]["timeout"] += 1
            else:
                if env_false(x["sig"]):
                    cat_stat[c]["env_false"] += 1
                else:
                    cat_stat[c]["invalid"] += 1
                    inv_sigs[x["sig"][:130]] += 1
                    inv_by_api.setdefault(api, []).append(x["script"][:16])
    # 生成期全灭 API（在 manifest 但 corpus 无 ok 种子 → report 可能没 key 或 scripts 空）
    rep_keys = set(rep)
    for api in apis_b - rep_keys:
        cat_stat[cat_of(api)]["gen_fail_apis"] += 1
    total = {k: sum(v[k] for v in cat_stat.values()) for k in ("ok", "invalid", "env_false", "timeout")}
    out = {"per_category": dict(cat_stat), "totals": total,
           "invalid_signatures": dict(inv_sigs.most_common()),
           "invalid_by_api": inv_by_api}
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("per-category:")
    for c, v in sorted(cat_stat.items()):
        print(f"  {c:13s} apis={v['apis']:3d} nogen_report={v['gen_fail_apis']:2d} "
              f"ok={v['ok']:4d} invalid={v['invalid']:3d} env_false={v['env_false']:2d} tmo={v['timeout']}")
    print("totals:", total, "| invalid rate (excl env_false):",
          round(100 * total["invalid"] / max(1, total["ok"] + total["invalid"]), 1), "%")
    print("\ntop invalid signatures:")
    for s, n in inv_sigs.most_common(15):
        print(f"  {n:3d}  {s[:110]}")


if __name__ == "__main__":
    main()
