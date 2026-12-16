# -*- coding: utf-8 -*-
"""v2 归类后处理：real_diff 里的 grad 前置族（None→tensor）单列；
产出终版行为等价四层口径表 recon_behavior_final.json。"""
import json, collections

TA = r".\threearm_torch"
recon = json.load(open(TA + r"\recon_behavior_t.json", encoding="utf-8"))
v2 = json.load(open(TA + r"\recon_behavior_v2.json", encoding="utf-8"))
base = json.load(open(TA + r"\recon_orig_base.json", encoding="utf-8"))

final = {}
for key, v in recon.items():
    ver = v.get("verdict")
    if ver in ("struct_diff", "content_diff"):
        ver = v2.get(key, {}).get("v2", "?")
    iid = key.split("|", 1)[1]
    # grad 前置族修正（限 ABC 臂：D 臂模板换测试不按 API 归）：原输出全 None 行
    # + clip_grad API → precondition（值不可比但前置合法）
    if "clip_grad" in iid.lower() and not key.startswith("D|"):
        o = base.get(iid, {}).get("out", "")
        if ver in ("real_diff", "content_diff_real", "no_output") or \
           (not o.strip().replace("None", "").strip()):
            ver = "grad_precondition"
    final[key] = {"verdict": ver}
json.dump(final, open(TA + r"\recon_behavior_final.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)

GROUPS = {
    "strict_num": ("exact", "numeric_close", "numeric_close_norm", "form_equivalent"),
    "official_migration_form": ("linalg_partial_num", "linalg_multiset_eq"),
    "precondition": ("grad_precondition",),
    "real_diff": ("content_diff_real",),
    "no_behavior": ("no_output", "both_empty", "orig_no_output"),
}
print(f"{'arm':4s} {'n':>3s} {'strict_num':>10s} {'mig_form':>8s} {'precond':>8s} "
      f"{'real_diff':>9s} {'no_behav':>8s}")
for arm in ["A", "B", "C", "D"]:
    c = collections.Counter(final[k]["verdict"] for k in final if k.startswith(arm + "|"))
    n = sum(c.values())
    g = {gn: sum(c.get(x, 0) for x in xs) for gn, xs in GROUPS.items()}
    print(f"{arm:4s} {n:>3d} {g['strict_num']:>7d}({g['strict_num']/n*100:.0f}%) "
          f"{g['official_migration_form']:>4d}({g['official_migration_form']/n*100:.0f}%) "
          f"{g['precondition']:>4d}  {g['real_diff']:>5d}  {g['no_behavior']:>5d}")
