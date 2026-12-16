# -*- coding: utf-8 -*-
"""GANDALF Phase 2 聚合（任意 venv）→ retention_report.json。
检出保留率：迁移改写（保图）vs 标准模板替换（D 风格，全部 45 对共享同一替换测试）。
激活保留率：带权参数质量保留 + 算子名 Jaccard + (op,params) 精确匹配率。"""
import os, json, sys, collections
import numpy as np

sys.path.insert(0, r".\gandalf")
from gandalf_migrate import migrate_spec

OUT = r".\gandalf"
BASE = r".\tools\gandalf_repo\trials\results"


def detection(y_a, y_b):
    if y_a.shape != y_b.shape:
        return True, float("inf")
    nf_a = bool(np.isnan(y_a).any() or np.isinf(y_a).any())
    nf_b = bool(np.isnan(y_b).any() or np.isinf(y_b).any())
    if nf_a != nf_b:
        return True, float("nan")
    if nf_a and nf_b:
        return False, float("nan")       # 双端 NaN=一致退化
    d = float(np.abs(y_a - y_b).max()) if y_a.size else 0.0
    return d >= 1e-5, d


def op_multiset(spec):
    return collections.Counter((L["name"], json.dumps(L.get("params", {}), sort_keys=True))
                               for L in spec["network"])


def opname_multiset(spec):
    return collections.Counter(L["name"] for L in spec["network"])


def main():
    cen = json.load(open(os.path.join(OUT, "diff_census.json"), encoding="utf-8"))
    det = sorted(k for k, v in cen["results"].items()
                 if v["one_nonfinite"] or (not v["both_nonfinite"] and v["maxdiff"] >= 1e-5))
    k3 = np.load(os.path.join(OUT, "retention_k3_out.npz"))
    tw = np.load(os.path.join(OUT, "retention_torch_out.npz"))

    # std-CNN（D 风格）：一个共享测试
    std_det, std_diff = detection(k3["stdcnn"], tw["stdcnn"])

    rows, agg = [], {"migrated_retained": 0, "migrated_lost": 0,
                     "stdcnn_retained": 0, "stdcnn_lost": 0}
    ex_ret_mig, ex_ret_std, jac_mig, jac_std, pm_mig = [], [], [], [], []
    STD_OPS = ["Conv2D", "MaxPooling2D", "Conv2D", "MaxPooling2D", "Flatten", "Dense", "Dense"]
    for key in det:
        fam, n = key.split("/")
        spec = json.load(open(os.path.join(BASE, fam, "meta", "tf", n + ".json"), encoding="utf-8"))["json"]
        mig = migrate_spec(spec)
        mk = k3[f"mig__{key}"]; mt = tw[f"mig__{key}"]
        d_mig, diff_mig = detection(mk, mt)
        d_std = std_det    # 同一替换测试，全部对共享
        agg["migrated_retained" if d_mig else "migrated_lost"] += 1
        agg["stdcnn_retained" if d_std else "stdcnn_lost"] += 1
        rows.append({"key": key, "orig_maxdiff": cen["results"][key]["maxdiff"],
                     "migrated_diff": diff_mig, "migrated_detects": bool(d_mig),
                     "stdcnn_detects": bool(d_std)})
        # ---- 激活保留率 ----
        om, mm = opname_multiset(spec), opname_multiset(mig)
        inter = sum((om & mm).values()); union = sum((om | mm).values())
        jac_mig.append(inter / union)
        os_ = collections.Counter(STD_OPS)
        inter2 = sum((om & os_).values()); union2 = sum((om | os_).values())
        jac_std.append(inter2 / union2)
        omm, mmm = op_multiset(spec), op_multiset(mig)
        exact = sum((omm & mmm).values()) / max(sum(omm.values()), 1)
        pm_mig.append(exact)
    # 带权参数质量：迁移=全部原权重在用（注入同 queue）；stdcnn=0
    report = {
        "n_detections": len(det),
        "stdcnn_cross_stack_consistent": not std_det,
        "stdcnn_cross_stack_maxdiff": None if std_det is False and np.isnan(std_diff) else std_diff,
        "retention": {
            "migrated(preserving)": {"retained": agg["migrated_retained"],
                                     "lost": agg["migrated_lost"],
                                     "rate": agg["migrated_retained"] / len(det)},
            "stdcnn(replacement)": {"retained": agg["stdcnn_retained"],
                                    "lost": agg["stdcnn_lost"],
                                    "rate": agg["stdcnn_retained"] / len(det)},
        },
        "distinct_tests_after_replacement": 1,
        "exercise_retention": {
            "opname_jaccard_migrated": float(np.mean(jac_mig)),
            "opname_jaccard_stdcnn": float(np.mean(jac_std)),
            "opparam_exact_migrated": float(np.mean(pm_mig)),
            "weighted_param_mass_migrated": 1.0,
            "weighted_param_mass_stdcnn": 0.0,
        },
        "rows": rows,
    }
    json.dump(report, open(os.path.join(OUT, "retention_report.json"), "w", encoding="utf-8"))
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
