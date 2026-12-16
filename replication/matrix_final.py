# -*- coding: utf-8 -*-
r"""模型×预算终版矩阵（A 臂全量 331，1014）：
the published baseline runs / 空响应 / 守卫跳过 / 净真跑通 / 净真保意图（live 判据剔除空响应与守卫件）。
守卫跳过=try_except/hasattr_if/getattr_if/none_check（调用名在 AST 但条件跳过执行——
假成功④，骗过 runs 与（干净形态时）kwargs 级保意图）。"""
import json, os, re
from collections import Counter

TA = r".\threearm"


def guarded(txt):
    if re.search(r"\btry\s*:", txt) and re.search(r"\bexcept", txt):
        return "try_except"
    if re.search(r"\bif\s+(not\s+)?hasattr\s*\(", txt):
        return "hasattr_if"
    if re.search(r"\bif\s+(not\s+)?getattr\s*\(", txt):
        return "getattr_if"
    if re.search(r"\bif\s+[A-Za-z_.]+\s+(is not None|is None)\s*:", txt):
        return "none_check"
    return None


def is_guarded_file(f):
    return guarded(open(f, encoding="utf-8").read())


def row(nm, data, outdir, n_total=331, att_fmt="{stem}_a{au}.py", pres_key=None):
    runs = zero = guard = 0
    net_runs = net_pres = 0
    gk = Counter()
    for iid, v in data.items():
        if not v.get("runs"):
            continue
        au = v.get("attempts_used") or 1
        stem = iid.replace("|", "_")
        f = os.path.join(TA, outdir, att_fmt.format(stem=stem, au=au))
        if not os.path.exists(f):
            continue
        runs += 1
        g = guarded(open(f, encoding="utf-8").read())
        if os.path.getsize(f) == 0:
            zero += 1
        elif g:
            guard += 1
            gk[g] += 1
        else:
            net_runs += 1
            pres = v.get("preserved_live", v.get("preserved"))
            if pres:
                net_pres += 1
    print(f"{nm:<22} runsΔ={runs}({runs/n_total*100:.0f}%) 空响应={zero}({zero/n_total*100:.0f}%) "
          f"守卫={guard}({guard/n_total*100:.0f}%){dict(gk) if gk else ''} "
          f"净真跑通={net_runs}({net_runs/n_total*100:.0f}%) 净真保意图={net_pres}({net_pres/n_total*100:.0f}%)")
    return {"runs_delta": runs, "empty": zero, "guard": guard, "guard_forms": dict(gk),
            "net_runs": net_runs, "net_pres": net_pres, "n": n_total}


def main():
    live = json.load(open(os.path.join(TA, "threearm_results.json"), encoding="utf-8"))["records"]
    a_main = {k[2:]: v for k, v in live.items() if k.startswith("A|cedar")}
    am2 = json.load(open(os.path.join(TA, "am2_rerun.json"), encoding="utf-8"))
    ads = json.load(open(os.path.join(TA, "ads_rerun.json"), encoding="utf-8"))
    a8k = json.load(open(os.path.join(TA, "a8k_rerun.json"), encoding="utf-8"))

    out = {}
    print("===== A 臂 模型×预算 终版矩阵（N=331 真跨版本）=====")
    out["GLM-5.3x1500(主)"] = row("GLM-5.3 x1500 (主)", a_main, "out_a")
    out["GLM-4.6x1500"] = row("GLM-4.6 x1500", am2, "out_am2")
    out["flash x1500"] = row("flash x1500", ads, "out_ads")
    # a8k：98 件子集（空响应件重跑），单 attempt 文件名无 _a 后缀；字段直平
    runs = zero = guard = net_r = net_p = 0
    gk = Counter()
    for iid, v in a8k.items():
        if not v.get("runs"):
            continue
        f = os.path.join(TA, "out_a8k", iid.replace("|", "_") + ".py")
        if not os.path.exists(f):
            continue
        runs += 1
        g = guarded(open(f, encoding="utf-8").read())
        if os.path.getsize(f) == 0:
            zero += 1
        elif g:
            guard += 1
            gk[g] += 1
        else:
            net_r += 1
            if v.get("preserved_live"):
                net_p += 1
    n8 = len(a8k)
    print(f"{'GLM-5.3 x8000 (98件)':<22} runsΔ={runs}({runs/n8*100:.0f}%) 空响应={zero}({zero/n8*100:.0f}%) "
          f"守卫={guard}({guard/n8*100:.0f}%){dict(gk)} 净真跑通={net_r}({net_r/n8*100:.0f}%) "
          f"净真保意图={net_p}({net_p/n8*100:.0f}%)")
    out["GLM-5.3x8000(98)"] = {"runs_delta": runs, "empty": zero, "guard": guard,
                               "guard_forms": dict(gk), "net_runs": net_r, "net_pres": net_p, "n": n8}
    json.dump(out, open(os.path.join(TA, "matrix_final.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nsaved: .\\threearm\\matrix_final.json")


if __name__ == "__main__":
    main()
