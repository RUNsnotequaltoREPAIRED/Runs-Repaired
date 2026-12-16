# -*- coding: utf-8 -*-
r"""A-E6a: Muffin 官方管线（stock）逐模型盘点 —— 源端有效性只看官方自己的日志与产物。

输入（只读）: tools\Muffin\data\<ds>_output\<id>\
    logs\generation.log / logs\detection.log   官方管线日志（[ERROR] 头 + traceback）
    models\model.json / models\<backend>.h5     官方管线自己序列化的模型
    dataset\inputs.npz / ground_truths.npz      官方测试输入
    layer_outputs\<backend>\*.npy               官方逐层输出（detection 阶段产物）
产出: audit\out\a6_muffin_stock_inventory.json / .md
不涉及任何转换器，也不依赖任何未发表工具。
"""
import json, os, re, glob
from collections import Counter, defaultdict

DATA = r"tools\Muffin\data"
DATASETS = ["cifar10", "mnist", "fashion_mnist", "imagenet", "sinewave", "price"]
BACKENDS = ["tensorflow", "theano", "cntk"]
OUT_DIR = r"audit\out"
os.makedirs(OUT_DIR, exist_ok=True)

HDR = re.compile(r"^\[ERROR\] (Fail when generating model with|Crash when training model with) (\w+)", re.M)


def errors(logpath):
    if not os.path.exists(logpath):
        return None
    return sorted({(m.group(1).split()[0], m.group(2)) for m in HDR.finditer(open(logpath, encoding="utf-8", errors="replace").read())})


rows = []
for ds in DATASETS:
    for d in sorted(glob.glob(os.path.join(DATA, "%s_output" % ds, "*"))):
        if not os.path.isdir(d):
            continue
        m = os.path.join(d, "models")
        r = {
            "ds": ds, "id": os.path.basename(d), "dir": d,
            "model_json": os.path.exists(os.path.join(m, "model.json")),
            "h5": {b: os.path.exists(os.path.join(m, "%s.h5" % b)) for b in BACKENDS},
            "inputs": os.path.exists(os.path.join(d, "dataset", "inputs.npz")),
            "gt": os.path.exists(os.path.join(d, "dataset", "ground_truths.npz")),
            "n_layer_out": {b: len(glob.glob(os.path.join(d, "layer_outputs", b, "*.npy"))) for b in BACKENDS},
            "gen_err": errors(os.path.join(d, "logs", "generation.log")),
            "det_err": errors(os.path.join(d, "logs", "detection.log")),
        }
        r["tf_err"] = sorted(set((r["gen_err"] or []) + (r["det_err"] or [])))
        r["tf_err"] = [e for e in r["tf_err"] if e[1] == "tensorflow"]
        # 源端有效 = 官方 tensorflow 后端两个阶段都无 [ERROR]，且官方产物（h5 / 逐层输出）确实落盘
        r["src_ok"] = (not r["tf_err"]) and r["h5"]["tensorflow"] and r["n_layer_out"]["tensorflow"] > 0
        rows.append(r)

n = len(rows)
src_ok = [r for r in rows if r["src_ok"]]
with_input = [r for r in src_ok if r["inputs"]]


def tally(rs, key):
    return dict(Counter(key(r) for r in rs))


summary = {
    "n_dirs": n,
    "n_model_json": sum(r["model_json"] for r in rows),
    "n_tf_h5": sum(r["h5"]["tensorflow"] for r in rows),
    "n_theano_h5": sum(r["h5"]["theano"] for r in rows),
    "n_cntk_h5": sum(r["h5"]["cntk"] for r in rows),
    "n_inputs": sum(r["inputs"] for r in rows),
    "src_ok": len(src_ok),
    "src_ok_with_inputs": len(with_input),
    "src_fail_kinds": dict(Counter("%s@%s" % (k, p) for r in rows for (k, b) in (r["tf_err"] or []) if b == "tensorflow"
                             for p in (["gen"] if (k, b) in (r["gen_err"] or []) else []) + (["det"] if (k, b) in (r["det_err"] or []) else []))),
    "per_ds": {},
    "backends_any_error": {b: sum(any(e[1] == b for e in (r["gen_err"] or []) + (r["det_err"] or [])) for r in rows) for b in BACKENDS},
}
for ds in DATASETS:
    rs = [r for r in rows if r["ds"] == ds]
    ok = [r for r in rs if r["src_ok"]]
    summary["per_ds"][ds] = {"n": len(rs), "tf_h5": sum(r["h5"]["tensorflow"] for r in rs), "src_ok": len(ok),
                             "src_ok_with_inputs": sum(r["inputs"] for r in ok)}

json.dump({"summary": summary, "rows": rows},
          open(os.path.join(OUT_DIR, "a6_muffin_stock_inventory.json"), "w", encoding="utf-8"), indent=1)

L = ["| dataset | dirs | official tf h5 | source-valid (tf, both phases clean) | ... of which with inputs.npz |",
     "|---|---|---|---|---|"]
for ds in DATASETS:
    s = summary["per_ds"][ds]
    L.append("| %s | %d | %d | %d | %d |" % (ds, s["n"], s["tf_h5"], s["src_ok"], s["src_ok_with_inputs"]))
L.append("| **all** | **%d** | **%d** | **%d** | **%d** |" % (n, summary["n_tf_h5"], summary["src_ok"], summary["src_ok_with_inputs"]))
open(os.path.join(OUT_DIR, "a6_muffin_stock_inventory.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")

print(json.dumps(summary, indent=1))
print("\n".join(L))
