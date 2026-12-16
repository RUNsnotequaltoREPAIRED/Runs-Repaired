# -*- coding: utf-8 -*-
r"""A-E6c: Muffin 干净差分普查聚合（官方 stock 口径）。

输入（只读）:
    audit\out\a6_muffin_stock_inventory.json   290 个模型目录的官方日志/产物盘点（a6a）
    audit\out\a6b_muffin_stock_replay.json     232 个官方 h5 在 Keras 3.9 的回放（a6b）
产出:
    audit\out\a6c_muffin_census.json / .md
口径（与论文 1 定义 1 对齐）:
    源端有效 = 官方 tensorflow 后端 generation + detection 两阶段日志无 [ERROR]，且官方 h5 与逐层输出落盘
    表观 invalid = 官方 h5 在目标环境执行链抛异常
    跨版本 invalid = 源端有效 且 目标失败，且不属于 (a) 缺外部输入 / (b) 资源耗尽 / (c) 损坏产物
"""
import json
import os
import re
from collections import Counter, defaultdict

import h5py

OUT_DIR = r"audit\out"
inv = json.load(open(os.path.join(OUT_DIR, "a6_muffin_stock_inventory.json"), encoding="utf-8"))["rows"]
rep = {e["dir"]: e for e in json.load(open(os.path.join(OUT_DIR, "a6b_muffin_stock_replay.json"), encoding="utf-8"))["entries"]}

REMOVED = {"LocallyConnected1D", "LocallyConnected2D", "ThresholdedReLU"}
WRAPERS = {"TimeDistributed", "Bidirectional"}

RESOURCE = {"ResourceExhaustedError", "ResourceExhausted", "MemoryError", "OOM"}
UNKNOWN = re.compile(r"Unknown layer: '(\w+)'")
LOCATE = re.compile(r"Could not locate class '(\w+)'")
NUM = re.compile(r"\d+(\.\d+)?")


def norm(s):
    s = re.sub(r"[A-Za-z]:[\\/][^\s'\"]+", "<path>", s or "")
    s = NUM.sub("N", s)
    return s[:140]


def mechanism(e):
    r"""按"目标端成败的决定因素"归因（a6c 定稿口径）。

    232 个官方 h5 的成败被两个结构因素 100% 决定（11-24 实测，无一例外）：
      (1) 模型是否含 Keras 3 从公开 API 删除的层类：LocallyConnected1D / LocallyConnected2D / ThresholdedReLU
          （keras.layers.LocallyConnected2D 等在 Keras 3.9 报 AttributeError）
      (2) 模型是否含包装层 TimeDistributed / Bidirectional：Keras 3 的 Wrapper.from_config 反序列化内层子层时
          不走旧式名字表（keras\src\layers\core\wrapper.py 第 42–47 行），Keras 2 存的裸类名解析失败
    报错文本不能直接当归因：包装层模型的报错点名的是内层子层（如 'Permute'），不是真凶。
    """
    if e.get("state") == "ok":
        return ("ok", None, "ok")
    if e.get("stage") == "inputs":
        return ("(a) missing inputs", None, "no inputs.npz")
    if e.get("state") in ("killed", "worker_died") or e.get("root_exc") in RESOURCE:
        return ("(b) resource", None, e.get("root_exc") or e.get("state"))
    has_r, has_w = bool(set(e["classes"]) & REMOVED), bool(set(e["classes"]) & WRAPERS)
    if has_r and has_w:
        return ("removed layer class + wrapper", None, "both")
    if has_r:
        m = UNKNOWN.search(e.get("msg") or "")
        return ("removed layer class", m.group(1) if m else None,
                "Unknown layer: %s" % m.group(1) if m else "Unknown layer: ?")
    if has_w:
        return ("wrapper-nested legacy config", "+".join(sorted(set(e["classes"]) & WRAPERS)), "wrapper: %s" % "+".join(sorted(set(e["classes"]) & WRAPERS)))
    return ("unexplained", None, norm((e.get("root_exc") or "") + ": " + (e.get("root_msg") or "")))


def h5_classes(path):
    """官方 h5 的 model_config 里的层类清单（h5py 只读，不占 TF）。"""
    with h5py.File(path, "r") as f:
        mc = f.attrs["model_config"]
    mc = json.loads(mc.decode("utf-8") if isinstance(mc, bytes) else mc)
    return [l["class_name"] for l in mc["config"]["layers"]]


def src_fail_kind(r):
    ks = set(k for k, b in (r["tf_err"] or []))
    if "Fail" in ks:
        return "generation failure"
    if "Crash" in ks:
        return "detection-phase training crash"
    return "incomplete stock artifacts"


for e in rep.values():
    e["classes"] = h5_classes(os.path.join(e["dir"], "models", "tensorflow.h5"))


# ---------- 290 的划分 ----------
part = Counter()
for r in inv:
    if not r["h5"]["tensorflow"]:
        part["no stock h5 (generation failure)"] += 1
    elif r["src_ok"]:
        part["source-valid"] += 1
    else:
        part["stock h5 but source-side " + src_fail_kind(r)] += 1

# ---------- 源端有效集的目标端结果 ----------
sv = [r for r in inv if r["src_ok"]]
tgt = Counter()
per_ds = defaultdict(lambda: Counter())
mech = Counter()          # 小类
mech_big = Counter()      # 大类
removed_layer_models = Counter()
detail = []
for r in sv:
    e = rep.get(r["dir"])
    big, layer, key = mechanism(e)
    tgt[e["state"] if e["state"] != "target_fail" else "target_fail@" + e["stage"]] += 1
    mech_big[big] += 1
    mech[key] += 1
    if layer:
        removed_layer_models[layer] += 1
    per_ds[r["ds"]]["n"] += 1
    if big not in ("ok", "(a) missing inputs", "(b) resource"):
        per_ds[r["ds"]]["xver"] += 1
    detail.append({"ds": r["ds"], "id": r["id"], "big": big, "layer": layer, "key": key,
                   "root_exc": e.get("root_exc"), "root_msg": e.get("root_msg"), "n_layers": e.get("n_layers")})

# 非源端有效但有 h5 的 53 个：目标端结果（算"表观"用）
nsv = [r for r in inv if r["h5"]["tensorflow"] and not r["src_ok"]]
tgt_nsv = Counter()
for r in nsv:
    e = rep.get(r["dir"])
    tgt_nsv[e["state"] if e["state"] != "target_fail" else "target_fail@" + e["stage"]] += 1

xver = sum(v for k, v in mech_big.items() if k not in ("ok", "(a) missing inputs", "(b) resource"))
apparent_all = sum(1 for r in inv if r["h5"]["tensorflow"]
                   and rep[r["dir"]]["state"] == "target_fail" and rep[r["dir"]]["stage"] != "inputs")

doc = {
    "universe_290": dict(part),
    "source_valid": len(sv),
    "target_outcome_of_source_valid": dict(tgt),
    "cross_version_invalid": xver,
    "cross_version_rate": round(100 * xver / len(sv), 1),
    "target_outcome_of_53_source_side_failures": dict(tgt_nsv),
    "apparent_target_failures_among_232_h5": apparent_all,
    "mechanism_big": dict(mech_big.most_common()),
    "mechanism_fine": mech.most_common(40),
    "per_dataset": {ds: dict(c) for ds, c in per_ds.items()},
    "detail": detail,
}
json.dump(doc, open(os.path.join(OUT_DIR, "a6c_muffin_census.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

L = ["| group | models |", "|---|---|"]
for k, v in part.most_common():
    L.append("| %s | %d |" % (k, v))
L += ["", "| target outcome of the %d source-valid | models |" % len(sv), "|---|---|"]
for k, v in tgt.most_common():
    L.append("| %s | %d |" % (k, v))
L += ["", "| dataset | source-valid | cross-version invalid |", "|---|---|---|"]
for ds, c in per_ds.items():
    L.append("| %s | %d | %d |" % (ds, c["n"], c["xver"]))
L.append("| **all** | **%d** | **%d (%.1f%%)** |" % (len(sv), xver, 100 * xver / len(sv)))
L += ["", "| mechanism (coarse) | models |", "|---|---|"]
for k, v in mech_big.most_common():
    L.append("| %s | %d |" % (k, v))
L += ["", "| mechanism (fine, top 25) | models |", "|---|---|"]
for k, v in mech.most_common(25):
    L.append("| `%s` | %d |" % (k.replace("|", "\\|"), v))
open(os.path.join(OUT_DIR, "a6c_muffin_census.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")

print("\n".join(L))
print("\ntarget outcome of the 53 source-side failures:", dict(tgt_nsv))
print("apparent target failures among 232 h5:", apparent_all)
