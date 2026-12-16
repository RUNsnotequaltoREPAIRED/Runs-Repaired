# -*- coding: utf-8 -*-
"""GANDALF 语料静态盘点：framework/算子直方图/参数用法/深度/输入形状/ckpt 配对。纯 stdlib。"""
import os, json, sys
from collections import Counter

ROOTS = [r".\tools\gandalf_repo\trials\results"]
OUT = r".\gandalf\gandalf_inventory.json"


def iter_specs():
    """meta/<framework>/*.json（framework 子目录如 tf/torch）。"""
    for root in ROOTS:
        for dirpath, _, files in os.walk(root):
            if os.path.basename(os.path.dirname(dirpath)) == "meta" or os.path.basename(dirpath) == "meta":
                if os.path.basename(dirpath) != "meta":  # meta/<fw>/
                    for f in sorted(files):
                        if f.endswith(".json"):
                            yield os.path.join(dirpath, f)


def main():
    stats = {
        "framework": Counter(), "op": Counter(), "param_keys": Counter(),
        "input_rank": Counter(), "depth": [], "lines": [], "branch_users": 0,
        "consecutive_rnn": 0, "first_op": Counter(), "dirs": Counter(),
    }
    per_model = {}
    ckpt_map = {}
    # ckpt 配对：meta 同级目录里找 tf/ckpt 组
    for root in ROOTS:
        for dirpath, _, files in os.walk(root):
            for f in files:
                if f.endswith(".index"):
                    ckpt_map[os.path.join(dirpath, f[:-6])] = 1
    for path in iter_specs():
        try:
            raw = json.load(open(path, encoding="utf-8"))
            # 真身 = RL transition 记录 {st, st+1, reward, time, type, json: <spec>}
            ttype = raw.get("type", "?")
            stats.setdefault("rec_type", Counter())[ttype] += 1
            spec = raw.get("json", raw)
        except Exception as e:
            per_model[path] = {"err": f"json: {e}"}
            continue
        rel = os.path.relpath(path, ROOTS[0]).replace("\\", "/")
        stats["framework"][spec.get("framework", "?")] += 1
        stats["dirs"]["/".join(rel.split("/")[:2])] += 1
        stats["input_rank"][len(spec.get("input_shape", []))] += 1
        net = spec.get("network", [])
        stats["depth"].append(len(net))
        stats["lines"].append(os.path.getsize(path))
        prev_rnn = False
        rec = {"ops": Counter(), "branch": 0}
        for layer in net:
            n = layer.get("name", "?")
            stats["op"][n] += 1
            rec["ops"][n] += 1
            for k in (layer.get("params") or {}):
                stats["param_keys"][f"{n}.{k}"] += 1
            if "branch_to" in layer or "index" in layer:
                stats["branch_users"] += 1
                rec["branch"] += 1
            is_rnn = n in ("RNN", "GRU", "LSTM", "RNNCell", "GRUCell", "LSTMCell", "BiRNN", "BiGRU", "BiLSTM")
            if is_rnn and prev_rnn:
                stats["consecutive_rnn"] += 1
            prev_rnn = is_rnn
        if net:
            stats["first_op"][net[0].get("name", "?")] += 1
        per_model[rel] = {"ops": dict(rec["ops"]), "n_layers": len(net),
                          "input_shape": spec.get("input_shape"),
                          "framework": spec.get("framework"),
                          "rec_type": ttype,
                          "branch": rec["branch"]}
    depth = stats["depth"]
    lines = stats["lines"]
    summary = {
        "n_specs": len(per_model),
        "n_ckpt_groups": len(ckpt_map),
        "rec_type": dict(stats.get("rec_type", {})),
        "framework": dict(stats["framework"]),
        "dirs": dict(stats["dirs"]),
        "op_histogram": dict(stats["op"].most_common()),
        "first_op": dict(stats["first_op"].most_common()),
        "param_keys": dict(stats["param_keys"].most_common()),
        "input_rank": dict(stats["input_rank"]),
        "depth": {"min": min(depth), "max": max(depth), "avg": round(sum(depth) / len(depth), 1)},
        "branch_users": stats["branch_users"],
        "consecutive_rnn_pairs": stats["consecutive_rnn"],
        "json_bytes": {"min": min(lines), "max": max(lines)},
        "grammar_fail": {k: v for k, v in per_model.items() if "err" in v},
    }
    json.dump({"summary": summary, "per_model": per_model},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1)[:4000])
    print("\nsaved:", OUT)


if __name__ == "__main__":
    main()
