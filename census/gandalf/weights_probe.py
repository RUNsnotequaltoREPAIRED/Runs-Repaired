# -*- coding: utf-8 -*-
"""GANDALF weights 盘点：ckpt 组×spec 配对率 + 变量名普查（tf.train.load_checkpoint 只读 index，快）。"""
import os, json, sys
from collections import Counter

sys.path.insert(0, r".")
ROOT = r".\tools\gandalf_repo\trials\results"
OUT = r".\gandalf\gandalf_weights_inventory.json"

def main():
    import tensorflow as tf
    pairs = {}   # rel spec key -> ckpt prefix path or None
    var_kinds = Counter()
    read_ok = read_fail = 0
    n_groups = 0
    for hist in sorted(os.listdir(ROOT)):
        wroot = os.path.join(ROOT, hist, "weights", "tf")
        if not os.path.isdir(wroot):
            continue
        for sid in sorted(os.listdir(wroot)):
            sdir = os.path.join(wroot, sid)
            idx = [f for f in os.listdir(sdir) if f.endswith(".index")]
            if not idx:
                continue
            n_groups += 1
            prefix = os.path.join(sdir, idx[0][:-6])
            key = f"{hist}/meta/tf/{sid}.json"
            pairs[key] = prefix
    # 抽 40 个读变量名普查（全读也快但省时间）
    import random
    random.seed(1)
    sample = random.sample(list(pairs.values()), min(40, len(pairs)))
    var_total = 0
    for prefix in sample:
        try:
            ck = tf.train.load_checkpoint(prefix)
            vs = ck.get_variable_to_shape_map()
            read_ok += 1
            var_total += len(vs)
            for name in vs:
                # 变量名归类：layer 类型词
                var_kinds[name.split("/")[0].split("_")[0]] += 1
        except Exception as e:
            read_fail += 1
            print("FAIL", prefix, str(e)[:100])
    specs = [p for p in pairs]
    n_meta = sum(1 for k in specs if os.path.exists(os.path.join(ROOT, k.replace("/", "\\"))))
    summary = {
        "n_ckpt_groups": n_groups,
        "paired_with_meta_tf": n_specs if (n_specs := len(pairs)) else 0,
        "sample_read": {"ok": read_ok, "fail": read_fail, "avg_vars": round(var_total / max(read_ok, 1), 1)},
        "var_firstword_hist": dict(var_kinds.most_common(20)),
    }
    json.dump({"summary": summary, "pairs": pairs}, open(OUT, "w", encoding="utf-8"), indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
