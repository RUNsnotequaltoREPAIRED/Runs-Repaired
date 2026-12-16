# -*- coding: utf-8 -*-
"""GANDALF 差分实验 Phase 1 — K3 端生产脚本（.venv 跑）。
builder 直建 + 权重注入（torch 端导出的 diff_w/*.npz）→ 与 diff_torch_outputs.npz 比对
→ diff_census.json（活差分普查 + kill-gate 判定）。
映射表（pilot 实证，internal notes F5a）：
  Dense: kernel = W[:, hwc_perm].T（perm 由 builder shapes 在 Flatten 处取）；
  Conv2d: transpose(2,3,1,0)；DepthwiseConv2d: reshape(inC,dm,kh,kw)→transpose(2,3,0,1)；
  Conv2dTranspose: transpose(2,3,1,0)→(kh,kw,out,in)（K3 专属坑）；
  BN/LN/PReLU: 直灌；SepConv: depthwise_conv+conv1x1 两层分灌。"""
import os, json, sys, collections
import numpy as np

sys.path.insert(0, r".\gandalf")
import gandalf_k3_builder as G

BASE = r".\tools\gandalf_repo\trials\results"
OUT = r".\gandalf"

WEIGHTED_SPEC = {"Dense", "Conv2d", "DepthwiseConv2d", "SeparableConv2d", "Conv2dTranspose",
                 "BatchNorm2d", "LayerNorm2d", "PReLU", "Embedding"}


def hwc_perm(H, W, C):
    return np.array([c * (H * W) + h * W + w
                     for h in range(H) for w in range(W) for c in range(C)], dtype=np.int64)


def load_queue_npz(path):
    d = np.load(path)
    groups = collections.OrderedDict()
    for k in d.files:
        qi, sub = k.split("__", 1)
        groups.setdefault(qi, {})[sub] = d[k]
    return [(k, v) for k, v in sorted(groups.items(), key=lambda kv: int(kv[0][1:]))]


def inject_k3(model, spec, bshapes, queue):
    """queue = load_queue_npz 结果（有序，逐带权层 pop）。bshapes = build_model 返回的形状链。"""
    from keras import layers as KL
    weighted_layers = [l for l in model.layers if isinstance(
        l, (KL.Conv2D, KL.DepthwiseConv2D, KL.Conv2DTranspose, KL.BatchNormalization,
            KL.LayerNormalization, KL.Dense, KL.PReLU, KL.Embedding))]
    li = 0
    flat3 = list(spec["input_shape"]) if len(spec["input_shape"]) == 3 else None

    def next_layer():
        nonlocal li
        lyr = weighted_layers[li]
        li += 1
        return lyr

    for i, layer in enumerate(spec["network"]):
        name, p = layer["name"], layer.get("params", {})
        if name == "Flatten" and i < len(bshapes) and len(bshapes[i]) == 3:
            flat3 = list(bshapes[i])
        if name not in WEIGHTED_SPEC:
            continue
        # 无参化 LN/BN 不进 pkl——与 torch 端同规则：跳过队列 pop，
        # 但 K3 模型里仍有该层（0 权重），指针同步推进一格保 lockstep
        if (name == "LayerNorm2d" and not p.get("affine", True)) or \
           (name == "BatchNorm2d" and not p.get("affine", True)
                and not p.get("track_running_stats", True)):
            next_layer()
            continue
        _, wt = queue.pop(0)
        if name == "SeparableConv2d":
            dwl, pwl = next_layer(), next_layer()
            cin = p["in_channels"]; dm = p.get("depth_multiplier", 1)
            kh, kw = p["kernel_size"]
            kdw = np.transpose(wt["depthwise_conv.weight"].reshape(cin, dm, kh, kw),
                               (2, 3, 0, 1)).astype("float32")
            ws = [kdw]
            if "depthwise_conv.bias" in wt:
                ws.append(wt["depthwise_conv.bias"].astype("float32"))
            dwl.set_weights(ws)
            kpw = np.transpose(wt["conv1x1.weight"], (2, 3, 1, 0)).astype("float32")
            ws = [kpw]
            if "conv1x1.bias" in wt:
                ws.append(wt["conv1x1.bias"].astype("float32"))
            pwl.set_weights(ws)
        elif name == "Dense":
            lyr = next_layer()
            W = wt["weight"].astype("float32")
            in_f = p.get("in_features") or (bshapes[i][-1] if i < len(bshapes) else W.shape[1])
            if flat3 is not None and int(np.prod(flat3)) == in_f:
                W = W[:, hwc_perm(*flat3)]
                flat3 = None                       # 一次性消费
            ws = [W.T.astype("float32")]
            if "bias" in wt and getattr(lyr, "use_bias", True):
                ws.append(wt["bias"].astype("float32"))
            lyr.set_weights(ws)
        elif name == "Conv2d":
            lyr = next_layer()
            ws = [np.transpose(wt["weight"], (2, 3, 1, 0)).astype("float32")]
            if "bias" in wt and getattr(lyr, "use_bias", True):
                ws.append(wt["bias"].astype("float32"))
            lyr.set_weights(ws)
        elif name == "DepthwiseConv2d":
            lyr = next_layer()
            cin = p["in_channels"]; dm = p.get("depth_multiplier", 1)
            kh, kw = p["kernel_size"]
            wkey = "weight" if "weight" in wt else "depthwise_conv.weight"
            bkey = "bias" if "bias" in wt else ("depthwise_conv.bias" if "depthwise_conv.bias" in wt else None)
            ws = [np.transpose(wt[wkey].reshape(cin, dm, kh, kw), (2, 3, 0, 1)).astype("float32")]
            if bkey is not None and getattr(lyr, "use_bias", True):
                ws.append(wt[bkey].astype("float32"))
            lyr.set_weights(ws)
        elif name == "Conv2dTranspose":
            lyr = next_layer()
            ws = [np.transpose(wt["weight"], (2, 3, 1, 0)).astype("float32")]  # (kh,kw,out,in)
            if "bias" in wt and getattr(lyr, "use_bias", True):
                ws.append(wt["bias"].astype("float32"))
            lyr.set_weights(ws)
        elif name == "BatchNorm2d":
            lyr = next_layer()
            affine = p.get("affine", True)
            ws = []
            if affine and "weight" in wt:
                ws += [wt["weight"].astype("float32"), wt["bias"].astype("float32")]
            if "running_mean" in wt:
                ws += [wt["running_mean"].astype("float32"), wt["running_var"].astype("float32")]
            lyr.set_weights(ws)
        elif name == "LayerNorm2d":
            lyr = next_layer()
            if "weight" in wt:
                w = wt["weight"].astype("float32")
                b = wt["bias"].astype("float32")
                if w.ndim == 3:      # GANDALF 全非批维 LN：(C,H,W)→(H,W,C) 对齐 K3 输入形
                    w = np.transpose(w, (1, 2, 0))
                    b = np.transpose(b, (1, 2, 0))
                lyr.set_weights([w, b])
        elif name == "PReLU":
            lyr = next_layer()
            exp = tuple(lyr.weights[0].shape)
            lyr.set_weights([wt["weight"].astype("float32").reshape(exp)])
    if queue:
        raise ValueError(f"queue 未用尽 {len(queue)}")
    if li != len(weighted_layers):
        raise ValueError(f"K3 带权层未灌完 {li}/{len(weighted_layers)}")


def build_with_ln(spec):
    """affine-true LayerNorm2d ⇒ 临时把 builder 的 LN 构造改为 axis=(1,2,3)（全非批维，
    GANDALF 原生语义；pkl 权重 (C,H,W) 实证）。builder 文件本体不动，构建后恢复。"""
    import keras
    has_affine_ln = any(L["name"] == "LayerNorm2d" and L.get("params", {}).get("affine", True)
                        for L in spec["network"])
    if not has_affine_ln:
        return G.build_model(spec)
    orig = keras.layers.LayerNormalization

    def _ln(**kw):
        return orig(axis=(1, 2, 3), **{k: v for k, v in kw.items() if k != "momentum"})
    import gandalf_k3_builder as GB
    GB.layers.LayerNormalization = _ln
    try:
        return G.build_model(spec)
    finally:
        GB.layers.LayerNormalization = orig


def main():
    torch_out = np.load(os.path.join(OUT, "diff_torch_outputs.npz"))
    terr = json.load(open(os.path.join(OUT, "diff_torch_errors.json"), encoding="utf-8"))
    results, errors = {}, {}
    keys = sorted(set(torch_out.files) | set(terr.get("errors", {})))
    for key in keys:
        if key not in torch_out.files:
            errors[key] = "torch_side_failed: " + terr["errors"].get(key, "?")[:80]
            continue
        fam, n = key.split("/")
        spec = json.load(open(os.path.join(BASE, fam, "meta", "tf", n + ".json"),
                              encoding="utf-8"))
        wnpz = os.path.join(OUT, "diff_w", key.replace("/", "__") + ".npz")
        try:
            model, bshapes = build_with_ln(spec["json"])
            queue = load_queue_npz(wnpz)
            inject_k3(model, spec["json"], bshapes, queue)
            rng = np.random.RandomState(0)
            x = rng.standard_normal((1,) + tuple(spec["json"]["input_shape"])).astype("float32")
            y = np.asarray(model(x, training=False), dtype="float32")
            y_t = torch_out[key]
            if y.shape != y_t.shape:
                errors[key] = f"shape mismatch k3{list(y.shape)} vs t{list(y_t.shape)}"
                continue
            d = float(np.abs(y - y_t).max()) if y.size else 0.0
            nf_k3 = bool(np.isnan(y).any() or np.isinf(y).any())
            nf_t = bool(np.isnan(y_t).any() or np.isinf(y_t).any())
            results[key] = {"maxdiff": d, "nonfinite_k3": nf_k3, "nonfinite_t": nf_t,
                            "both_nonfinite": nf_k3 and nf_t,
                            "one_nonfinite": (nf_k3 or nf_t) and not (nf_k3 and nf_t),
                            "rec_type": spec.get("type")}
        except Exception as e:
            errors[key] = f"{type(e).__name__}: {str(e)[:140]}"
        if (len(results) + len(errors)) % 100 == 0:
            print(f"{len(results)+len(errors)} done, {len(errors)} err", flush=True)

    # ---- 汇总 + kill-gate（检出=有限值差≥1e-5 或单端 NaN/Inf；双端 NaN=一致退化不计检出） ----
    def is_det(v):
        if v["one_nonfinite"]:
            return True
        if v["both_nonfinite"]:
            return False
        return v["maxdiff"] >= 1e-5
    det_strict = {k: v for k, v in results.items() if is_det(v)}
    det_loose = {k: v for k, v in results.items()
                 if v["one_nonfinite"] or (not v["both_nonfinite"] and v["maxdiff"] >= 1e-3)}
    by_rec = collections.Counter()
    for k, v in det_strict.items():
        by_rec[v["rec_type"]] += 1
    summary = {
        "n_pairs_total": len(keys), "k3_ok": len(results), "errors": len(errors),
        "consistent_lt_1e-5": len(results) - len(det_strict),
        "both_nonfinite_degenerate": sum(1 for v in results.values() if v["both_nonfinite"]),
        "live_detection_strict": len(det_strict),
        "live_detection_loose_1e-3": len(det_loose),
        "detection_by_rec_type": dict(by_rec),
        "kill_gate_ge_10": len(det_strict) >= 10,
        "top_detections": sorted(((v["maxdiff"], k) for k, v in results.items()),
                                 reverse=True)[:15],
        "error_types": dict(collections.Counter(e.split(":")[0] for e in errors.values())),
    }
    json.dump({"summary": summary, "results": results, "errors": errors},
              open(os.path.join(OUT, "diff_census.json"), "w", encoding="utf-8"))
    print(json.dumps(summary, indent=1, ensure_ascii=False)[:2000])


if __name__ == "__main__":
    main()
