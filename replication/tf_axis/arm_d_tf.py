# -*- coding: utf-8 -*-
r"""D 臂 tf 版（方案二）：已发表三要素的 Keras 域原形态复刻——模板指令/EXAMPLE_CODE
与主实验 arm_d.py 逐字同款（tf 侧目标端同为 TF2.19+K3，栈一致无需变体；
论文口径=同栈直接复用，非 reconstruction 变体）。簇级复用+runs-only 同前。
结果进 threearm_tf_results.json（D| 键），产物 out_d\，簇映射 d_clusters_tf.json。"""
import os, re, sys, json, time

TA = r"threearm_tf"
sys.path.insert(0, TA)
sys.path.insert(0, r"threearm")
import harness_tf as H
from llm import call_llm, strip_code_fence
from arm_d import extract_code, norm_err  # 主实验同款（双头裁剪+错误规范化）

RESULTS = os.path.join(TA, "threearm_tf_results.json")
OUT_D = os.path.join(TA, "out_d")

EXAMPLE_CODE = """from keras.models import Sequential
from keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense

def build_fixed_model(input_shape=(32, 32, 3), num_classes=10):
    model = Sequential()
    model.add(Input(shape=input_shape))
    model.add(Conv2D(32, (3, 3), activation='relu', padding='same'))
    model.add(MaxPooling2D((2, 2)))
    model.add(Conv2D(64, (3, 3), activation='relu', padding='same'))
    model.add(MaxPooling2D((2, 2)))
    model.add(Flatten())
    model.add(Dense(128, activation='relu'))
    model.add(Dense(num_classes, activation='softmax'))
    return model"""

PUBLISHED_TEMPLATE = (
    "The following error indicates a mismatch between the kernel dimensions and the "
    "input shape in the model commonly caused by incorrect use of layers such as Conv3D "
    "or an invalid input shape. Please generate a standard convolutional network as the "
    "fixed version. Return the code in the following format, and do not use backticks: "
    + EXAMPLE_CODE + "\nThe original error message is as follows:\n"
)


def main():
    os.makedirs(OUT_D, exist_ok=True)
    results = json.load(open(RESULTS, encoding="utf-8"))
    results.setdefault("records", {})
    items = H.load_items()

    clusters = {}
    for it in items:
        k = norm_err(it["err"])
        clusters.setdefault(k, []).append(it)
    print(f"items={len(items)} clusters={len(clusters)}", flush=True)
    for k, mem in sorted(clusters.items(), key=lambda kv: -len(kv[1]))[:10]:
        print(f"  [{len(mem):2d}x] {k[:90]}", flush=True)

    gen_path = os.path.join(TA, "d_clusters_tf.json")
    gen = {}
    if os.path.exists(gen_path):
        for k, v in json.load(open(gen_path, encoding="utf-8")).items():
            if v.get("cand_file") and os.path.exists(v["cand_file"]):
                gen[k] = v
        print(f"resumed gen clusters: {len(gen)}", flush=True)
    for k, mem in clusters.items():
        if k in gen:
            continue
        rep_err = mem[0]["err"]
        t0 = time.time()
        try:
            out, usage, model = call_llm("", PUBLISHED_TEMPLATE + rep_err,
                                         max_tokens=8000, timeout=600)
        except Exception as e:
            gen[k] = {"error": str(e)[:200]}
            print(f"  LLM fail: {e}", flush=True)
            continue
        cand = extract_code(out)
        dst = os.path.join(OUT_D, f"cluster_{abs(hash(k)) % 10**8}.py")
        open(dst, "w", encoding="utf-8").write(cand)
        gen[k] = {"cand_file": dst, "llm_s": round(time.time() - t0, 1),
                  "usage": usage, "model": model, "cand_bytes": len(cand)}
        H.save_json_atomic(gen_path, gen)
        print(f"  gen [{k[:60]}] llm_s={gen[k]['llm_s']} bytes={len(cand)}", flush=True)
    H.save_json_atomic(gen_path, gen)

    for k, mem in clusters.items():
        g = gen.get(k, {})
        cand_txt = open(g["cand_file"], encoding="utf-8").read() if g.get("cand_file") else ""
        for it in mem:
            key = f"D|{it['id']}"
            if key in results["records"] and results["records"][key].get("status"):
                continue
            log = {"arm": "D", "api": it["api"], "err_key": k[:100],
                   "cluster_size": len(mem), "t_start": time.strftime("%H:%M:%S")}
            t0 = time.time()
            if not cand_txt.strip():
                log.update({"status": "empty_generation", "runs": None, "preserved": None})
            else:
                w = os.path.join(OUT_D, f"run_{it['id'].replace('|', '_')}.py")
                open(w, "w", encoding="utf-8").write(cand_txt + "\nbuild_fixed_model()\n")
                status, tail, wall = H.replay_219(w)
                orig = open(it["src"], encoding="utf-8").read()
                m = H.preserved_tf(orig, cand_txt, it)
                log.update({"status": "ok" if status == "ok" else "still_invalid",
                            "runs": status == "ok", "replay_s": wall,
                            "api_ok_strict": m["api_ok_strict"],
                            "api_ok_contract": m["api_ok_contract"],
                            "preserved_strict": m["strict_pres"],
                            "preserved_contract": m["contract_pres"],
                            "preserved": m["strict_pres"] and status == "ok",
                            "fail_tail": "" if status == "ok" else tail[-300:]})
            log["wall_s"] = round(time.time() - t0, 1)
            results["records"][key] = log
            H.save_json_atomic(RESULTS, results)
            print(f"[{key}] {log.get('status')} runs={log.get('runs')} "
                  f"pres={log.get('preserved')} ({log['wall_s']}s)", flush=True)
    recs = [r for k, r in results["records"].items() if k.startswith("D|")]
    n = len(recs)
    runs = sum(1 for r in recs if r.get("runs"))
    pres = sum(1 for r in recs if r.get("preserved"))
    print(f"\nD: n={n} runs={runs} ({runs/max(n,1)*100:.0f}%) preserved={pres}", flush=True)


if __name__ == "__main__":
    main()
