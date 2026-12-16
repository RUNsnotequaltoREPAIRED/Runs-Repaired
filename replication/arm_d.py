# -*- coding: utf-8 -*-
r"""D 臂（已发表描述复刻版，1013 拍板"只用已发表的东西"）：
复刻短文（Fu et al., FSE-C'25, DOI 10.1145/3696630.3728616）已发表的三要素——
①模板指令原文（"generate a standard convolutional network as the fixed version"）
②簇级复用（"share the same error message"→一修全簇）
③runs-only 口径（"enabling execution"）
EXAMPLE CODE 在 3 页版是占位符 → 填规范小 CNN（documented reconstruction，如实披露）。
系统提示词未发表 → 留空。预算未发表 → 8000（本机已验证模型能出正文的档，分离预算 artifact）。
结果进 threearm_results.json（D| 前缀），产物 threearm\out_d\。"""
import os, re, sys, json, time

TA = r"threearm"
sys.path.insert(0, TA)
import harness as H
from llm import call_llm, strip_code_fence

RESULTS = os.path.join(TA, "threearm_results.json")
OUT_D = os.path.join(TA, "out_d")

# ---- 已发表模板（短文 §3.1 逐字；EXAMPLE_CODE 占位符=重建的规范小 CNN）----
# 重建原则：目标环境（K3）可执行的规范 CNN（best case for baseline——排除"模板本身过时跑不动"
# 的混淆后测保意图坍塌；K2 惯用法 input_shape= kwarg 在 K3 已删，那版失败作脚注 finding）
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


def extract_code(txt):
    """围栏优先；否则取 import 块 + def build_fixed_model...return model（模型爱加头尾散文，
    头部散文含行首 from 会骗过朴素截取，尾部散文=解释清单——两头都要裁）。"""
    import re as _re
    blocks = _re.findall(r"```(?:python)?\s*(.*?)```", txt, _re.DOTALL)
    if blocks:
        txt = max(blocks, key=len).strip()
    m = _re.search(r"((?:^(?:from|import)[^\n]*\n)+)\s*(def build_fixed_model.*?return model)",
                   txt, _re.DOTALL | _re.MULTILINE)
    if m:
        return (m.group(1) + "\n" + m.group(2)).strip()
    lines = txt.splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith(("import ", "from ")):
            return "\n".join(lines[i:]).strip()
    return txt.strip()


def norm_err(err):
    """错误消息规范化（聚簇用）：去路径/数字/十六进制/引号内容/大小写/空白。"""
    e = err.lower()
    e = re.sub(r"[a-z]:\\[^\s'\"]*", "<path>", e)
    e = re.sub(r"0x[0-9a-f]+", "<hex>", e)
    e = re.sub(r"\d+", "<n>", e)
    e = re.sub(r"\s+", " ", e).strip()
    return e[:200]


def main():
    os.makedirs(OUT_D, exist_ok=True)
    results = json.load(open(RESULTS, encoding="utf-8"))
    items = [i for i in H.load_items() if not (i["kind"] == "muffin" and i.get("resource"))]

    # ---- 聚簇（share the same error message）----
    clusters = {}
    for it in items:
        k = norm_err(it["err"])
        clusters.setdefault(k, []).append(it)
    print(f"items={len(items)} clusters={len(clusters)}", flush=True)
    for k, mem in clusters.items():
        print(f"  [{len(mem):2d}x] {k[:90]}", flush=True)

    # ---- 每簇一次生成（簇级复用：一修全簇）----
    # 续跑修复（1013）：先读旧 d_clusters.json——已生成的簇（cand_file 在盘）不重调 LLM，
    # 只为新增 280 件的簇生成；扩容重跑防 EAGLE 旧簇重复烧调用。
    gen_path = os.path.join(TA, "d_clusters.json")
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
            out, usage, model = call_llm("", PUBLISHED_TEMPLATE + rep_err, max_tokens=8000, timeout=600)
        except Exception as e:
            gen[k] = {"error": str(e)[:200]}
            print(f"  LLM fail: {e}", flush=True)
            continue
        cand = extract_code(out)
        dst = os.path.join(OUT_D, f"cluster_{abs(hash(k)) % 10**8}.py")
        open(dst, "w", encoding="utf-8").write(cand)
        gen[k] = {"cand_file": dst, "llm_s": round(time.time() - t0, 1),
                  "usage": usage, "model": model, "cand_bytes": len(cand)}
        # 每簇增量落盘（1013 补）：防中途崩后 gen 映射丢失=已生成簇白烧 LLM 调用
        H.save_json_atomic(gen_path, gen)
        print(f"  gen [{k[:60]}] llm_s={gen[k]['llm_s']} bytes={len(cand)}", flush=True)
    json.dump(gen, open(gen_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # ---- 全簇套用 + 双判定 ----
    for k, mem in clusters.items():
        g = gen.get(k, {})
        cand_txt = open(g["cand_file"], encoding="utf-8").read() if g.get("cand_file") else ""
        for it in mem:
            key = f"D|{it['id']}"
            if key in results["records"] and results["records"][key].get("status"):
                continue
            log = {"arm": "D", "kind": it["kind"], "cluster": k[:100],
                   "cluster_size": len(mem), "t_start": time.strftime("%H:%M:%S")}
            t0 = time.time()
            if not cand_txt.strip():
                log.update({"status": "empty_generation", "runs": None, "preserved": None})
            elif it["kind"] == "cedar":
                w = os.path.join(OUT_D, f"cedar_{it['id'].split('|')[-1]}.py")
                open(w, "w", encoding="utf-8").write(cand_txt + "\nbuild_fixed_model()\n")
                status, tail, wall = H.replay_cedar(w)
                orig = open(it["src"], encoding="utf-8").read()
                api_ok, rm, ad, trk = H.cedar_preserved(orig, cand_txt)
                log.update({"status": "ok" if status == "ok" else "still_invalid",
                            "runs": status == "ok", "api_preserved": api_ok,
                            "kwargs_trackable": trk,
                            # 与三臂同口径：preserved 需 trk（D 候选不加载 .p → trk 恒 False；
                            # 类名重叠（如模板里恰好有个 AveragePooling2D）不算保意图）
                            "preserved": bool(api_ok and trk),
                            "replay_s": wall,
                            "fail_tail": "" if status == "ok" else tail[-200:]})
            else:  # muffin：build + 合成输入前向（enabling execution）
                w = os.path.join(OUT_D, f"muffin_{it['name']}_run.py")
                open(w, "w", encoding="utf-8").write(
                    "import numpy as np\n" + cand_txt +
                    "\nm = build_fixed_model()\nshape = tuple(d or 1 for d in m.input_shape[1:])"
                    "\nm.predict(np.random.random((1,) + shape).astype('float32'))\nprint('OK')\n")
                rc, tail, wall = H.sub_run([H.PY, w], 120)
                # 层多重集按构造必 False：模板模型是全新标准 CNN，与原 spec 无对应关系（D 臂机制本身）
                log.update({"status": "ok" if rc == 0 else "still_invalid",
                            "runs": rc == 0,
                            "layer_multiset_preserved": False, "preserved": False,
                            "replay_s": wall, "fail_tail": "" if rc == 0 else tail[-200:]})
            log["wall_s"] = round(time.time() - t0, 1)
            results["records"][key] = log
            H.save_json_atomic(RESULTS, results)
            print(f"[{key}] {log['status']} runs={log.get('runs')} preserved={log.get('preserved')}", flush=True)

    # ---- 汇总 ----
    print("\n===== D SUMMARY =====", flush=True)
    recs = [v for kk, v in results["records"].items() if kk.startswith("D|")]
    cedar = [v for v in recs if v["kind"] == "cedar"]
    mf = [v for v in recs if v["kind"] == "muffin"]
    for nm, rr in [("cedar", cedar), ("muffin", mf)]:
        n = len(rr)
        runs = sum(1 for v in rr if v.get("runs"))
        pres = sum(1 for v in rr if v.get("preserved"))
        print(f"D-{nm}: n={n} runs={runs} preserved={pres}", flush=True)


if __name__ == "__main__":
    main()
