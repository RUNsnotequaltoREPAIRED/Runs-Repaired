# -*- coding: utf-8 -*-
r"""D 臂 torch 版（已发表模板的变体延伸，论文如实标注 reconstruction）：
复刻短文（Fu et al., FSE-C'25, DOI 10.1145/3696630.3728616）已发表三要素——
①模板指令（"generate a standard ... network as the fixed version"；torch 轴变体）
②簇级复用（"share the same error message"→一修全簇）
③runs-only 口径（"enabling execution"）
EXAMPLE CODE = torch 2.14 可执行规范 MLP（documented reconstruction）。
系统提示词未发表 → 留空。预算 8000（分离预算 artifact，与主实验 D 臂同档）。
结果进 threearm_torch_results.json（D| 前缀），产物 out_d\，簇映射 d_clusters_torch.json。"""
import os, re, sys, json, time

TA = r".\threearm_torch"
sys.path.insert(0, TA)
import harness_t as H
from llm import call_llm, strip_code_fence

RESULTS = os.path.join(TA, "threearm_torch_results.json")
OUT_D = os.path.join(TA, "out_d")

EXAMPLE_CODE = """import torch
import torch.nn as nn

def build_fixed_model(input_dim=20, num_classes=10):
    model = nn.Sequential(
        nn.Linear(input_dim, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, num_classes),
    )
    return model"""

# 模板指令（Keras 轴已发表原文的 torch 域变体：错误描述适配 API 移除/变更形态；
# "standard ... network as the fixed version" 句式与簇级复用/格式要求保持逐字结构）
PUBLISHED_TEMPLATE = (
    "The following error indicates the script uses a PyTorch API that was removed or "
    "changed in a newer PyTorch version. Please generate a standard neural network as "
    "the fixed version. Return the code in the following format, and do not use "
    "backticks: " + EXAMPLE_CODE + "\nThe original error message is as follows:\n"
)


def extract_code(txt):
    """围栏优先；否则 import 块 + def build_fixed_model...return model（双头裁剪，
    主实验 arm_d 同款）。尾部散文=解释清单（行首 '- '）会带进 .py 造成 SyntaxError
    （Tensor_masked_fill|12/13 实锤）→ def 块截断后再剥非代码尾巴。"""
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", txt, re.DOTALL)
    if blocks:
        txt = max(blocks, key=len).strip()
    m = re.search(r"((?:^(?:from|import)[^\n]*\n)+)\s*(def build_fixed_model.*?return model)",
                  txt, re.DOTALL | re.MULTILINE)
    if m:
        return (m.group(1) + "\n" + m.group(2)).strip()
    lines = txt.splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith(("import ", "from ")):
            lines = lines[i:]
            break
    else:
        return txt.strip()
    # 尾部非代码行剥离：行首 - / # / 空行后继散文（函数体外的解释清单）
    while lines and not lines[-1].strip():
        lines.pop()
    while lines and (lines[-1].lstrip().startswith(("-", "#", "*", "The ", "This ",
                                                   "Note", "Above")) or
                     (lines[-1].strip() and not lines[-1][0].isspace() and
                      "=" not in lines[-1] and "(" not in lines[-1] and
                      not lines[-1].startswith(("import", "from", "def", "class",
                                                "print", "model", "x =", "return")))):
        lines.pop()
        while lines and not lines[-1].strip():
            lines.pop()
    return "\n".join(lines).strip()


def norm_err(err):
    e = err.lower()
    e = re.sub(r"[a-z]:\\[^\s'\"]*", "<path>", e)
    e = re.sub(r"0x[0-9a-f]+", "<hex>", e)
    e = re.sub(r"\d+", "<n>", e)
    e = re.sub(r"\s+", " ", e).strip()
    return e[:200]


def main():
    os.makedirs(OUT_D, exist_ok=True)
    results = json.load(open(RESULTS, encoding="utf-8"))
    results.setdefault("records", {})
    items = H.load_items()

    # ---- 聚簇（share the same error message；deprecated 报错文本按 API 高度一致）----
    clusters = {}
    for it in items:
        k = norm_err(it["err"])
        clusters.setdefault(k, []).append(it)
    print(f"items={len(items)} clusters={len(clusters)}", flush=True)
    for k, mem in sorted(clusters.items(), key=lambda kv: -len(kv[1])):
        print(f"  [{len(mem):2d}x] {k[:90]}", flush=True)

    # ---- 每簇一次生成（簇级复用：一修全簇）；续跑=已有候选不重烧 ----
    gen_path = os.path.join(TA, "d_clusters_torch.json")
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
        H.save_json_atomic(gen_path, gen)  # 增量落盘防中途崩白烧
        print(f"  gen [{k[:60]}] llm_s={gen[k]['llm_s']} bytes={len(cand)}", flush=True)
    H.save_json_atomic(gen_path, gen)

    # ---- 全簇套用 + 双判定（runs-only=the published baseline 口径；保意图按构造预期 0）----
    for k, mem in clusters.items():
        g = gen.get(k, {})
        cand_txt = open(g["cand_file"], encoding="utf-8").read() if g.get("cand_file") else ""
        for it in mem:
            key = f"D|{it['id']}"
            if key in results["records"] and results["records"][key].get("status"):
                continue
            log = {"arm": "D", "api": it["api"], "cluster": it["cluster"],
                   "err_key": k[:100], "cluster_size": len(mem),
                   "t_start": time.strftime("%H:%M:%S")}
            t0 = time.time()
            if not cand_txt.strip():
                log.update({"status": "empty_generation", "runs": None, "preserved": None})
            else:
                w = os.path.join(OUT_D, f"run_{it['id'].replace('|', '_')}.py")
                open(w, "w", encoding="utf-8").write(cand_txt + "\nbuild_fixed_model()\n")
                status, tail, wall = H.replay_t(w)
                orig = open(it["src"], encoding="utf-8").read()
                m = H.torch_preserved(orig, cand_txt, it["api"])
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
