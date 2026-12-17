# -*- coding: utf-8 -*-
r"""B 臂扩展实验（1015，分析类②）：EAGLE 16 等价规则可规则化子集 + R-DEL/R-API 范式推广 → 测覆盖增量。
基线：B=38/331（TOOL§24）。三族新规则（全部确定性、零 LLM）：
  R-TM-POP     time_major=True 构造期件——脚本只构造不喂数（`LSTM(**data)`），C 臂实际修复=pop+布局注释
               （out_c 实录），EAGLE rule-10（time-major/bidirectional 等价族）的参数面实例。语义：strict 判
               不保（True≠K3 默认 False），contract 判保（报错点名参数删除）。
  R-DEL-DYNAMIC K3 Layer 删 dynamic kwarg（K2 默认 False；值 False 件 strict 亦保，True 件仅 contract）。
  R-API-SHIM   manual_variable_initialization 死 API 复活注入（K2 全局旗标 setter，测试不读旗标→no-op 等价；
               §20.2③ 复刻注入路径的实例）。
  R-DEL-CAUSAL K3 Attention/AdditiveAttention 删 causal kwarg（K2 默认 False；与 R-DEL-DYNAMIC 同型的确定性规则）。
               1217 并入：原 b_causal.py 独立实验（37/37 跑通、37/37 契约干净、Strict 0）证明这 37 件属 removed-kwarg 族，
               不是值域违反——§8.3 的机制分解由此改为 136 值域 / 44 删参。
不修（诚实天花板）：值垃圾族（Dropout rate/l1l2/negative_slope，K3 拒绝合法）、layers.experimental 死模块、
NMS/ndarray-call 等环境与构造垃圾族。
输出：threearm\b_eagle16.json（per-item 规则/replay/posthoc 双口径 + 汇总）。"""
import os, sys, json

TA = r".\threearm"
sys.path.insert(0, TA)
sys.path.insert(0, r".\tools")
import cedar_repair_applier as AP
import harness
import posthoc_v22 as P

OUT = os.path.join(TA, "out_b2")

PATCH2 = {
    "R-TM-POP": ("data.pop('time_major', None)  # R-TM-POP (EAGLE rule-10 family): constructor-only test, "
                 "batch-major layout documented"),
    "R-DEL-DYNAMIC": ("data.pop('dynamic', None)  # R-DEL-DYNAMIC: kwarg removed in K3 Layer "
                      "(K2 default False)"),
    "R-API-SHIM": ("tensorflow.keras.backend.manual_variable_initialization = lambda *a, **k: None"
                   "  # R-API-SHIM: K2 global flag setter resurrected as no-op (flag unread in test)"),
    "R-DEL-CAUSAL": ("data.pop('causal', None)  # R-DEL-CAUSAL: kwarg removed in K3 Attention/AdditiveAttention "
                     "(K2 default False)"),
}


def classify2(api, src_path, err):
    """先走原 applier（基线规则），not_auto 再试四族新规则。返回 (rule|None, baseline_reason)。"""
    rules, not_auto = AP.classify(api, src_path, err)
    if rules:
        return None, "baseline_covered"
    r = not_auto or ""
    if "time_major=True needs input transpose" in r:
        return "R-TM-POP", r
    if "Unrecognized keyword arguments passed to Layer" in err and "'dynamic'" in err:
        return "R-DEL-DYNAMIC", r
    if "Unrecognized keyword arguments" in err and "'causal'" in err:
        return "R-DEL-CAUSAL", r
    if "manual_variable_initialization" in err:
        return "R-API-SHIM", r
    return None, r


def make2(src_path, base, api, rule):
    txt = open(src_path, encoding="utf-8").read()
    lines = txt.splitlines(keepends=True)
    ins_at = None
    for i, ln in enumerate(lines):
        if ln.startswith("data = pickle.load"):
            ins_at = i + 1
            break
    if ins_at is None:  # manual_var 等无 pickle 行：插在最后一个 import 之后
        for i, ln in enumerate(lines):
            if not (ln.startswith("import ") or ln.startswith("from ")):
                ins_at = i
                break
        if ins_at is None:
            return None
    d = os.path.join(OUT, api.replace("tf.keras.layers.", "kl_"))
    os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, base + ".py")
    open(dst, "w", encoding="utf-8").write("".join(lines[:ins_at] + [PATCH2[rule] + "\n"] + lines[ins_at:]))
    return dst


def main():
    items = [i for i in harness.load_items() if i["kind"] == "cedar"]
    n331 = [i for i in items if not i["id"].startswith("dummy")]
    res = json.load(open(os.path.join(TA, "threearm_results.json"), encoding="utf-8"))["records"]
    base_ok = {k[2:] for k, v in res.items() if k.startswith("B|") and v.get("runs")}
    recs = []
    agg = {"R-TM-POP": [0, 0, 0], "R-DEL-DYNAMIC": [0, 0, 0], "R-API-SHIM": [0, 0, 0],
           "R-DEL-CAUSAL": [0, 0, 0]}  # tried, runs, contract
    for it in items:
        iid = it["id"]
        if iid in base_ok:
            continue  # 基线已覆盖
        rule, why = classify2(it["api"], it["src"], it["err"])
        if not rule:
            continue
        dst = make2(it["src"], it["base"], it["api"], rule)
        status, tail, wall = AP.replay(dst)
        try:
            vA, vB, det = P.judge_item(it, open(dst, encoding="utf-8").read())
        except Exception as e:
            vA, vB, det = "error", "error", {"err": str(e)[:120]}
        recs.append({"id": iid, "rule": rule, "status": status, "wall_s": wall,
                     "verdictA": vA, "verdictB": vB,
                     "removed": det.get("removed"), "added": det.get("added"), "api_ok": det.get("api_ok")})
        a = agg[rule]
        a[0] += 1
        if status == "ok":
            a[1] += 1
            if vB == "preserved":
                a[2] += 1
        print(f"[{status}] {rule} {iid} A={vA} B={vB}", flush=True)
    n_all = len(items)
    new_runs = sum(1 for r in recs if r["status"] == "ok")
    new_contract = sum(1 for r in recs if r["status"] == "ok" and r["verdictB"] == "preserved")
    new_strict = sum(1 for r in recs if r["status"] == "ok" and r["verdictA"] == "preserved")
    summary = {
        "baseline_B_runs": len(base_ok), "n_corpus": n_all,
        "new_tried": len(recs), "new_runs": new_runs, "new_strict": new_strict,
        "new_contract": new_contract,
        "B_plus_runs": len(base_ok) + new_runs,
        "B_plus_runs_pct": round((len(base_ok) + new_runs) / n_all * 100, 1),
        "B_plus_contract": len(base_ok) + new_contract,
        "per_rule": {k: {"tried": v[0], "runs": v[1], "contract": v[2]} for k, v in agg.items()},
        "eagle16_taxonomy_note": (
            "EAGLE 16=差分测试等价图构造规则（README+脚本实证）：API 等价对(3/4/5/13/14)、稀疏映射(8)、"
            "time-major/双向(10)、dtype 等价(12)、batch(15)、save-load(16)、padding(2)、空洞卷积(6)、"
            "batchnorm(7)、优化模式(1)、图像归一化(9)、dataset.map(11)。参数面修复可直接规则化子集="
            "布局/删参/复活注入（本实验三规则）；其余为图级构造，属契约白名单素材（tf 轴 R-MODULE-MIG 同型）。"),
    }
    json.dump({"summary": summary, "records": recs},
              open(os.path.join(TA, "b_eagle16.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n===== SUMMARY =====")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print("saved:", os.path.join(TA, "b_eagle16.json"))


if __name__ == "__main__":
    main()
