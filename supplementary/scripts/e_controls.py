# -*- coding: utf-8 -*-
r"""e_controls.py — 1214：对照样本解读（12 月通道在主条件下是否复现 10 月；同件比对消融与关思考）。
背景：10 月与 12 月的任何对比都是跨时段对比（12 月打满预算的响应带残片而不是 0 字节），所以
e1_k_c_b1500 / e1_f_c_b1500（12 月、原条件、契约提示词、思考开、1,500、分层抽样）是解读 E3 消融与 E1 关思考的前提。
只读。用法：& .\.venv\Scripts\python.exe -u .\threearm\e_controls.py"""
import collections
import json
import os
import sys

for _p in (r".\threearm", r".\threearm_tf"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import harness as HK
import harness_tf as HTF
import posthoc_v22 as P
from matrix_final import guarded

TA = r".\threearm"
J = lambda p: json.load(open(p, encoding="utf-8"))
TO = {k for k, v in J(os.path.join(TA, "srcenv333_replay.json"))["records"].items() if v["rc"] != 0}
CEDAR = {i["id"]: i for i in HK.load_items() if i["kind"] == "cedar"}
LED = [json.loads(l) for l in open(os.path.join(TA, "e_calls_1213.jsonl"), encoding="utf-8") if l.strip()]


def tab(exp, cond, axis):
    p = os.path.join(TA, f"e_results_{exp}.json")
    recs = J(p)["records"] if os.path.exists(p) else {}
    return {k.split("|", 2)[2]: v for k, v in recs.items() if v.get("cond") == cond and v.get("axis") == axis}


def blank(txt):
    return not any(l.strip() and not l.strip().startswith("#") for l in txt.splitlines())


def k_audit(rec):
    """契约臂 Keras 轴逐件：接受？末次跑通候选是否事后契约干净；各尝试是否空/残片/打满。"""
    it = CEDAR[rec["id"]]
    out = {"runs": bool(rec.get("runs")), "n_att": len(rec.get("attempts", []))}
    ran_ok, capped, small, zero = [], 0, 0, 0
    for a in rec.get("attempts", []):
        if a.get("stop_reason") == "max_tokens":
            capped += 1
        n = a.get("out_bytes")
        if n == 0:
            zero += 1
        elif n is not None and n <= 9:
            small += 1
        if a.get("status") == "ok" and a.get("cand"):
            try:
                _vA, vB, _ = P.judge(it["api"], it["err"], open(a["cand"], encoding="utf-8", errors="replace").read())
            except Exception:
                vB = "error"
            ran_ok.append(vB)
    out.update(capped=capped, zero=zero, debris=small, last_ranok_contract=(ran_ok[-1] if ran_ok else None))
    return out


# ---------- Keras ----------
resk = J(os.path.join(TA, "threearm_results.json"))["records"]
oct_llm_items = {k[2:] for k, v in resk.items() if k.startswith("C|cedar") and v.get("attempts") and k[2:] not in TO}
oct_acc = {k[2:] for k, v in resk.items() if k.startswith("C|cedar") and v.get("runs") and v.get("via") == "llm_contract" and k[2:] not in TO}
ctrl = {k: v for k, v in tab("E1", "c_b1500", "keras").items() if k in oct_llm_items}
abl = tab("E3", "x_b1500", "keras")
nth = tab("E1", "c_nothink", "keras")
r1 = tab("E7", "a_r1", "keras")
if ctrl:
    ids = sorted(ctrl)
    c = collections.Counter()
    rows = []
    for i in ids:
        a = k_audit(ctrl[i])
        c["items"] += 1
        c["acc"] += a["runs"]
        c["oct_acc"] += i in oct_acc
        c["both"] += a["runs"] and i in oct_acc
        c["ctrl_only"] += a["runs"] and i not in oct_acc
        c["oct_only"] += (not a["runs"]) and i in oct_acc
        c["attempts"] += a["n_att"]
        c["capped"] += a["capped"]
        c["zero"] += a["zero"]
        c["debris"] += a["debris"]
        c["abl_acc"] += bool(abl.get(i, {}).get("runs"))
        c["abl_both"] += a["runs"] and bool(abl.get(i, {}).get("runs"))
        c["abl_only"] += (not a["runs"]) and bool(abl.get(i, {}).get("runs"))
        c["ctrl_only_vs_abl"] += a["runs"] and not abl.get(i, {}).get("runs")
        c["nth_acc"] += bool(nth.get(i, {}).get("runs"))
        c["nth_same"] += bool(nth.get(i, {}).get("runs")) == a["runs"]
        c["gate_strict"] += (not a["runs"]) and a["last_ranok_contract"] == "preserved"
        if a["runs"] != (i in oct_acc) or (a["runs"] != bool(abl.get(i, {}).get("runs"))):
            rows.append(i)
    print(f"\n[Keras 对照样本 c_b1500] 件={c['items']}  12月契约提示词接受={c['acc']}  10月接受={c['oct_acc']}  共同={c['both']}  "
          f"仅12月={c['ctrl_only']}  仅10月={c['oct_only']}")
    print(f"  尝试={c['attempts']}  打满预算={c['capped']} ({c['capped'] / max(c['attempts'], 1) * 100:.0f}%)  0字节={c['zero']}  1–9字节残片={c['debris']}")
    print(f"  同件消融(E3 自由提示词+同闸门)：接受={c['abl_acc']}  与对照共同={c['abl_both']}  仅消融={c['abl_only']}  仅对照={c['ctrl_only_vs_abl']}")
    print(f"  同件关思考(E1 c_nothink)：接受={c['nth_acc']}  与对照结论一致={c['nth_same']}/{c['items']}  事后干净但闸门拒={c['gate_strict']}")
    print(f"  与 10 月或与消融不一致的件：{rows}")

# ---------- tf ----------
restf = J(HTF.RESULTS)["records"]
oct_tf_items = {k.split("|", 1)[1] for k, v in restf.items() if k.startswith("C|") and v.get("attempts")}
oct_tf_acc = {k.split("|", 1)[1] for k, v in restf.items() if k.startswith("C|") and v.get("attempts") and v.get("runs")}
ctrlf = {k: v for k, v in tab("E1", "c_b1500", "tf").items() if k in oct_tf_items}
ablf = tab("E3", "x_b1500", "tf")
nthf = tab("E1", "c_nothink", "tf")
if ctrlf:
    ids = sorted(ctrlf)
    c = collections.Counter()
    diff = []
    for i in ids:
        r = bool(ctrlf[i].get("runs"))
        c["items"] += 1
        c["acc"] += r
        c["oct_acc"] += i in oct_tf_acc
        c["both"] += r and i in oct_tf_acc
        c["ctrl_only"] += r and i not in oct_tf_acc
        c["oct_only"] += (not r) and i in oct_tf_acc
        atts = ctrlf[i].get("attempts", [])
        c["attempts"] += len(atts)
        c["capped"] += sum(1 for a in atts if a.get("stop_reason") == "max_tokens")
        c["empty"] += sum(1 for a in atts if a.get("out_bytes") == 0 or a.get("empty"))
        ra = bool(ablf.get(i, {}).get("runs"))
        c["abl_acc"] += ra
        c["abl_both"] += r and ra
        c["abl_only"] += (not r) and ra
        c["ctrl_only_vs_abl"] += r and not ra
        c["nth_acc"] += bool(nthf.get(i, {}).get("runs"))
        if r != (i in oct_tf_acc) or r != ra:
            diff.append((i, "oct" if i in oct_tf_acc else "-", "ctrl" if r else "-", "abl" if ra else "-", "nth" if nthf.get(i, {}).get("runs") else "-"))
    print(f"\n[tf 对照样本 c_b1500] 件={c['items']}  12月契约提示词接受={c['acc']}  10月接受={c['oct_acc']}  共同={c['both']}  "
          f"仅12月={c['ctrl_only']}  仅10月={c['oct_only']}")
    print(f"  尝试={c['attempts']}  打满预算={c['capped']} ({c['capped'] / max(c['attempts'], 1) * 100:.0f}%)  空尝试={c['empty']}")
    print(f"  同件消融：接受={c['abl_acc']}  共同={c['abl_both']}  仅消融={c['abl_only']}  仅对照={c['ctrl_only_vs_abl']}  同件关思考接受={c['nth_acc']}")
    print(f"  不一致件(id, oct, ctrl, abl, nth)：{diff}")

# ---------- 全量口径：消融 vs 10 月契约提示词（跨时段，仅供参考）；关思考 ----------
print("\n[全量] E3 Keras 消融接受 =", sum(1 for v in abl.values() if v.get("runs")), "/", len(abl),
      "| 10 月契约提示词接受 =", len(oct_acc), "| E1 Keras 关思考接受 =", sum(1 for v in nth.values() if v.get("runs")))
for name, t in (("E3 x_b1500 keras", abl), ("E1 c_nothink keras", nth), ("E7 a_r1 keras", r1)):
    cap = sum(1 for k, v in t.items() for a in v.get("attempts", []) if a.get("stop_reason") == "max_tokens")
    n = sum(len(v.get("attempts", [])) for v in t.values())
    print(f"  {name}: 尝试={n} 打满={cap} ({cap / max(n, 1) * 100:.0f}%)")
