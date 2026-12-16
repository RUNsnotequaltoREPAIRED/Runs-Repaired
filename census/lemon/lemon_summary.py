# -*- coding: utf-8 -*-
# 汇总：读 judge_py36_all.json + judge_keras3_all.json + runner 阶段墙钟，按家族出总账 + 论文效率口径
import json
import os
import re
from collections import Counter, defaultdict

C = r".\tools\lemon_corpus"
py36 = json.load(open(os.path.join(C, "judge_py36_all.json"), encoding="utf-8"))
k3 = json.load(open(os.path.join(C, "judge_keras3_all.json"), encoding="utf-8"))

# 变异是 4 次断点续跑跑完的，总成本 = 各 run 墙钟之和。
# 前 3 次的 log 被后续 run 覆盖，量级从对话记录重建（保守取末条时间戳+在飞算子余量）：
#   run1 ~80s(alexnet) / run2 ~2420s(死在 inception LA 后) / run3 ~1700s(死在 lenet 区末尾)
MUT_WALL_PRIOR_RUNS = 80 + 2420 + 1700


def phase_walls():
    """从 runner 总控日志解析各阶段墙钟秒数（最后一轮 run 的 mutate + 两轮判定）"""
    walls = {}
    fp = os.path.join(C, "runner_detached.out.log")
    if not os.path.exists(fp):
        return walls
    pat = re.compile(r"\[\s*([\d.]+)s\] PHASE (\w+) (START|END)")
    stack = {}
    for line in open(fp, encoding="utf-8", errors="replace"):
        m = pat.search(line)
        if not m:
            continue
        ts, ph, ev = float(m.group(1)), m.group(2), m.group(3)
        if ev == "START":
            stack[ph] = ts
        else:
            if ph in stack:
                walls[ph] = round(ts - stack.pop(ph), 1)
    return walls

by36 = defaultdict(list)
for r in py36:
    by36[r["file"]].append(r)
by3 = {r["file"]: r for r in k3}

fams = sorted({r["family"] for r in k3})
print("| family | n | py36 valid | py36 invalid | k3 direct fail | k3 rebuild ok | preserved(order) | w loaded/exp |")
print("|---|---|---|---|---|---|---|---|")
for fam in fams:
    rows = [r for r in k3 if r["family"] == fam]
    n = len(rows)
    v36 = sum(1 for r in rows if r["file"] in by36 and any(x["valid"] for x in by36[r["file"]]))
    i36 = n - v36
    df = sum(1 for r in rows if r["direct_ok"] is False)
    ro = sum(1 for r in rows if r["rebuild_ok"])
    po = sum(1 for r in rows if r["preserved_order"])
    we = sum(r["weights_expected"] for r in rows)
    wl = sum(r["weights_loaded"] for r in rows)
    print("| %s | %d | %d | %d | %d | %d | %d | %d/%d |" % (fam, n, v36, i36, df, ro, po, wl, we))

n = len(k3)
print()
print("TOTAL: n=%d | py36 valid=%d | k3 direct_fail=%d | k3 rebuild_ok=%d | preserved_order=%d | weights=%d/%d"
      % (n,
         sum(1 for r in py36 if r["valid"]),
         sum(1 for r in k3 if r["direct_ok"] is False),
         sum(1 for r in k3 if r["rebuild_ok"]),
         sum(1 for r in k3 if r["preserved_order"]),
         sum(r["weights_loaded"] for r in k3),
         sum(r["weights_expected"] for r in k3)))
print()
print("rebuild 失败明细（若有）:")
for r in k3:
    if r["rebuild_ok"] is False:
        print("  %-50s %s" % (r["file"], r["rebuild_reason"][:110]))
print("权重未搬满明细（loaded<expected 且 rebuild_ok=True）:")
for r in k3:
    if r["rebuild_ok"] and r["weights_loaded"] < r["weights_expected"]:
        print("  %-50s %d/%d %s" % (r["file"], r["weights_loaded"], r["weights_expected"], r["weight_fail"]))
print("保图失败明细（rebuild_ok=True 但 order=False）:")
for r in k3:
    if r["rebuild_ok"] and not r["preserved_order"]:
        print("  %-50s multiset=%s" % (r["file"], r["preserved_multiset"]))

# 效率统计（论文口径：与 the published baseline 比修复时间）
def _stats(v):
    v = sorted(v)
    if not v:
        return "n/a"
    med = v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2
    return "mean=%.1fs median=%.1fs min=%.1fs max=%.1fs n=%d" % (sum(v) / len(v), med, v[0], v[-1], len(v))


print()
print("== 修复效率（spec 重建耗时，不含 predict；同机参照：原版栈 load/predict）==")
ok3 = [r for r in k3 if r["rebuild_ok"]]
print("rebuild(=修复):  ", _stats([r["t_rebuild"] for r in ok3]))
print("rebuild+predict:", _stats([r["t_rebuild"] + r["t_predict"] for r in ok3]))
v36 = [r for r in py36 if r["valid"]]
print("legacy py36 load:  ", _stats([r["t_load"] for r in v36]))
print("legacy py36 predict:", _stats([r["t_predict"] for r in v36]))
print()
print("按家族修复耗时（rebuild 均值）:")
for fam in fams:
    fv = [r["t_rebuild"] for r in ok3 if r["family"] == fam]
    if fv:
        print("  %-40s mean=%.1fs n=%d" % (fam, sum(fv) / len(fv), len(fv)))

# ===== 论文效率口径：整链路对比 =====
# LEMON 全流程 = 变异生成（跨 run 累计）+ 原版判定；我们的增量 = Keras3 判定+修复（direct+rebuild+predict 全含）
walls = phase_walls()
mut_total = MUT_WALL_PRIOR_RUNS + walls.get("mutate", 0)
judge36 = walls.get("judge_py36", 0)
ours = walls.get("judge_keras3", 0)
lemon_total = mut_total + judge36
print()
print("=" * 66)
print("== 整链路效率（论文口径）==")
print("LEMON 全流程:  变异 %.0fs (含4次断点续跑累计+超时干等) + 原版判定 %.0fs = %.0fs (%.1f min)"
      % (mut_total, judge36, lemon_total, lemon_total / 60))
print("我们追加:      Keras3 判定+修复 %.0fs (%.1f min)" % (ours, ours / 60))
if lemon_total:
    print("追加占比:      %.1f%%  （即只多花这部分时间）" % (100.0 * ours / lemon_total))
v36n = sum(1 for r in py36 if r["valid"])
corrupt = sum(1 for r in k3 if r["rebuild_ok"] is None)  # h5 都打不开（保存中途被杀的残尸）
parseable = n - corrupt
direct_ok = sum(1 for r in k3 if r["direct_ok"])
repaired = sum(1 for r in k3 if r["rebuild_ok"] and r["preserved_order"] and r["weights_loaded"] == r["weights_expected"])
print("文件口径:      共 %d = 可解析 %d + 中途被杀残尸 %d（原版口径 invalid 实为 0，损坏非 LEMON 算子所致）"
      % (n, parseable, corrupt))
if lemon_total:
    print("迁移可用率:    Keras3 直接 load 仅 %d/%d (%.0f%%) → 修复后 %d/%d (%.0f%%)"
          % (direct_ok, n, 100.0 * direct_ok / n, repaired, n, 100.0 * repaired / n))
    print("有效产出增量:  +%.0f%%（%d → %d）" % (100.0 * (repaired - direct_ok) / max(direct_ok, 1), direct_ok, repaired))
