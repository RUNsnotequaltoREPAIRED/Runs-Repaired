# -*- coding: utf-8 -*-
r"""posthoc v1（torch 轴）：对已落盘候选用当前 torch_preserved 口径重算 strict/contract。
背景：B 臂首跑时度量有两处 bug（last_seg 匹配漏判官方迁移换 callee；位置参数删除逃逸），
B/A/C 候选已在盘（out_b/out_a/out_c），只重算不重跑。产物 posthoc_torch.json。

1213 两处修复（修复前产物与被替换的记录在 a backup directory 与
a backup directory）：
① 取文件改记录驱动（见 final_number）：harness 把规则轮次写成 _a{轮次}、契约臂 LLM 尝试写成
  _a{att+1}，而日志记的是 att——旧逻辑按 _a{attempts_used} 取文件会读到更早的候选；
  中间版"取编号最大"又会被崩溃运行留下的孤儿文件带偏（TransformerDecoder|5 实锤）。
② 无效记录守卫：记录的 api ≠ 条目当前 api（id 迁移前的旧记录，占了新 id）或带 invalid 标记
  的，不进审计（t|eig|1、t|stft|1、t|symeig|1 的 A 臂三行：当前条目没有自由修复运行）。"""
import os, sys, json, glob, re, time

TA = r".\threearm_torch"
sys.path.insert(0, TA)
import harness_t as H

RESULTS = os.path.join(TA, "threearm_torch_results.json")


def final_number(arm, rec):
    """该条目最终候选的文件编号（记录驱动；对应 harness_t 里 _write_cand 的各调用点）：
    A 臂 _a{attempts_used}（三次未过=3；中途出错=已写出的尝试数）；
    B/C 规则路径 _a{规则轮数}（fix_pipeline 每轮写一个）；
    C 臂 LLM 路径 _a{attempts_used+1}（接受件）/ _a{尝试数+1}（三轮皆拒，审最后一个）。"""
    atts = rec.get("attempts") or []
    if arm == "A":
        return rec.get("attempts_used") or len(atts) or 1
    if rec.get("via") == "llm_contract":
        return (rec.get("attempts_used") or len(atts)) + 1
    if rec.get("rules"):
        return max(1, len(rec["rules"]))
    if rec.get("status") == "refused_after_attempts":
        return len(atts) + 1
    return None


def find_cand(arm, item_id, rec, short=None):
    """记录驱动的最终候选路径。旧文件名（id 迁移前写入的）用 t_{short}_{name}_a{n}.py 精确模式
    ——宽松 t_{short}_*_a* 会撞别的 name（masked_fill_|1 vs masked_fill|10，1014 实锤 6 件错配）。
    记录指向的文件不在时退回"编号最大"并打标记（正常不应发生，汇总里会列出来）。"""
    base = item_id.replace("|", "_")
    n = final_number(arm, rec)
    d = os.path.join(TA, f"out_{arm.lower()}")
    names = []
    if n is not None:
        names.append(f"{base}_a{n}.py")
        if short:
            names.append(f"t_{short}_{item_id.split('|')[2]}_a{n}.py")
    for name in names:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p, "record"
    files = sorted(glob.glob(os.path.join(d, base + "_a*.py")),
                   key=lambda f: int(re.search(r"_a(\d+)\.py$", f).group(1)))
    if not files and short:
        files = sorted(glob.glob(os.path.join(d, f"t_{short}_{item_id.split('|')[2]}_a*.py")),
                       key=lambda f: int(re.search(r"_a(\d+)\.py$", f).group(1)))
    return (files[-1], "fallback_max") if files else (None, None)


def mtime_check(rec, path):
    """文件 mtime 的当日时刻（本地时）应落在记录的 t_start 之后（同一次运行写的）。"""
    try:
        t0 = time.strptime(rec["t_start"], "%H:%M:%S")
        lt = time.localtime(os.path.getmtime(path))
        delta = ((lt.tm_hour * 3600 + lt.tm_min * 60 + lt.tm_sec)
                 - (t0.tm_hour * 3600 + t0.tm_min * 60 + t0.tm_sec))
        if delta < -86400 / 2:
            delta += 86400
        return "ok" if -5 <= delta <= (rec.get("wall_s") or 0) + 600 else f"off({delta:.0f}s)"
    except Exception as e:
        return f"n/a({type(e).__name__})"


# v2.2 改判源端默认表（1.12 签名实锤）：LLM"防御性显式化"——删参后把隐式默认全写出，
# 值与源端默认逐字等价 → 值级保意图（对齐主实验 posthoc v2.1 pool_size 语义）
SRC_DEFAULTS = {"reducelronplateau": {"mode": "min", "threshold": 0.0001,
                                      "threshold_mode": "rel", "cooldown": 0,
                                      "min_lr": 0, "eps": 1e-08}}


def _val_eq_default(k, v, d):
    """新增关键字的值是否==源端默认（数值按浮点比，字符串按字面比）。"""
    exp = d.get(k)
    try:
        if isinstance(exp, (int, float)) and not isinstance(exp, bool):
            return abs(float(v) - float(exp)) <= 1e-12 * max(1.0, abs(float(exp)))
        return str(v) == str(exp)
    except Exception:
        return False


def _default_explicit_ok(api, m):
    """防御性显式化改判：added 的每个键值都==源端默认（1214 v2：此前只查键名不查值）。
    删除/位置实参由 torch_preserved 的删除判定单独把关，这里只看新增键的值。"""
    tgt = api.rsplit(".", 1)[-1].lower()
    d = SRC_DEFAULTS.get(tgt)
    if not d or m.get("value_changed"):
        return False
    av = m.get("added_values") or {}
    return bool(m.get("kwargs_added")) and all(k in d and _val_eq_default(k, av.get(k), d) for k in m["kwargs_added"])


def main():
    results = json.load(open(RESULTS, encoding="utf-8"))
    items = {i["id"]: i for i in H.load_items()}
    out, skipped, fallbacks, offs = {}, [], [], []
    for key, rec in sorted(results["records"].items()):
        arm, item_id = key.split("|", 1)[0], key.split("|", 1)[1]
        if arm == "D" or rec.get("status") in ("not_auto", "llm_error", "harness_error"):
            continue
        item = items.get(item_id)
        if not item:
            continue
        if rec.get("invalid") or rec.get("api") != item["api"]:
            skipped.append(key)
            continue
        cand_path, how = find_cand(arm, item_id, rec, item["short"])
        if not cand_path or not os.path.exists(cand_path):
            continue
        if how != "record":
            fallbacks.append(key)
        orig = open(item["src"], encoding="utf-8").read()
        cand = open(cand_path, encoding="utf-8").read()
        m = H.torch_preserved(orig, cand, item["api"], err=item["err"])
        # v2.2：防御性显式化改判（added 全==源端默认 ∧ 无值变；1214 v2 起逐值核对）
        if m.get("kwargs_added") and not m.get("value_changed") and _default_explicit_ok(item["api"], m):
            if (m.get("api_ok_strict") and not m.get("guarded") and m.get("removal_strict_ok")
                    and (m.get("positional_count_ok") or m.get("positional_change_directed"))):
                m["strict_pres"] = True
                m["_v22_granted"] = "defensive_explicitation"
            if m.get("api_ok_contract") and m.get("removal_contract_ok"):
                m["contract_pres"] = True
                m["_v22_granted"] = "defensive_explicitation"
        m["cand_file"] = cand_path
        m["cand_bytes"] = os.path.getsize(cand_path)
        m["_lookup"] = how
        mc = mtime_check(rec, cand_path)
        if mc != "ok":
            m["_mtime_check"] = mc
            offs.append((key, cand_path, mc))
        out[key] = m
    H.save_json_atomic(os.path.join(TA, "posthoc_torch.json"), out)
    print(f"invalid records skipped ({len(skipped)}):", ", ".join(skipped))
    print(f"fallback lookups ({len(fallbacks)}):", ", ".join(fallbacks))
    print(f"mtime checks off ({len(offs)}):")
    for key, p, mc in offs:
        print(f"   {key:36s} {os.path.basename(p):34s} {mc}")
    # 汇总
    for arm in ["A", "B", "C"]:
        rs = {k: v for k, v in out.items() if k.startswith(arm + "|")}
        if not rs:
            continue
        strict = sum(1 for v in rs.values() if v["strict_pres"])
        contr = sum(1 for v in rs.values() if v["contract_pres"])
        empty = sum(1 for v in rs.values() if v["empty"])
        guard = sum(1 for v in rs.values() if v["guarded"])
        ran = sum(1 for k in rs
                  if results["records"][k].get("status") == "ok")
        print(f"{arm}: judged={len(rs)} runs={ran} strict={strict} contract={contr} "
              f"empty={empty} guarded={guard}", flush=True)


if __name__ == "__main__":
    main()
