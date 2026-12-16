# -*- coding: utf-8 -*-
r"""judge_summary.py -- 三轴独立裁判汇总（论文 §9.2 / RQ4 引用数字的唯一算法源）。
口径：正例=我们**现行**口径判保持（严格 331 口径；最终候选；Keras 轴按 posthoc v4 的 verdictB/verdictA
且无守卫；tf/torch 轴按 posthoc 的 strict_pres/contract_pres 且跑通）；负例=该臂最终候选跑通但被现行口径拒绝
（空文件也算负例：跑通、必不保持）。臂拒修的件（runs=False）不是"接受/拒绝"主张，记 not_scored，不进计数。
正例 REPLACED 票数；自洽=三票一致；确认=正例且有效票（非 '?'）全 PRESERVED；partial=正例且多数票 PARTIAL。
1213：torch 轴撤回 4 行——它们判的是 id 迁移前占了同一个 id 的别的种子（torch.Tensor.*）的候选
（t|eig|1、t|stft|1、t|symeig|1 的 A/C 臂；根因与处置见 threearm_torch\posthoc_t.py 文件头与
judge/NOTES.md）。撤回行保留在 judge_torch.json 里（裁判当时看到的就是那些文件），只是不进计数。
1215：①正负例不再读裁判转录里的旧标记——按最终候选的现行口径重判（此前 tf 轴把两条从未
跑通的规则件算成正例，Keras 轴只刷新了契约侧）；②裁判看的文件≠最终候选文件的样本记 stale，不进计数；
③三轴负例的裁判票型全部输出（此前正文只报了 Keras 轴负例）。"""
import json
import os
import sys

R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(R, "replication"))
WITHDRAWN_TORCH = {"A|t|eig|1", "A|t|stft|1", "C|t|stft|1", "C|t|symeig|1"}
FILES = {"torch": r"judge\judge_torch.json", "keras": r"judge\judge_keras.json",
         "tf": r"judge\judge_tf.json"}
def _cand_in_release(cf):
    """A candidate path as recorded (project-relative) -> its location under arms/ in this release."""
    c = str(cf or "").replace("/", "\\").lstrip(".\\")
    if not c:
        return ""
    for a, b in (("threearm_tf\\out_", "arms\\tf_out_"), ("threearm_torch\\out_", "arms\\torch_out_"),
                 ("threearm\\out_", "arms\\keras_out_"),
                 ("tools\\cedar_corpus\\repaired\\", "arms\\keras_out_b\\")):
        if c.startswith(a):
            return os.path.join(R, b + c[len(a):])
    return c if os.path.isabs(c) else os.path.join(R, c)


AXIS_ORDER = ("torch", "keras", "tf")
VALID = ("PRESERVED", "PARTIAL", "REPLACED")


def _half_up_pct(num, den):
    return int((num * 100.0 / den) + 0.5) if den else 0


def _norm(p):
    return os.path.normcase(os.path.normpath(p)) if p else None


def _majority(raw):
    valid = [q for q in raw if q in VALID]
    if not valid:
        return "?"
    return max(set(valid), key=valid.count)


def summarize(withdrawn=WITHDRAWN_TORCH):
    import posthoc_v22 as P
    J = lambda p: json.load(open(p, encoding="utf-8"))
    ph_k = J(os.path.join(R, r"audit\threearm_posthoc_v22.json"))
    res_k = J(os.path.join(R, r"arms\keras_results.json"))["records"]
    ph_t = J(os.path.join(R, r"audit\posthoc_torch.json"))
    res_t = J(os.path.join(R, r"arms\torch_results.json"))["records"]
    ph_f = J(os.path.join(R, r"audit\posthoc_tf.json"))
    res_f = J(os.path.join(R, r"arms\tf_results.json"))["records"]

    def final(key, axis):
        """(runs, positive, final_cand_file, empty) —— 现行口径、最终候选。"""
        if axis == "keras":
            v = ph_k.get(key)
            if not v or not v.get("cand"):
                return False, False, None, False
            runs = bool(res_k.get(key, {}).get("runs"))
            cf = _cand_in_release(v["cand"])
            try:
                src = open(cf, encoding="utf-8", errors="replace").read()
                guarded = bool(P.guarded_call(src, res_k.get(key, {}).get("api_or_name")))
                empty = os.path.getsize(cf) == 0
            except Exception:
                guarded, empty = True, False
            return runs, runs and (v.get("verdictA") == "preserved" or v.get("verdictB") == "preserved") \
                and not guarded, cf, empty
        ph, res = (ph_t, res_t) if axis == "torch" else (ph_f, res_f)
        m = ph.get(key)
        if not m or not m.get("cand_file"):
            return False, False, None, False
        runs = bool(res.get(key, {}).get("runs"))
        return runs, runs and not m.get("empty") and not m.get("guarded") \
            and bool(m.get("strict_pres") or m.get("contract_pres")), _cand_in_release(m["cand_file"]), bool(m.get("empty"))

    out = {}
    stale_all = []
    for axis in AXIS_ORDER:
        jt = J(os.path.join(R, FILES[axis]))
        rows = {k: v for k, v in jt.items() if not (axis == "torch" and k in WITHDRAWN_TORCH)}
        c = dict(judged=len(rows), stale=0, not_scored=0, pos=0, pos_repl=0, all_repl=0, unan=0, conf=0,
                 conf_unparse=0, part=0, neg=0, neg_empty=0, neg_pres_unan=0, neg_empty_pres_unan=0,
                 neg_part_maj=0, neg_repl_maj=0, neg_split=0, neg_votes=0, pos_votes=0)
        for k, v in rows.items():
            raw = [x.get("q3") for x in v.get("votes", [])]
            valid = [q for q in raw if q in VALID]
            r_cnt = sum(1 for q in valid if q == "REPLACED")
            c["all_repl"] += r_cnt
            runs, is_pos, cf, empty = final(k, axis)
            if runs and _norm(_cand_in_release(v.get("cand_file"))) != _norm(cf):
                c["stale"] += 1
                stale_all.append(k)
                continue
            if not runs:
                c["not_scored"] += 1
                continue
            if len(raw) == 3 and len(set(raw)) == 1 and raw[0] in VALID:
                c["unan"] += 1
            if is_pos:
                c["pos"] += 1
                c["pos_votes"] += len(raw)
                c["pos_repl"] += r_cnt
                if valid and all(q == "PRESERVED" for q in valid):
                    c["conf"] += 1
                    if len(valid) < len(raw):
                        c["conf_unparse"] += 1
                if valid.count("PARTIAL") >= 2:
                    c["part"] += 1
            else:
                c["neg"] += 1
                c["neg_votes"] += len(raw)
                c["neg_empty"] += bool(empty)
                if valid and all(q == "PRESERVED" for q in valid):
                    c["neg_pres_unan"] += 1
                    c["neg_empty_pres_unan"] += bool(empty)
                if valid.count("PARTIAL") >= 2:
                    c["neg_part_maj"] += 1
                elif valid.count("REPLACED") >= 2:
                    c["neg_repl_maj"] += 1
                elif not (valid and all(q == "PRESERVED" for q in valid)):
                    c["neg_split"] += 1
        c["counted"] = c["pos"] + c["neg"]
        c["unan_pct"] = _half_up_pct(c["unan"], c["counted"])
        out[axis] = c
    out["total"] = {k: sum(out[a][k] for a in AXIS_ORDER)
                    for k in ("judged", "stale", "not_scored", "counted", "pos", "neg", "pos_repl", "pos_votes",
                              "neg_votes", "part", "conf", "neg_empty", "neg_pres_unan", "neg_empty_pres_unan",
                              "neg_part_maj", "neg_repl_maj", "neg_split")}
    out["total"]["unanimous"] = sum(out[a]["unan"] for a in AXIS_ORDER)
    out["stale_keys"] = sorted(stale_all)
    return out


if __name__ == "__main__":
    s = summarize()
    for a in AXIS_ORDER:
        x = s[a]
        print(f"  {a:5s}: judged={x['judged']} stale={x['stale']} not_scored={x['not_scored']} counted={x['counted']} "
              f"pos={x['pos']} (REPLACED votes {x['pos_repl']}/{x['pos_votes']}, all-PRESERVED {x['conf']}, "
              f"partial-maj {x['part']}) neg={x['neg']} (empty {x['neg_empty']}, unanimous PRESERVED "
              f"{x['neg_pres_unan']} of which empty {x['neg_empty_pres_unan']}, partial-maj {x['neg_part_maj']}, "
              f"REPLACED-maj {x['neg_repl_maj']}, split {x['neg_split']}) "
              f"unanimous={x['unan']}/{x['counted']} ({x['unan_pct']}%)")
    print("  total:", {k: v for k, v in s["total"].items()})
    print("  stale:", s["stale_keys"])
