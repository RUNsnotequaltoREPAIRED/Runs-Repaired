# -*- coding: utf-8 -*-
r"""judge_x_summary.py -- 第二裁判（judge_xvendor.py 产物）的汇总与对照。

口径与 judge_summary.summarize() 完全相同（同一函数，只换 FILES 指向新产物）：正例=现行口径判保持、
负例=跑通但不保持、拒修件 not_scored、torch 轴撤回 4 行；另输出与原裁判（GLM-4.6）的逐件对照：
多数票一致率、正例上的分歧明细、回显的 served 模型。

用法：python -I -B judge_x_summary.py glm54|ds   （产物文件名 judge_x_<tag>_{axis}.json；与原裁判转录同目录）"""
import collections
import json
import os
import sys
import tempfile

R = r"."
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)   # 发布包里与 judge_summary.py 同目录（-I 模式不加脚本目录）
sys.path.insert(0, os.path.join(R, "threearm"))
import judge_summary as S  # noqa: E402

VALID = ("PRESERVED", "PARTIAL", "REPLACED")


def main():
    ch = sys.argv[1] if len(sys.argv) > 1 else "glm54"
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    orig_files = dict(S.FILES)
    empty = os.path.join(tempfile.gettempdir(), "judge_x_empty.json")
    json.dump({}, open(empty, "w"))
    present = {}
    for ax in S.AXIS_ORDER:
        # 1217：产物按脚本自身位置定位（任意 cwd 可跑）：先找本目录（工作树 threearm\、发布包 judge\），
        # 再按 judge_summary 的 FILES 推导原裁判转录所在目录，最后兜底 R\threearm（runner 统一写在那里）
        d = os.path.dirname(os.path.join(S.R, orig_files[ax]))
        cands = [os.path.join(HERE, f"judge_x_{ch}_{ax}.json"),
                 os.path.join(d, f"judge_x_{ch}_{ax}.json"),
                 os.path.join(S.R, "threearm", f"judge_x_{ch}_{ax}.json")]
        p = next((c for c in cands if os.path.exists(c)), cands[0])
        present[ax] = os.path.exists(p)
        S.FILES[ax] = p if present[ax] else empty
    s = S.summarize()
    print(f"=== second judge ({ch}; same counting as judge_summary.py) ===")
    for a in S.AXIS_ORDER:
        if not present[a]:
            print(f"  {a:5s}: (not run)")
            continue
        x = s[a]
        print(f"  {a:5s}: judged={x['judged']} stale={x['stale']} not_scored={x['not_scored']} counted={x['counted']} "
              f"pos={x['pos']} (REPLACED votes {x['pos_repl']}/{x['pos_votes']}, all-PRESERVED {x['conf']}, "
              f"partial-maj {x['part']}) neg={x['neg']} (empty {x['neg_empty']}, unanimous PRESERVED "
              f"{x['neg_pres_unan']} of which empty {x['neg_empty_pres_unan']}, partial-maj {x['neg_part_maj']}, "
              f"REPLACED-maj {x['neg_repl_maj']}, split {x['neg_split']}) "
              f"unanimous={x['unan']}/{x['counted']} ({x['unan_pct']}%)")
    if any(present.values()):
        print("  total:", {k: v for k, v in s["total"].items()})

    # ---- 逐件对照原裁判（GLM-4.6）----
    served = collections.Counter()
    agree = collections.Counter()
    pos_dis = []
    for ax in S.AXIS_ORDER:
        if not present[ax]:
            continue
        new = json.load(open(S.FILES[ax], encoding="utf-8"))
        old = json.load(open(os.path.join(S.R, orig_files[ax]), encoding="utf-8"))
        for k, v in new.items():
            if ax == "torch" and k in S.WITHDRAWN_TORCH:
                continue
            for vote in v.get("votes", []):
                if vote.get("served"):
                    served[vote["served"]] += 1
            raw_new = [x.get("q3") for x in v.get("votes", [])]
            raw_old = [x.get("q3") for x in old.get(k, {}).get("votes", [])]
            mn, mo = S._majority(raw_new), S._majority(raw_old)
            agree["items"] += 1
            agree["same_majority"] += (mn == mo and mn != "?")
            if v.get("is_pos") and (mn != "PRESERVED" or "REPLACED" in raw_new):
                pos_dis.append((ax, k, v.get("arm"), raw_old, raw_new))
    print(f"\nserved models (votes): {dict(served)}")
    print(f"majority agreement with GLM-4.6 judge: {agree['same_majority']}/{agree['items']}")
    print("positives where the second judge is not clean PRESERVED (axis, key, arm, GLM-4.6 votes, second-judge votes):")
    for row in pos_dis:
        print("   ", row)
    print("errors:", sum(1 for ax in S.AXIS_ORDER if present[ax]
                       for v in json.load(open(S.FILES[ax], encoding="utf-8")).values()
                       for x in v.get("votes", []) if "error" in x))


if __name__ == "__main__":
    main()
