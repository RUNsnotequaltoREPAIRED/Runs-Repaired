# -*- coding: utf-8 -*-
r"""333 语料源端有效性普查（1014）：py37-venv-tf21（TF2.1，EAGLE 语料的生成环境）重放全部
invalid 333 件（EAGLE 53 + 新增 280），按 §13 invalid 三口径分层：
源端 rc!=0 = 生成器垃圾参数两端同拒（fuzzer 约束质量问题，非跨版本 invalid）
源端 rc==0 = 真跨版本 invalid（K2→K3 迁移失效，论文分母的干净口径）
产出 threearm\srcenv333_replay.json；断点续跑（每 10 件落盘）。"""
import os, sys, json, time, subprocess

TA = r".\threearm"
PY37 = r"<TOOLS>/py37-venv-tf21\Scripts\python.exe"
OUT = os.path.join(TA, "srcenv333_replay.json")


def main():
    sys.path.insert(0, TA)
    import harness
    items = [i for i in harness.load_items() if i["kind"] == "cedar"]
    res = {"records": {}}
    if os.path.exists(OUT):
        res = json.load(open(OUT, encoding="utf-8"))
    print(f"jobs={len(items)} already_done={len(res['records'])}", flush=True)
    for i, it in enumerate(items):
        key = it["id"]
        if key in res["records"]:
            continue
        t0 = time.time()
        try:
            r = subprocess.run([PY37, it["src"]], capture_output=True, text=True,
                               timeout=180, cwd=r".")
            rc, tail = r.returncode, (r.stderr or r.stdout or "")
        except subprocess.TimeoutExpired:
            rc, tail = -9, "TIMEOUT"
        except Exception as e:
            rc, tail = -8, f"SPAWN_FAIL: {e}"
        # 源端错误签名（第一行 Error 类）
        sig = ""
        for ln in tail.splitlines()[::-1]:
            if "Error" in ln or "error" in ln:
                sig = ln.strip()[:200]
                break
        res["records"][key] = {"rc": rc, "sig": sig, "tail": tail[-600:],
                               "wall_s": round(time.time() - t0, 1)}
        if (i + 1) % 10 == 0 or i == len(items) - 1:
            json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            n_ok = sum(1 for v in res["records"].values() if v["rc"] == 0)
            print(f"[{i+1}/{len(items)}] rc={rc} {key} {res['records'][key]['wall_s']}s "
                  f"(src_ok_total={n_ok})", flush=True)
    ok = [k for k, v in res["records"].items() if v["rc"] == 0]
    print(f"\nDONE total={len(res['records'])} src_ok={len(ok)} "
          f"src_fail={len(res['records'])-len(ok)}", flush=True)


if __name__ == "__main__":
    main()
