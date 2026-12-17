# -*- coding: utf-8 -*-
r"""E9 -- 契约臂第二提议器（internal notes 的 E9 原定义：GLM-4.6 提议器）。

§5-182 队列⑥原设计用 DeepSeek-Flash；1216 实测 DeepSeek 端点 HTTP 402（余额不足），改回 E9 原定义。
与 e_run.run_keras(kind="contract") 逐字相同的系统/用户提示词、实时闸门、重放、≤3 次独立尝试、记录结构，
只换提议模型：arm_a_m2.call_m2（GLM-4.6 智谱直连，temperature 0.2，max_tokens 1500 —— 与 10 月 A 臂
第三行同参数）。回答论文 §10 "the contract arm used one proposer" 的威胁：换提议器后实时接受面与
事后审计干净池是多少。

产物：.\threearm\e_results_E9.json（键 c_m2|keras|<id>，逐件原子落盘，可续跑）
      候选 .\threearm\e_out\E9_c_m2\keras\
审计：e_analyze.keras_contract_rows(by_cond(load("E9"), "keras")["c_m2"]) → keras_contract_stats(tag="c_m2")

用法（必须用 TF venv 的 python——重放子进程沿用 sys.executable）：
  & .\.venv\Scripts\python.exe -u .\threearm\e9_run.py [--limit K] [--workers 4]
"""
import collections
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

for _p in (r".\threearm",):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import e_run as E  # noqa: E402  (harness / 提示词 / 重放闸 / 落盘工具全部复用)
from arm_a_m2 import call_m2  # noqa: E402  GLM-4.6 直连（key 留在原脚本，勿复制）

EXP, COND, MT = "E9", "c_m2", 1500
RES = os.path.join(E.TA, f"e_results_{EXP}.json")


def run_keras_m2(it):
    src = open(it["src"], encoding="utf-8").read()
    outdir = os.path.join(E.OUTROOT, f"{EXP}_{COND}", "keras")
    stem = it["id"].replace("|", "_")
    rec = E._new_rec(EXP, COND, "keras", "contract", it, MT, None)
    rec["proposer"] = "glm-4.6 (arm_a_m2.call_m2, direct, temperature 0.2)"
    system = E.HK.SYS_DELTA + " You are repairing under a strict contract."
    user = E._user_contract_keras(it["api"], it["err"], src)
    for att in range(1, 4):
        if E.STOP.is_set():
            return None
        t0 = time.time()
        try:
            txt, usage, model = call_m2(system, user, max_tokens=MT, timeout=300)
        except Exception as e:  # noqa: BLE001
            rec.update({"status": "llm_error", "err": str(e)[:300], "runs": False, "attempts_used": att})
            return rec
        usage = usage or {}
        r = {"llm_s": round(time.time() - t0, 1), "model": model, "stop_reason": None, "thinking_chars": None,
             "usage": {"input_tokens": usage.get("prompt_tokens"),
                       "output_tokens": usage.get("completion_tokens"),
                       "cache_read_input_tokens": None}}
        dst = E._write(outdir, stem, att, E.e_llm.strip_code_fence(txt))
        with E.REPLAY_SEM:
            status, tail, wall = E.HK.replay_cedar(dst)
        api_ok, rm, ad, trk = E.HK.cedar_preserved(src, open(dst, encoding="utf-8").read())
        gate = bool(api_ok and trk and not ad and rm == ["time_major"])
        live = bool(api_ok and trk and not ad and (rm == [] or rm == ["time_major"]))
        rec["attempts"].append({**E._att(rec, att, dst, r, status), "replay_s": wall, "gate_pres": gate,
                                "preserved_live": live, "api_ok": api_ok, "kwargs_removed": rm,
                                "kwargs_added": ad, "kwargs_trackable": trk})
        if status == "ok" and gate:
            rec.update({"status": "ok", "runs": True, "attempts_used": att, "via": "llm_contract",
                        "llm_model": model})
            break
        if status == "ok" and not gate:
            rec["contract_violation_seen"] = True
    else:
        rec.update({"status": "refused_after_attempts", "runs": False, "attempts_used": att})
    return rec


def main():
    args = sys.argv[1:]
    limit = int(args[args.index("--limit") + 1]) if "--limit" in args else 0
    workers = int(args[args.index("--workers") + 1]) if "--workers" in args else 4
    items = E.keras_contract_items()
    if limit:
        items = items[:limit]
    with E._LOCK:
        results = json.load(open(RES, encoding="utf-8")) if os.path.exists(RES) else {}
    results.setdefault("meta", {}).setdefault("jobs", {})
    results.setdefault("records", {})
    results["meta"].update({"client": "arm_a_m2.call_m2 direct GLM-4.6 (proposer swap, E9)", "python": sys.executable})
    todo = [it for it in items
            if results["records"].get(f"{COND}|keras|{it['id']}", {}).get("status") not in E.TERMINAL]
    E.log(f"=== e9_k_{COND}: items={len(items)} todo={len(todo)} proposer=glm-4.6 max_tokens={MT} workers={workers}")
    if not todo:
        return
    t0 = time.time()
    done = errs = 0
    models = collections.Counter()

    def work(it):
        if E.STOP.is_set():
            return it, None
        t1 = time.time()
        try:
            rec = run_keras_m2(it)
        except Exception as e:  # noqa: BLE001
            import traceback
            rec = E._new_rec(EXP, COND, "keras", "contract", it, MT, None)
            rec.update({"status": "harness_error", "err": f"{type(e).__name__}: {e}"[:300],
                        "tb": traceback.format_exc()[-500:]})
        if rec is not None:
            rec["wall_s"] = round(time.time() - t1, 1)
        return it, rec

    consec = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, it) for it in todo]
        for fut in as_completed(futs):
            it, rec = fut.result()
            if rec is None:
                continue
            key = f"{COND}|keras|{it['id']}"
            with E._LOCK:
                results["records"][key] = rec
                E.save_json_atomic(RES, results)
            done += 1
            is_err = rec.get("status") in ("llm_error", "harness_error")
            errs += is_err
            consec = consec + 1 if is_err else 0
            for a in rec.get("attempts", []):
                if a.get("model"):
                    models[a["model"]] += 1
            if done % 10 == 0 or done == len(todo) or is_err:
                E.log(f"e9_k_{COND}: {done}/{len(todo)} last={rec['id']} {rec['status']} runs={rec.get('runs')} "
                      f"errs={errs} models={dict(models)}")
            if (errs >= 6 and errs == done) or consec >= max(6, workers + 2):
                E.STOP_KIND["kind"] = "channel"
                E.STOP.set()
                for f in futs:
                    f.cancel()
                E.log(f"!!! e9_k_{COND}: {errs if errs == done else consec} consecutive errors — job stopped")
                break
    results["meta"]["jobs"][f"e9_k_{COND}"] = {
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "done": done, "todo": len(todo), "errors": errs,
        "wall_min": round((time.time() - t0) / 60, 1), "models": dict(models), "max_tokens": MT,
        "thinking": None, "kind": "contract", "proposer": "glm-4.6"}
    with E._LOCK:
        E.save_json_atomic(RES, results)
    E.log(f"=== e9_k_{COND} done: {done}/{len(todo)} errors={errs} {round((time.time() - t0) / 60, 1)}min "
          f"models={dict(models)}")


if __name__ == "__main__":
    main()
