# -*- coding: utf-8 -*-
r"""第三模型 A 臂全量重跑（1014 拍板，DS 充值后）：deepseek-flash（V4.1-Flash 路由）× 331 件。
协议与主实验 A 臂一致（同 prompt/SYS_DELTA/temperature=0.2/max_tokens=1500/3 attempts，
默认思考开=与 GLM 两代一致）；2×3 矩阵第三行（堵 "both Zhipu" 攻击）。
定价核查（1014）：峰谷已取消；flash 输入未命中 ¥1/M、输出 ¥2/M；全量估 ~¥4.5。
断点续跑逐件落盘 threearm\ads_rerun.json；候选 out_ads\。"""
import os, sys, json, time, urllib.request

TA = r"threearm"
sys.path.insert(0, TA)
import harness as H
from llm import strip_code_fence

KEY = "<REDACTED: private channel key>"  # 发布版脱敏；实际运行用本机私有通道
DS = "https://api.deepseek.com/v1/chat/completions"
MODEL = "deepseek-flash"

OUT_DIR = os.path.join(TA, "out_ads")
RES_JSON = os.path.join(TA, "ads_rerun.json")


def call_ds(system, user, max_tokens=1500, timeout=300, retries=3):
    body = {"model": MODEL, "max_tokens": max_tokens, "temperature": 0.2,
            "messages": ([{"role": "system", "content": system}] if system else [])
            + [{"role": "user", "content": user}]}
    last = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(DS, data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {KEY}",
                                              "content-type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                resp = json.loads(r.read().decode())
            msg = resp["choices"][0]["message"]
            return (msg.get("content") or "").strip(), resp.get("usage", {}), resp.get("model", "?")
        except Exception as e:
            last = e
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"DS call failed after {retries+1} tries: {last}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    srcenv = json.load(open(os.path.join(TA, "srcenv333_replay.json"), encoding="utf-8"))["records"]
    tids = {k for k, v in srcenv.items() if v["rc"] != 0}
    items = [i for i in H.load_items() if i["kind"] == "cedar" and i["id"] not in tids]
    print(f"items: {len(items)}", flush=True)
    res = json.load(open(RES_JSON, encoding="utf-8")) if os.path.exists(RES_JSON) else {}
    for it in items:
        iid = it["id"]
        if iid in res and res[iid].get("status"):
            continue
        src = open(it["src"], encoding="utf-8").read()
        cur, err = src, it["err"]
        rec = {"id": iid, "api": it["api"], "attempts": []}
        t00 = time.time()
        done = False
        for att in range(1, 4):
            user = (f"The following Python script fails when executed. Fix it so it runs "
                    f"successfully. Return ONLY the fixed complete script.\n\nERROR:\n{err}"
                    f"\n\nSCRIPT:\n{cur}")
            t0 = time.time()
            try:
                out, usage, model = call_ds(H.SYS_DELTA, user)
            except Exception as e:
                rec.update({"status": "llm_error", "err": str(e)[:200]})
                break
            llm_s = round(time.time() - t0, 1)
            cand = strip_code_fence(out)
            dst = os.path.join(OUT_DIR, iid.replace("|", "_") + f"_a{att}.py")
            open(dst, "w", encoding="utf-8").write(cand)
            status, tail, wall = H.replay_cedar(dst)
            api_ok, rm, ad, trk = H.cedar_preserved(src, cand)
            rec["attempts"].append({"att": att, "llm_s": llm_s, "replay_s": wall,
                                    "status": status, "bytes": len(cand), "usage": usage})
            if status == "ok":
                rec.update({"status": "ok", "runs": True, "attempts_used": att,
                            "bytes_final": len(cand), "api_preserved": api_ok,
                            "kwargs_removed": rm, "kwargs_added": ad, "kwargs_trackable": trk,
                            "preserved_live": bool(api_ok and trk and not ad
                                                   and (rm == [] or rm == ["time_major"]))})
                done = True
                break
            err = tail
        if not done and not rec.get("status"):
            rec.update({"status": "still_invalid", "runs": False, "attempts_used": 3})
        rec["wall_s"] = round(time.time() - t00, 1)
        res[iid] = rec
        H.save_json_atomic(RES_JSON, res)
        print(f"[{iid}] {rec.get('status')} runs={rec.get('runs')} "
              f"pres={rec.get('preserved_live')} bytes={rec.get('bytes_final')} "
              f"({rec['wall_s']}s)", flush=True)
    n = len(res)
    ok = [v for v in res.values() if v.get("runs")]
    empty_fin = sum(1 for v in res.values()
                    if v.get("attempts") and v["attempts"][-1].get("bytes") == 0)
    pres = sum(1 for v in res.values() if v.get("runs") and v.get("preserved_live"))
    print(f"\n===== ADS (deepseek-flash) SUMMARY ===== n={n} runs={len(ok)} "
          f"empty_last_att={empty_fin} pres_live={pres}", flush=True)


if __name__ == "__main__":
    main()
