# -*- coding: utf-8 -*-
"""批量 worker：argv = spec 相对 keys。逐模型直建+前向，逐行打 RESULT（driver 解析）。
挂死由 driver 层超时兜底（本进程内不自查）。"""
import sys, json, time, traceback

sys.path.insert(0, r".\gandalf")
sys.path.insert(0, r".")

ROOT = r".\tools\gandalf_repo\trials\results"


def main(keys):
    import gandalf_k3_builder as gb
    import numpy as np
    for key in keys:
        path = os.path.join(ROOT, key)
        try:
            raw = json.load(open(path, encoding="utf-8"))
            spec = raw.get("json", raw)  # RL transition 记录，spec 藏在 json 字段
        except Exception as e:
            print(f"RESULT {key} json_fail {e}", flush=True)
            continue
        built = False
        try:
            print("PHASE build", flush=True)
            t0 = time.time()
            model, _ = gb.build_model(spec)
            built = True
            tb = time.time() - t0
            print("PHASE forward", flush=True)
            t0 = time.time()
            x = gb.make_input(spec)
            pred = np.asarray(model(x, training=False))
            print(f"RESULT {key} ok {list(pred.shape)} build={tb:.1f}s fwd={time.time()-t0:.1f}s", flush=True)
        except gb.GandalfUnsupported as e:
            print(f"RESULT {key} gap {str(e)[:200]}", flush=True)
        except MemoryError:
            print(f"RESULT {key} oom MemoryError", flush=True)
        except Exception as e:
            tail = traceback.format_exc().strip().splitlines()
            msg = (tail[-1] if tail else str(e))[:200]
            print(f"RESULT {key} {'fwd_fail' if built else 'build_fail'} {msg}", flush=True)
        finally:
            built = False


import os

if __name__ == "__main__":
    pred = None  # 供 except 分支判断阶段
    main(sys.argv[1:])
