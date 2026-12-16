# -*- coding: utf-8 -*-
"""CEDAR Phase A：EAGLE tf_constr/23 全 17 yaml × max_iter=50，源端生成（py37+TF2.1）。
口径（1010 Phase 0 定稿）：不开 model_test（构造即执行链，忠实当年编排）；
目录名用 yaml 的 title（规范名）；tfio 2 个跳过记 gen_fail；
断点续跑 = manifest 里 gen_done 的 API 跳过。"""
import os, sys, subprocess, json, glob, time

SRC = r".\tools\CEDAR\src"
CORPUS = r".\tools\cedar_corpus\generated_input\args\tensorflow\2.1.0"
CONSTR = os.path.join(SRC, "EAGLE", "api_constraints", "tf_constr", "23")
DTYPES = os.path.join(SRC, "tensorflow", "tensorflow_dtypes.yml")
DRIVER = os.path.join(SRC, "fuzzer", "fuzzer-driver.py")
MANIFEST = r".\tools\cedar_corpus\phaseA_manifest.json"
MAX_ITER = 50

def main():
    man = {"gen_done": {}, "gen_fail": {}}
    if os.path.exists(MANIFEST):
        man = json.load(open(MANIFEST, encoding="utf-8"))
    yamls = sorted(glob.glob(os.path.join(CONSTR, "*.yaml")))
    for y in yamls:
        fname = os.path.basename(y)
        if fname.startswith("tfio."):
            man["gen_fail"][fname] = "no tfio package"
            print(f"[skip] {fname}: no tfio", flush=True)
            continue
        # 读 title（规范名）作目录名——不用 pyyaml（.venv 无），正则抠一行
        import re
        m = re.search(r"^title:\s*(\S+)", open(y, encoding="utf-8").read(), re.M)
        api = m.group(1) if m else fname[:-5]
        if api in man["gen_done"]:
            print(f"[done-skip] {api}", flush=True)
            continue
        out = os.path.join(CORPUS, api)
        os.makedirs(out, exist_ok=True)
        t0 = time.time()
        cmd = [sys.executable, DRIVER, y, DTYPES, "--workdir", out,
               "--conform", "--save", "--mutate_p=0", "--fuzz_optional_p=0.6",
               "--max_iter", str(MAX_ITER), "--gen_script", "--timeout=10"]
        r = subprocess.run(cmd, cwd=os.path.join(SRC, "fuzzer"),
                           capture_output=True, text=True, timeout=3600)
        files = os.listdir(out)
        p = set(f[:-2] for f in files if f.endswith(".p") and "_" not in f[:-2])
        e = set(f[:-2] for f in files if f.endswith(".e"))
        ok_seeds = len(p - e)
        man["gen_done"][api] = {"yaml": fname, "exit": r.returncode,
                                "ok_seeds": ok_seeds, "excpt_seeds": len(e),
                                "wall_s": round(time.time() - t0, 1)}
        print(f"{api}: exit={r.returncode} ok_seeds={ok_seeds} excpt={len(e)} "
              f"wall={man['gen_done'][api]['wall_s']}s", flush=True)
        json.dump(man, open(MANIFEST, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nPhase A gen done:", len(man["gen_done"]), "apis;", len(man["gen_fail"]), "skipped")

if __name__ == "__main__":
    main()
