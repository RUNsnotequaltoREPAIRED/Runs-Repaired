# -*- coding: utf-8 -*-
"""CEDAR Phase 0 冒烟：3 API 源端生成（py37+TF2.1）→ 目标端重放（K3.9）分类。
API 选择（internal notes §5，修正规格原案）：
  tf.keras.layers.gru   —— K3 已删别名：目标端 invalid 实锤位
  tf.keras.layers.Conv2D —— 活层对照
  tf.math.add           —— 纯函数：输出对账位
用法：
  python cedar_phase0_gen.py            # 源端生成（用 py37-venv 跑本脚本）
  python cedar_phase0_gen.py --replay   # 目标端重放（用 .venv 跑本脚本）
"""
import os, sys, subprocess, json, glob, traceback

SRC = r".\tools\CEDAR\src"
CORPUS = r".\tools\cedar_corpus\generated_input\args\tensorflow"
YAML_DIR = os.path.join(SRC, "all_constr", "tf2.1")
DTYPES = os.path.join(SRC, "tensorflow", "tensorflow_dtypes.yml")
DRIVER = os.path.join(SRC, "fuzzer", "fuzzer-driver.py")
APIS = ["tf.keras.layers.gru", "tf.keras.layers.Conv2D", "tf.math.add"]
SRC_VER, TGT_VER = "2.1.0", "2.19.0"
LOG = r".\tools\cedar_corpus\phase0"


def gen():
    for api in APIS:
        out = os.path.join(CORPUS, SRC_VER, api)
        os.makedirs(out, exist_ok=True)
        yaml_path = os.path.join(YAML_DIR, api + ".yaml")
        cmd = [sys.executable, DRIVER, yaml_path, DTYPES,
               "--workdir", out, "--conform", "--save",
               "--mutate_p=0", "--fuzz_optional_p=0.6", "--max_iter=10",
               "--model_test", "--gen_script", "--timeout=10"]
        print("== GEN", api, flush=True)
        r = subprocess.run(cmd, cwd=os.path.join(SRC, "fuzzer"),
                           capture_output=True, text=True, timeout=1800)
        logf = os.path.join(LOG, api.replace(".", "_") + "_gen.log")
        with open(logf, "w", encoding="utf-8") as f:
            f.write(r.stdout + "\n===== STDERR =====\n" + r.stderr)
        n_p = len(glob.glob(os.path.join(out, "*.p")))
        n_py = len(glob.glob(os.path.join(out, "*.py")))
        print(f"   exit={r.returncode} .p={n_p} .py={n_py}", flush=True)


def replay():
    report = {}
    for api in APIS:
        out = os.path.join(CORPUS, SRC_VER, api)
        # 只重放源端 ok 的种子：层脚本名 '<arg哈希>_<model_input哈希>.py'、纯函数 '<哈希>.py'；
        # 源端失败标记 = '<arg哈希>.e'（构造失败）或 .emt（前向失败）——按 arg 哈希查兄弟文件
        def _src_ok(script_path):
            b = os.path.basename(script_path)[:-3]
            arg_hash = b.split("_")[0]
            return not (os.path.exists(os.path.join(out, arg_hash + ".e"))
                        or os.path.exists(os.path.join(out, arg_hash + ".emt")))
        scripts = sorted(s for s in glob.glob(os.path.join(out, "*.py")) if _src_ok(s))
        report[api] = []
        for s in scripts:
            try:
                r = subprocess.run([sys.executable, s], capture_output=True,
                                   text=True, timeout=60)
                status = "ok" if r.returncode == 0 else "exception"
                tail = (r.stderr or r.stdout or "")[-400:]
            except subprocess.TimeoutExpired:
                status, tail = "timeout", ""
            report[api].append({"script": os.path.basename(s), "status": status, "tail": tail})
            print(f"   {os.path.basename(s)} -> {status}", flush=True)
        ok = sum(1 for x in report[api] if x["status"] == "ok")
        print(f"== REPLAY {api}: {ok}/{len(report[api])} ok", flush=True)
    os.makedirs(LOG, exist_ok=True)
    with open(os.path.join(LOG, "phase0_replay_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("written", os.path.join(LOG, "phase0_replay_report.json"))


if __name__ == "__main__":
    os.makedirs(LOG, exist_ok=True)
    if "--replay" in sys.argv:
        replay()
    else:
        gen()
