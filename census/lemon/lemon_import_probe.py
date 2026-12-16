# LEMON 核心模块 import 探针：mutate_lemon 及其依赖链在 Py3.12/Keras3 的死活
import sys, traceback

sys.path.insert(0, r".\tools\LEMON")

mods = [
    "scripts.logger.lemon_logger",
    "scripts.tools.utils",
    "scripts.tools.mutator_selection_logic",
    "run.mutate_lemon",
]
for m in mods:
    try:
        __import__(m)
        print(f"[OK]   {m}")
    except Exception:
        print(f"[FAIL] {m}:")
        traceback.print_exc(limit=3)
