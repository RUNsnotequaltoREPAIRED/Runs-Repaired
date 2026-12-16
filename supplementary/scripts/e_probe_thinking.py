# -*- coding: utf-8 -*-
"""探针（1213）：thinking=disabled 在什么条件下被上游忽略？
(a) 极小提示词 × max_tokens 梯度；(b) muffin 提示词 × max_tokens=1500。逐条单发，串行。"""
import json, sys, time

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r".\threearm")
import e_llm

TRIVIAL = "What is 17*23? Reply with only the number."
for mt in (1500, 3000, 6000, 8000, 12000):
    r = e_llm.call("", TRIVIAL, max_tokens=mt, thinking="disabled", tag="probe_think:trivial")
    print(f"trivial   mt={mt:5d} model={r['model']} blocks={r['n_blocks']} think_chars={r['thinking_chars']} "
          f"out={r['usage'].get('output_tokens')} text={r['text']!r} stop={r['stop_reason']} {r['llm_s']}s")
    time.sleep(2)

import harness as HK
it = {i["name"]: i for i in HK.load_items() if i["kind"] == "muffin"}["cifar10_45"]
orig = open(it["json_path"], encoding="utf-8").read()
user = (f"The following JSON model spec fails when built and executed in Keras 3. "
        f"Fix the JSON so the model builds and runs. Return ONLY the fixed JSON.\n\n"
        f"ERROR:\n{it['err']}\n\nJSON:\n{orig}")
for mt in (1500, 4000):
    r = e_llm.call(HK.SYS_DELTA, user, max_tokens=mt, thinking="disabled", tag="probe_think:muffin")
    print(f"muffin    mt={mt:5d} model={r['model']} blocks={r['n_blocks']} think_chars={r['thinking_chars']} "
          f"out={r['usage'].get('output_tokens')} text_chars={len(r['text'])} stop={r['stop_reason']} {r['llm_s']}s")
    time.sleep(2)
