# -*- coding: utf-8 -*-
"""探针 3（1213）：f 同一算术题 + SYS_DELTA 系统提示词；h 极小 JSON 输出要求（无系统提示词）。"""
import sys, time

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r".\threearm")
import e_llm
import harness as HK

for tag, system, user in (
    ("f trivial + SYS_DELTA", HK.SYS_DELTA, "What is 17*23? Reply with only the number."),
    ("h tiny JSON output", "", "Return the integer 5 as JSON. Reply with only the JSON."),
    ("i tiny JSON word", "", "What is 17*23? Reply with only the number, no JSON."),
    ("j keras freeform-ish", HK.SYS_DELTA,
     "The following Python script fails when executed. Fix it so it runs successfully. Return ONLY the "
     "fixed complete script.\n\nERROR:\nTypeError: f() got an unexpected keyword argument 'x'\n\nSCRIPT:\n"
     "def f(a):\n    return a\nprint(f(1, x=2))\n"),
):
    r = e_llm.call(system, user, max_tokens=1500, thinking="disabled", tag="probe_think3:" + tag[:1])
    print(f"{tag:24s} blocks={r['n_blocks']} think_chars={r['thinking_chars']} out={r['usage'].get('output_tokens')} "
          f"text={r['text'][:70]!r} {r['llm_s']}s")
    time.sleep(2)
