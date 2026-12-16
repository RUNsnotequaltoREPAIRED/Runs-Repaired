# -*- coding: utf-8 -*-
"""额度费率标定（1213）：三组已知 token 量的调用，额度前后差值归因（运行期间主会话必须空闲）。
A 纯输出组：muffin 提示词 max_tokens=3000 思考开 → 每次约 3,000 输出 token
B 纯小输入组：极小提示词关思考 → 每次约 25 输入 / 3 输出
C 纯大输入组：muffin 提示词 + 开头 nonce（打散缓存）只要求短答 → 每次约 3,400 非缓存输入 / 约 10 输出"""
import sys, time

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r".\threearm")
import e_llm
import harness as HK

it = {i["name"]: i for i in HK.load_items() if i["kind"] == "muffin"}["cifar10_45"]
orig = open(it["json_path"], encoding="utf-8").read()
muffin_user = (f"The following JSON model spec fails when built and executed in Keras 3. "
               f"Fix the JSON so the model builds and runs. Return ONLY the fixed JSON.\n\n"
               f"ERROR:\n{it['err']}\n\nJSON:\n{orig}")


def phase(name, calls, settle=45):
    q0 = e_llm.quota()
    time.sleep(settle)  # 等前一段的入账落定
    q0 = e_llm.quota()
    tok_in = tok_cr = tok_out = 0
    for fn in calls:
        r = fn()
        tok_in += r["usage"].get("input_tokens", 0)
        tok_cr += r["usage"].get("cache_read_input_tokens", 0)
        tok_out += r["usage"].get("output_tokens", 0)
        print(f"  {name}: in={r['usage'].get('input_tokens')} cr={r['usage'].get('cache_read_input_tokens')} "
              f"out={r['usage'].get('output_tokens')} stop={r['stop_reason']} {r['llm_s']}s", flush=True)
    time.sleep(settle)
    q1 = e_llm.quota()
    d5, dw = q1[0] - q0[0], q1[2] - q0[2]
    print(f"[{name}] tokens in={tok_in} cr={tok_cr} out={tok_out} -> delta 5h={d5} week={dw}", flush=True)
    return {"in": tok_in, "cr": tok_cr, "out": tok_out, "d5": d5, "dw": dw}


res = {}
res["B"] = phase("B-small", [lambda: e_llm.call("", "What is 17*23? Reply with only the number.",
                                                 max_tokens=1500, thinking="disabled", tag="calib:B")
                            for _ in range(3)])
res["A"] = phase("A-output", [lambda: e_llm.call(HK.SYS_DELTA, muffin_user, max_tokens=3000,
                                                  tag="calib:A") for _ in range(3)])


def big(i):
    nonce = f"(request {i} {time.time_ns()})\n"
    return e_llm.call(HK.SYS_DELTA, nonce + "Here is a JSON config:\n" + orig +
                      "\nHow many keys does model_structure have? Reply with only the number.",
                      max_tokens=1500, thinking="disabled", tag="calib:C")


res["C"] = phase("C-biginput", [lambda i=i: big(i) for i in range(3)])
print("\nraw:", res)
