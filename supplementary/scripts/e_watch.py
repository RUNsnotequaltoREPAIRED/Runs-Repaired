# -*- coding: utf-8 -*-
r"""看门狗（1213 晚，会话内 run_in_background 托管）：补实验批 e_run.py 到点/中途死掉/卡住 → 跑 e_analyze.py
后退出，完成即唤醒主会话。替代 e_wait_then_analyze.py（只认标记行；其所属会话 1213 16:38 后已退出）。

退出条件（任一）：
  marker   日志在【启动之后新增】的部分出现标记子串（旧日志里的同名行不会误触发）
  end      新增日志出现 "e_run end"
  stop     新增日志出现 "batch stopped" / "STOP set" / "QUOTA EXHAUSTED"
  gone     --pids 进程全部退出而新增日志没有 end/stop 行（被杀/崩溃）
  stale    台账 e_calls_1213.jsonl 连续 --stale-min 分钟无新行（默认 75 > 单次调用最长超时 30 分钟的 2 倍）
  timeout  超过 --max-hours

用法：python -I .\threearm\e_watch.py --pids 21008,21580 --marker "=== e8_m_a_b32k done"
      加 --once 只做一轮状态自检并退出（不跑 e_analyze）。"""
import argparse, ctypes, os, subprocess, sys, time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
TA = r".\threearm"
LOG = os.path.join(TA, "e_run.log")
LEDGER = os.path.join(TA, "e_calls_1213.jsonl")
PY = r".\.venv\Scripts\python.exe"

_k32 = ctypes.windll.kernel32
_k32.OpenProcess.restype = ctypes.c_void_p
_k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
_k32.CloseHandle.argtypes = [ctypes.c_void_p]


def alive(pid):
    """SYNCHRONIZE 句柄 + 零等待：WAIT_TIMEOUT(0x102)=还在跑；WAIT_OBJECT_0(0)=已退出；开不了句柄=不存在。"""
    h = _k32.OpenProcess(0x00100000, False, pid)
    if not h:
        return False
    try:
        return _k32.WaitForSingleObject(h, 0) == 0x102
    finally:
        _k32.CloseHandle(h)


def read_new(offset):
    """从 offset 读日志新增内容；返回 (文本, 新 offset)。"""
    try:
        with open(LOG, "rb") as f:
            if f.seek(0, 2) < offset:
                offset = 0  # 日志被截断/轮转
            f.seek(offset)
            data = f.read()
    except OSError:
        return "", offset
    return data.decode("utf-8", "replace"), offset + len(data)


def tail(n=40):
    try:
        with open(LOG, "rb") as f:
            lines = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return []
    return lines[-n:]


def mtime_min(path):
    try:
        return (time.time() - os.path.getmtime(path)) / 60
    except OSError:
        return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pids", default="")
    ap.add_argument("--marker", default="")
    ap.add_argument("--stale-min", type=float, default=75)
    ap.add_argument("--max-hours", type=float, default=14)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    pids = [int(x) for x in a.pids.split(",") if x.strip()]
    try:
        offset = os.path.getsize(LOG)
    except OSError:
        offset = 0
    t0 = time.time()
    print(f"[watch] start {time.strftime('%H:%M:%S')} pids={pids} marker={a.marker!r} log_offset={offset} "
          f"stale_min={a.stale_min} max_hours={a.max_hours}", flush=True)
    reason = "timeout"
    new = ""
    while True:
        chunk, offset = read_new(offset)
        new += chunk
        live = [p for p in pids if alive(p)]
        stale = mtime_min(LEDGER)
        if a.once:
            print(f"[watch] alive={live} pids={pids} ledger_idle_min={stale:.1f} log_idle_min={mtime_min(LOG):.1f} "
                  f"new_log_chars={len(new)}", flush=True)
            for l in tail(6):
                print("  " + l, flush=True)
            return 0
        if a.marker and a.marker in new:
            reason = "marker"
        elif "e_run end" in new:
            reason = "end"
        elif "batch stopped" in new or "STOP set" in new or "QUOTA EXHAUSTED" in new:
            reason = "stop"
        elif pids and not live:
            # 进程全没了：给日志落盘留 2 分钟余量再判（刚写完就退出的正常收尾由 end 分支接住）
            if mtime_min(LOG) > 2:
                reason = "gone"
            else:
                time.sleep(30)
                continue
        elif stale >= a.stale_min:
            reason = "stale"
        elif time.time() - t0 > a.max_hours * 3600:
            reason = "timeout"
        else:
            time.sleep(30)
            continue
        break
    print(f"[watch] exit {time.strftime('%H:%M:%S')} reason={reason} elapsed={(time.time() - t0) / 3600:.2f}h "
          f"alive={live} ledger_idle_min={stale:.1f}", flush=True)
    print("[watch] log tail:", flush=True)
    for l in tail(45):
        print("  " + l, flush=True)
    if reason in ("stale", "timeout") and live:
        print("[watch] 批次仍在跑（未到点），不跑分析。", flush=True)
        return 0
    r = subprocess.run([PY, "-u", os.path.join(TA, "e_analyze.py")], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", creationflags=subprocess.CREATE_NO_WINDOW)
    print(r.stdout[-16000:], flush=True)
    if r.stderr:
        print("[stderr]", r.stderr[-1500:], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
