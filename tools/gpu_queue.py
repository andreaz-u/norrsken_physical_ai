"""VRAM-aware GPU scheduler shared by every GPU-using process (renders, YOLO fine-tune / inference).

Admission rule (cross-process, file-lock registry in /tmp/hs_gpu_registry):
  * a job declares `vram_mib`; it starts only if  free_VRAM - 1.5 GB reserve >= vram_mib, where
    free_VRAM = min(nvidia-smi free, total - sum(declared VRAM of running jobs))  (new jobs have not allocated yet)
  * at most 3 GPU jobs at once; per-kind concurrency limits from logs/gpu_benchmark.json ("max_concurrent")
    (a kind whose 2-at-once throughput is < 1.3x runs 1 at a time)
  * an OOM-failed job is retried ALONE (no other GPU job runs meanwhile); the queue never crashes
  * peak VRAM of each job (its process tree, nvidia-smi compute-apps) and of the whole GPU -> logs/vram.csv

Library:   with gpu_slot("eevee_dataset", 2500, name="render 123"): subprocess.run(...)
           rc = run_gpu_cmd(cmd, kind, vram_mib, log_path, name)      # with OOM -> retry alone
CLI:       python tools/gpu_queue.py status
           python tools/gpu_queue.py run jobs.jsonl        # {"cmd": "...", "kind": "...", "vram_mib": N, "name": "..."}
           python tools/gpu_queue.py bench                 # Stage-0 benchmark -> logs/gpu_benchmark.json
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import fcntl
import json
import os
import shlex
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REG = Path("/tmp/hs_gpu_registry")
RESERVE_MIB = 1536
MAX_JOBS = 3
BENCH = ROOT / "logs" / "gpu_benchmark.json"
VRAM_CSV = ROOT / "logs" / "vram.csv"
OOM_PATTERNS = ("out of memory", "CUDA_ERROR_OUT_OF_MEMORY", "OutOfMemoryError", "VK_ERROR_OUT_OF_DEVICE_MEMORY",
                "GPU memory", "cudaErrorMemoryAllocation", "Failed to allocate")


# ----------------------------------------------------------------------------- nvidia-smi

def smi_mem() -> tuple[int, int]:
    """(used, total) MiB of GPU 0; (-1, -1) if unavailable."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        u, t = (int(x) for x in out.split(","))
        return u, t
    except Exception:
        return -1, -1


def smi_apps() -> dict[int, int]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        d = {}
        for line in out:
            if line.strip():
                pid, mem = line.split(",")
                d[int(pid)] = d.get(int(pid), 0) + int(mem)
        return d
    except Exception:
        return {}


def descendants(pid: int) -> set[int]:
    kids: dict[int, list[int]] = {}
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            ppid = int((p / "stat").read_text().rsplit(")", 1)[1].split()[1])
        except Exception:
            continue
        kids.setdefault(ppid, []).append(int(p.name))
    out, stack = {pid}, [pid]
    while stack:
        for c in kids.get(stack.pop(), []):
            if c not in out:
                out.add(c)
                stack.append(c)
    return out


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


# ----------------------------------------------------------------------------- registry

def _limits() -> dict:
    try:
        return json.loads(BENCH.read_text()).get("max_concurrent", {})
    except Exception:
        return {}


def _running() -> list[dict]:
    REG.mkdir(parents=True, exist_ok=True)
    out = []
    for f in REG.glob("*.json"):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        if not _alive(d["pid"]):
            f.unlink(missing_ok=True)
            continue
        d["_file"] = str(f)
        out.append(d)
    return out


@contextlib.contextmanager
def _lock():
    REG.mkdir(parents=True, exist_ok=True)
    with open(REG / ".lock", "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _prio_waiting() -> bool:
    for f in REG.glob(".prio_*"):
        try:
            if _alive(int(f.name.split("_")[1])):
                return True
        except Exception:
            pass
        f.unlink(missing_ok=True)
    return False


def _admit(kind: str, vram: int, alone: bool, priority: bool = False) -> tuple[bool, str]:
    run = _running()
    if not priority and not alone and (_prio_waiting() or any(r.get("priority") for r in run)):
        # hero / cycles shots first: while one waits or runs, at most ONE other job runs beside it
        if _prio_waiting():
            return False, "a priority job (hero) is waiting"
        if sum(not r.get("priority") for r in run) >= 1:
            return False, "a priority job (hero) is running: one other job at most"
    if any(r.get("alone") for r in run):
        return False, "an OOM-retry job runs alone"
    if alone and run:
        return False, "waiting to run alone"
    flag = REG / ".alone_wait"
    if flag.exists() and not alone:
        try:
            wpid = int(flag.read_text().strip() or 0)
        except Exception:
            wpid = 0
        if wpid and _alive(wpid):
            return False, "an OOM-retry job waits to run alone"
        flag.unlink(missing_ok=True)
    if len(run) >= MAX_JOBS:
        return False, f"{len(run)} GPU jobs running"
    lim = _limits().get(kind)
    if lim is not None and sum(r["kind"] == kind for r in run) >= int(lim):
        return False, f"kind {kind} limited to {lim} concurrent"
    used, total = smi_mem()
    if total < 0:
        return True, "no nvidia-smi"
    free = min(total - used, total - sum(int(r["vram"]) for r in run))
    if free - RESERVE_MIB >= vram or (not run and vram > total - RESERVE_MIB):
        return True, f"free {free} MiB"
    return False, f"free {free} MiB < {vram} + {RESERVE_MIB} reserve"


@contextlib.contextmanager
def gpu_slot(kind: str, vram_mib: int, name: str | None = None, alone: bool = False, poll_s: float = 2.0,
             extra: dict | None = None, priority: bool = False):
    """Block until the job may start, register it, track peak VRAM of this process tree, log to vram.csv."""
    name = name or kind
    tok = f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
    f = REG / f"{tok}.json"
    flag = REG / ".alone_wait"
    t_wait = time.time()
    last = ""
    while True:
        with _lock():
            if alone:
                flag.write_text(str(os.getpid()))
            prio_f = REG / f".prio_{os.getpid()}"
            if priority:
                prio_f.write_text(name)
            ok, why = _admit(kind, vram_mib, alone, priority)
            if ok:
                prio_f.unlink(missing_ok=True)
                f.write_text(json.dumps({"pid": os.getpid(), "kind": kind, "vram": vram_mib, "alone": alone,
                                         "name": name, "start": time.time(), "priority": priority}))
                if alone:
                    flag.unlink(missing_ok=True)
                break
        if why != last:
            print(f"[gpu_queue] {name}: waiting ({why})", flush=True)
            last = why
        time.sleep(poll_s)
    waited = time.time() - t_wait
    peak = {"job": 0, "total": 0, "conc": 1}
    stop = threading.Event()

    def watch():
        me = os.getpid()
        while not stop.is_set():
            apps = smi_apps()
            pids = descendants(me)
            peak["job"] = max(peak["job"], sum(m for p, m in apps.items() if p in pids))
            u, _ = smi_mem()
            peak["total"] = max(peak["total"], u)
            peak["conc"] = max(peak["conc"], len(_running()))
            stop.wait(0.5)

    th = threading.Thread(target=watch, daemon=True)
    th.start()
    t0 = time.time()
    status = {"ok": True}
    try:
        yield status
    except BaseException:
        status["ok"] = False
        raise
    finally:
        stop.set()
        th.join(timeout=3)
        f.unlink(missing_ok=True)
        log_vram(name, kind, time.time() - t0, peak["job"], peak["total"], vram_mib, peak["conc"], waited,
                 status.get("status", "ok" if status["ok"] else "error"), extra)


def log_vram(name, kind, seconds, peak_job, peak_total, declared, conc, waited, status, extra=None):
    VRAM_CSV.parent.mkdir(parents=True, exist_ok=True)
    new = not VRAM_CSV.exists()
    with open(VRAM_CSV, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["timestamp", "job", "kind", "seconds", "peak_vram_job_mib", "peak_vram_gpu_mib",
                        "declared_mib", "max_concurrent_jobs", "wait_s", "status", "extra"])
        w.writerow([time.strftime("%Y-%m-%dT%H:%M:%S"), name, kind, f"{seconds:.1f}", peak_job, peak_total, declared,
                    conc, f"{waited:.1f}", status, json.dumps(extra or {})])


def _is_oom(log_path: Path | None, text: str = "") -> bool:
    if log_path is not None and Path(log_path).exists():
        try:
            text += Path(log_path).read_text(errors="ignore")[-20000:]
        except Exception:
            pass
    tl = text.lower()
    return any(p.lower() in tl for p in OOM_PATTERNS)


def run_gpu_cmd(cmd, kind: str, vram_mib: int, log_path: str | Path, name: str | None = None, cwd=None,
                max_oom_retries: int = 2, extra: dict | None = None, env=None, priority: bool = False) -> int:
    """Run a GPU command under the scheduler; OOM -> retry alone. Returns the final return code (never raises)."""
    alone = False
    rc = -1
    for attempt in range(max_oom_retries + 1):
        try:
            with gpu_slot(kind, vram_mib, name=(name or kind) + (" [alone retry]" if alone else ""), alone=alone,
                          extra=extra, priority=priority) as st:
                with open(log_path, "a" if attempt else "w") as lg:
                    rc = subprocess.run(cmd if isinstance(cmd, list) else shlex.split(cmd), stdout=lg,
                                        stderr=subprocess.STDOUT, cwd=cwd or ROOT, env=env,
                                        stdin=subprocess.DEVNULL).returncode
                oom = rc != 0 and _is_oom(Path(log_path))
                st["status"] = "ok" if rc == 0 else ("oom" if oom else f"rc={rc}")
        except Exception as e:  # noqa: BLE001 - the queue must survive anything
            print(f"[gpu_queue] {name}: exception {e}", flush=True)
            rc, oom = -1, False
        if rc == 0 or not oom:
            return rc
        print(f"[gpu_queue] {name}: OOM -> retrying alone ({attempt + 1}/{max_oom_retries})", flush=True)
        alone = True
    return rc


# ----------------------------------------------------------------------------- CLI: run a job file

def run_file(path: Path, workers: int = 3):
    """Run shell jobs from a JSONL file concurrently under the scheduler (resumable via .done markers)."""
    from concurrent.futures import ThreadPoolExecutor
    jobs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    done_dir = ROOT / "logs" / "gpu_queue_done"
    done_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs" / "gpu_jobs").mkdir(parents=True, exist_ok=True)

    def one(j):
        key = j.get("name") or uuid.uuid5(uuid.NAMESPACE_URL, j["cmd"]).hex[:12]
        if (done_dir / key).exists():
            return key, 0
        rc = run_gpu_cmd(j["cmd"], j.get("kind", "generic"), int(j.get("vram_mib", 2000)),
                         ROOT / "logs" / "gpu_jobs" / f"{key}.log", name=key)
        if rc == 0:
            (done_dir / key).touch()
        return key, rc

    with ThreadPoolExecutor(workers) as ex:
        for key, rc in ex.map(one, jobs):
            print(f"[gpu_queue] {key}: rc={rc}", flush=True)


def status():
    used, total = smi_mem()
    print(f"GPU {used}/{total} MiB used; limits {_limits()}")
    for r in _running():
        print(f"  pid {r['pid']} {r['kind']} declared {r['vram']} MiB alone={r.get('alone')} "
              f"{time.time() - r['start']:.0f}s {r.get('name')}")


# ----------------------------------------------------------------------------- benchmark

def bench(sid: int, frames: int):
    """Measure each job type alone, then 2 EEVEE renders together and render + fine-tune together."""
    py = sys.executable
    logs = ROOT / "logs" / "bench"
    logs.mkdir(parents=True, exist_ok=True)

    def rq(tag, preset, nfr, cam="auto"):
        return [py, str(ROOT / "tools/render_queue.py"), "--ids", str(sid), "--preset", preset, "--cam", cam,
                "--max-frames", str(nfr), "--tag", tag, "--no-gpu-slot", "--keep-going"]

    def timed(name, cmd, kind):
        t0 = time.time()
        peak = {"job": 0, "gpu": 0}
        p = subprocess.Popen(cmd, stdout=open(logs / f"{name}.log", "w"), stderr=subprocess.STDOUT, cwd=ROOT,
                             stdin=subprocess.DEVNULL)
        while p.poll() is None:
            apps = smi_apps()
            pids = descendants(p.pid)
            peak["job"] = max(peak["job"], sum(m for q, m in apps.items() if q in pids))
            peak["gpu"] = max(peak["gpu"], smi_mem()[0])
            time.sleep(0.5)
        dt = time.time() - t0
        log_vram(name, kind, dt, peak["job"], peak["gpu"], 0, 1, 0.0, "ok" if p.returncode == 0 else
                 f"rc={p.returncode}", {"bench": True})
        return {"wall_s": round(dt, 2), "peak_vram_job_mib": peak["job"], "peak_vram_gpu_mib": peak["gpu"],
                "rc": p.returncode, "cpu_load1_end": round(os.getloadavg()[0], 1)}

    def together(name, cmds_kinds):
        t0 = time.time()
        procs = [(subprocess.Popen(c, stdout=open(logs / f"{name}_{i}.log", "w"), stderr=subprocess.STDOUT, cwd=ROOT,
                                   stdin=subprocess.DEVNULL), k) for i, (c, k) in enumerate(cmds_kinds)]
        peak = 0
        ends = [None] * len(procs)
        while any(p.poll() is None for p, _ in procs):
            peak = max(peak, smi_mem()[0])
            for i, (p, _) in enumerate(procs):
                if ends[i] is None and p.poll() is not None:
                    ends[i] = time.time() - t0
            time.sleep(0.5)
        for i, (p, _) in enumerate(procs):
            if ends[i] is None:
                ends[i] = time.time() - t0
        dt = time.time() - t0
        log_vram(name, "+".join(k for _, k in cmds_kinds), dt, -1, peak, 0, len(procs), 0.0,
                 "ok" if all(p.returncode == 0 for p, _ in procs) else "error", {"bench": True})
        return {"wall_s": round(dt, 2), "each_s": [round(e, 2) for e in ends], "peak_vram_gpu_mib": peak,
                "rc": [p.returncode for p, _ in procs]}

    def rps(tag):   # seconds per frame from the render's own timing
        d = ROOT / "data" / "render_checks"
        for m in d.rglob(f"*_{tag}/meta.json"):
            j = json.loads(m.read_text())
            return j["timing"]
        return None

    res = {"scenario": sid, "frames": frames, "alone": {}, "pairs": {}, "cpu_load1_start": round(os.getloadavg()[0], 1),
           "cpus": os.cpu_count()}
    # warm-up (shader cache) so the first measured job is not penalised
    subprocess.run(rq("bench_warm", "dataset", 2), stdout=open(logs / "warm.log", "w"), stderr=subprocess.STDOUT,
                   cwd=ROOT, stdin=subprocess.DEVNULL)
    res["alone"]["eevee_dataset"] = timed("bench_eevee_dataset", rq("bench_ds", "dataset", frames), "eevee_dataset")
    res["alone"]["eevee_dataset"]["timing"] = rps("bench_ds")
    res["alone"]["eevee_hero"] = timed("bench_eevee_hero", rq("bench_hero", "hero", frames), "eevee_hero")
    res["alone"]["eevee_hero"]["timing"] = rps("bench_hero")
    res["alone"]["cycles_720p"] = timed("bench_cycles", rq("bench_cyc", "cycles", max(3, frames // 6)), "cycles")
    res["alone"]["cycles_720p"]["timing"] = rps("bench_cyc")
    ft = [py, str(ROOT / "perception/finetune.py"), "--bench", "--epochs", "2", "--no-gpu-slot"]
    inf = [py, str(ROOT / "perception/finetune.py"), "--bench-infer", "--no-gpu-slot"]
    res["alone"]["yolo_finetune"] = timed("bench_yolo_finetune", ft, "yolo_finetune")
    res["alone"]["yolo_infer"] = timed("bench_yolo_infer", inf, "yolo_infer")
    res["pairs"]["2x_eevee_dataset"] = together("bench_2x_eevee", [(rq("bench_p1", "dataset", frames), "eevee_dataset"),
                                                                   (rq("bench_p2", "dataset", frames), "eevee_dataset")])
    res["pairs"]["eevee_dataset+finetune"] = together("bench_render_ft", [(rq("bench_p3", "dataset", frames),
                                                                           "eevee_dataset"), (ft, "yolo_finetune")])
    a = res["alone"]
    t1 = a["eevee_dataset"]["wall_s"]
    sp2 = 2 * t1 / res["pairs"]["2x_eevee_dataset"]["wall_s"]
    tf = a["yolo_finetune"]["wall_s"]
    sprf = (t1 + tf) / res["pairs"]["eevee_dataset+finetune"]["wall_s"]
    res["speedup"] = {"2x_eevee_dataset_throughput": round(sp2, 3), "render+finetune_vs_serial": round(sprf, 3)}
    res["max_concurrent"] = {"eevee_dataset": 2 if sp2 >= 1.3 else 1, "stills": 2 if sp2 >= 1.3 else 1,
                             "eevee_hero": 1, "cycles": 1, "yolo_finetune": 1, "yolo_infer": 2}
    res["decision"] = (f"2 concurrent EEVEE dataset renders give {sp2:.2f}x throughput -> "
                       f"{'run 2 at once' if sp2 >= 1.3 else 'run 1 at a time'}; render + fine-tune together "
                       f"{sprf:.2f}x vs serial")
    res["measured_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    BENCH.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    r = sub.add_parser("run")
    r.add_argument("jobs")
    r.add_argument("--workers", type=int, default=3)
    b = sub.add_parser("bench")
    b.add_argument("--sid", type=int, default=1)
    b.add_argument("--frames", type=int, default=40)
    a = ap.parse_args()
    if a.cmd == "status":
        status()
    elif a.cmd == "run":
        run_file(Path(a.jobs), a.workers)
    else:
        bench(a.sid, a.frames)


if __name__ == "__main__":
    main()
