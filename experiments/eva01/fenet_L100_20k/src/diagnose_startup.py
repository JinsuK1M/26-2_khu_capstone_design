"""모델을 로딩하지 않고 Python/라이브러리 시작 단계와 시스템 상태를 기록."""
from pathlib import Path
from datetime import datetime
import faulthandler
import importlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "runs" / ("startup_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json")


def main():
    print("[시작 진단] Python 진입", sys.version.split()[0], "PID", os.getpid(), flush=True)
    faulthandler.enable()
    # import가 오래 대기하면 Python 스택을 남긴다. 모듈 종료 후 해제한다.
    faulthandler.dump_traceback_later(45, repeat=True)
    report = dict(state="running", stage="system_snapshot", pid=os.getpid(), python=sys.version,
                  executable=sys.executable, platform=platform.platform(), imports=[])

    def save():
        DEST.parent.mkdir(parents=True, exist_ok=True)
        temp = DEST.with_suffix(".json.tmp")
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        temp.replace(DEST)

    save()
    try:
        mem = Path("/proc/meminfo")
        if mem.is_file():
            keys = {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}
            snapshot = [line for line in mem.read_text().splitlines() if line.split(":",1)[0] in keys]
            report["memory"] = snapshot
            print("[시작 진단]", "; ".join(snapshot), flush=True)
        if shutil.which("journalctl"):
            try:
                proc = subprocess.run(["journalctl", "-k", "-b", "--no-pager"], capture_output=True, text=True, timeout=10)
                lines = [line for line in proc.stdout.splitlines() if re.search(r"out of memory|oom-kill|oom_reaper|killed process", line, re.I)]
                report["current_boot_oom_lines"] = lines[-20:]
                report["kernel_log_returncode"] = proc.returncode
                report["kernel_log_stderr"] = proc.stderr[-1000:]
                for line in lines[-10:]:
                    print("[커널 기록]",line,flush=True)
                if not lines:
                    print("[커널 기록] 읽을 수 있는 범위에서 OOM 기록 없음. 권한이 부족하면 원인 배제 근거가 되지 않음.",flush=True)
            except (OSError, subprocess.TimeoutExpired) as error:
                report["kernel_log_error"] = repr(error)
        for name in ("numpy", "onnx", "onnxruntime"):
            report["stage"] = "import " + name
            save()
            print("[시작 진단] import 시작:", name, flush=True)
            tick = perf_counter()
            module = importlib.import_module(name)
            row = dict(module=name, version=getattr(module,"__version__","unknown"), seconds=perf_counter()-tick)
            report["imports"].append(row)
            save()
            print("[시작 진단] import 완료:", name, row["version"], f'{row["seconds"]:.2f}s', flush=True)
        report.update(state="completed",stage="imports_completed")
    except BaseException as error:
        report.update(state="failed",error=repr(error))
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()
        save()
        print("[시작 진단] 상태:",report["state"],"기록:",DEST,flush=True)


if __name__=="__main__":
    main()
